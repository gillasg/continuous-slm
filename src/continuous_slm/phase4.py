"""Phase 4 model adapter, training, streaming/polling evaluation, probes.

Architecture (Phase 4 spec):
  * Backbone Qwen/Qwen3.5-2B (instruct), text trunk ``Qwen3_5ForCausalLM``
    (18 gated-delta linear-attention layers with O(1) recurrent state +
    6 full-attention layers), loaded frozen except rank-16 LoRA on
    Q/K/V/O + MLP projections.
  * Dual-Channel Full-Duplex Stream Adapter: one shared position stream;
    each position is either an EVENT position (real token embedding of an
    incoming natural-language event + learned ``event_vec``) or a
    GENERATION position (the model's own previous emission + learned
    ``gen_vec``; silent ticks emit the single `` idle`` token, rendered
    ``<idle>``).  Bounded state: sink+rolling trim (``model.trim_cache``)
    caps full-attention KV at 256 positions; linear layers carry their
    fixed-size recurrent state untouched (O(1) per layer).
  * True interleaving: event tokens are fed token-by-token into the SAME
    cache stream while generation is in progress (no wait for
    ``<|im_end|>``, no restart, no fixed output template at inference —
    generation is free greedy decoding from the adapted model).

Scheduler semantics (shared by training and the streaming evaluator, so
teacher positions and free-run positions coincide):
  - episode = EVENT(initial framing) GEN(A) EVENT(mid) GEN(B), or the
    silent-monitoring variant with IDLE positions;
  - a GEN action emits ``budget`` tokens: the first emission is the
    prediction at the last EVENT position, each emission is then fed at
    the next GEN position; the prediction after the last GEN emission
    (which would be the first mid-event token) is discarded as the
    channel switches — exactly the masked target in training;
  - an EVENT action feeds its tokens one per tick; the prediction at its
    last token is the first emission of the following GEN action.

Baselines (same adapted weights, scheduler differs):
  - ``turnbased``: the mid event is withheld until the current generation
    segment finishes (stale tokens are emitted meanwhile), then delivered
    and generation resumes (``gen_b_final``).
  - ``polling``: every K emitted ticks the event queue is polled and the
    whole transcript so far is re-forwarded (fresh full forward, counted
    in tokens_processed); events arriving between polls are invisible
    until the next poll.
"""

from __future__ import annotations

import math
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import StreamingSLM, trim_cache
from .openended import IDLE_TOKEN_TEXT, OEEpisode, score_episode_text
from .train import set_seed

PRIMARY_WINDOW_TOKENS = 256
MID_ROLES = ("fact_update", "barge_in", "distractor", "sensor_anomaly")
CHANNEL_EVENT = 0
CHANNEL_GEN = 1


class DualChannelAdapter(nn.Module):
    """Learned per-channel embedding offsets (event vs generation)."""

    def __init__(self, d_model: int):
        super().__init__()
        self.event_vec = nn.Parameter(torch.empty(d_model))
        self.gen_vec = nn.Parameter(torch.empty(d_model))
        nn.init.normal_(self.event_vec, std=0.02)
        nn.init.normal_(self.gen_vec, std=0.02)

    def offset(self, channel: int, dtype) -> torch.Tensor:
        vec = self.event_vec if channel == CHANNEL_EVENT else self.gen_vec
        return vec.to(dtype)


def attach_adapter(stream_model: StreamingSLM) -> DualChannelAdapter:
    adapter = DualChannelAdapter(stream_model.d_model)
    stream_model.stream_adapter = adapter  # registered submodule
    return adapter


def channel_embeds(stream_model: StreamingSLM, token_ids: torch.Tensor,
                   channels: torch.Tensor) -> torch.Tensor:
    """(B,T) ids + (B,T) channels -> (B,T,d) differentiable embeds."""
    emb = stream_model.token_embeds(token_ids)
    adapter = stream_model.stream_adapter
    off_event = adapter.event_vec.to(emb.dtype)
    off_gen = adapter.gen_vec.to(emb.dtype)
    offsets = torch.where(channels.unsqueeze(-1).bool(), off_gen, off_event)
    return emb + offsets


# ---------------------------------------------------------------------------
# Tokenisation / episode positions
# ---------------------------------------------------------------------------

def resolve_special_ids(tokenizer) -> dict:
    def _conv(tok_str, fallback):
        try:
            v = tokenizer.convert_tokens_to_ids(tok_str)
            if v is not None and v >= 0:
                return int(v)
        except Exception:
            pass
        return fallback

    idle_ids = tokenizer.encode(IDLE_TOKEN_TEXT, add_special_tokens=False)
    if len(idle_ids) != 1:
        raise ValueError(f"' idle' must be a single token, got {idle_ids}")
    eos = getattr(tokenizer, "eos_token_id", None)
    return {
        "im_start": _conv("<|im_start|>", 248045),
        "im_end": _conv("<|im_end|>", 248046),
        "idle": int(idle_ids[0]),
        "eos": int(eos) if eos is not None else 248044,
    }


def _encode(tokenizer, text: str) -> list:
    return [int(t) for t in tokenizer.encode(text, add_special_tokens=False)]


def _decode(tokenizer, token_ids) -> str:
    try:
        return tokenizer.decode([int(t) for t in token_ids])
    except Exception:
        return "".join(f"[{int(t)}]" for t in token_ids)


def framing_tokens(tokenizer, request_text: str, ids: dict) -> list:
    """Chat framing for the initial request, as EVENT positions."""
    return ([ids["im_start"]] + _encode(tokenizer, "user") + _encode(tokenizer, "\n")
            + _encode(tokenizer, request_text) + _encode(tokenizer, "\n")
            + [ids["im_end"]] + _encode(tokenizer, "\n")
            + [ids["im_start"]] + _encode(tokenizer, "assistant") + _encode(tokenizer, "\n"))


def segment_token_lists(ep: OEEpisode, tokenizer, ids: dict) -> list:
    """Per-segment token lists (initial request segment -> chat framing)."""
    out = []
    for seg in ep.segments:
        if seg.kind == "idle":
            out.append([ids["idle"]] * seg.n_idle)
        elif seg.kind == "event" and seg.role == "initial_request":
            out.append(framing_tokens(tokenizer, seg.text, ids))
        elif seg.kind == "event":
            framed = ([ids["im_start"]] + _encode(tokenizer, "user") + _encode(tokenizer, "\n")
                      + _encode(tokenizer, seg.text) + _encode(tokenizer, "\n")
                      + [ids["im_end"]] + _encode(tokenizer, "\n"))
            out.append(framed)
        else:
            out.append(_encode(tokenizer, seg.text))
    return out


SEGMENT_WEIGHTS = {"gen_b": 1.5, "alert": 1.5}


def build_positions(ep: OEEpisode, tokenizer, ids: dict) -> dict:
    """Flatten an episode to training positions with next-token targets.

    target[p] = token[p+1] when position p+1 is a generation/idle
    position, else -100 (event tokens are inputs, never targets).  The
    final position's target is <|im_end|> when the episode ends with a
    generation segment.
    """
    token_lists = segment_token_lists(ep, tokenizer, ids)
    token_ids, channels, roles, kinds = [], [], [], []
    spans = []
    for seg, toks in zip(ep.segments, token_lists):
        start = len(token_ids)
        ch = CHANNEL_EVENT if seg.kind == "event" else CHANNEL_GEN
        token_ids.extend(toks)
        channels.extend([ch] * len(toks))
        roles.extend([seg.role] * len(toks))
        kinds.extend([seg.kind] * len(toks))
        spans.append({"role": seg.role, "kind": seg.kind, "start": start,
                      "end": len(token_ids) - 1})
    targets = [-100] * len(token_ids)
    weights = [0.0] * len(token_ids)
    for p in range(len(token_ids) - 1):
        if channels[p + 1] == CHANNEL_GEN:
            targets[p] = token_ids[p + 1]
            weights[p] = SEGMENT_WEIGHTS.get(roles[p + 1], 1.0)
    if ep.segments and ep.segments[-1].kind == "gen":
        targets[-1] = ids["im_end"]
        weights[-1] = 1.0
    return {"episode": ep, "token_ids": token_ids, "channels": channels,
            "targets": targets, "weights": weights, "roles": roles,
            "kinds": kinds, "spans": spans, "im_end": ids["im_end"]}


def collate_openended(pos_list, stream_model, device, pad_id: int):
    max_t = max(len(p["token_ids"]) for p in pos_list)
    b = len(pos_list)
    token_ids = torch.full((b, max_t), pad_id, dtype=torch.long)
    channels = torch.zeros((b, max_t), dtype=torch.long)
    mask = torch.zeros((b, max_t), dtype=torch.long)
    targets = torch.full((b, max_t), -100, dtype=torch.long)
    weights = torch.zeros((b, max_t))
    for i, p in enumerate(pos_list):
        t = len(p["token_ids"])
        token_ids[i, :t] = torch.tensor(p["token_ids"])
        channels[i, :t] = torch.tensor(p["channels"])
        mask[i, :t] = 1
        targets[i, :t] = torch.tensor(p["targets"])
        weights[i, :t] = torch.tensor(p["weights"], dtype=torch.float32)
    token_ids = token_ids.to(device)
    embeds = channel_embeds(stream_model, token_ids, channels.to(device))
    return embeds, mask.to(device), targets.to(device), weights.to(device)


def _trunk_hidden(stream_model, inputs_embeds, attention_mask=None):
    try:
        out = stream_model._trunk_forward(inputs_embeds, attention_mask=attention_mask, use_cache=False)
    except Exception:
        out = stream_model._trunk_forward(inputs_embeds, attention_mask=None, use_cache=False)
    return out.last_hidden_state


@torch.no_grad()
def tf_loss(stream_model, pos_list, device, batch_size: int = 4) -> float:
    stream_model.eval()
    total, seen = 0.0, 0
    for i in range(0, len(pos_list), batch_size):
        chunk = pos_list[i:i + batch_size]
        embeds, mask, targets, weights = collate_openended(chunk, stream_model, device, chunk[0]["im_end"])
        hidden = _trunk_hidden(stream_model, embeds, mask)
        sel = targets != -100
        if not sel.any():
            continue
        logits = stream_model.lm_logits(hidden[sel])
        ce = F.cross_entropy(logits.float(), targets[sel], reduction="none")
        w = weights[sel]
        total += float((ce * w).sum().item())
        seen += float(w.sum().item())
    return total / max(seen, 1.0)


def _state4(stream_model) -> dict:
    keep = {}
    wanted = set()
    for n, p in stream_model.named_parameters():
        if p.requires_grad:
            keep[n] = p.detach().cpu().clone()
            wanted.add(n)
    return keep


def _restore4(stream_model, state: dict) -> None:
    params = dict(stream_model.named_parameters())
    with torch.no_grad():
        for name, value in state.items():
            if name in params:
                params[name].copy_(value.to(params[name].device))


def train_openended(stream_model, train_pos, val_pos, device, epochs=3, lr=2e-4,
                    batch_size=4, seed=0, weight_decay=0.01, length_grouped=False) -> dict:
    """LoRA + adapter training on next-token targets at gen/idle positions.

    Checkpoint selection (pre-registered): lowest teacher-forced val loss
    on generation/idle targets; best epoch restored.
    """
    set_seed(seed)
    stream_model.to(device)
    # Trainable set is exactly LoRA (backbone requires_grad) + adapter vecs.
    # The Phase 1 projector/head/tick embedding are unused in Phase 4 and
    # are frozen by the caller; exclude them explicitly regardless.
    params = list(stream_model.stream_adapter.parameters())
    params += [p for _n, p in stream_model.backbone_outer.named_parameters() if p.requires_grad]
    params = [p for p in params if p.requires_grad]
    if not params:
        raise RuntimeError("no trainable parameters")
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    steps_per_epoch = max(math.ceil(len(train_pos) / batch_size), 1)
    total_steps = max(epochs * steps_per_epoch, 1)
    warmup = max(int(0.05 * total_steps), 1)

    def lr_at(step):
        if step < warmup:
            return lr * (step + 1) / warmup
        prog = (step - warmup) / max(total_steps - warmup, 1)
        return lr * 0.5 * (1.0 + math.cos(math.pi * prog))

    rng = random.Random(seed)
    order = list(range(len(train_pos)))
    history, best_loss, best_state, best_epoch = [], float("inf"), None, -1
    step, skipped = 0, 0
    started = time.perf_counter()
    val_loss0 = tf_loss(stream_model, val_pos, device, batch_size)
    print(f"val TF loss (untrained): {val_loss0:.4f}", flush=True)
    for epoch in range(epochs):
        stream_model.train()
        if length_grouped:
            # Length-bucketed batches (batch order shuffled) with a token
            # budget: keeps padding blow-up from long-idle augmentation
            # episodes bounded and caps activation memory (a batch of four
            # ~700-token episodes OOMs a 22GB L4 at batch_size=4).
            token_budget = 1000
            by_len = sorted(order, key=lambda j: len(train_pos[j]["token_ids"]))
            batches, cur = [], []
            for j in by_len:
                cur_len = len(train_pos[j]["token_ids"])
                if cur and (len(cur) >= batch_size
                            or (len(cur) + 1) * cur_len > token_budget):
                    batches.append(cur)
                    cur = []
                cur.append(j)
            if cur:
                batches.append(cur)
            rng.shuffle(batches)
            epoch_batches = batches
        else:
            rng.shuffle(order)
            epoch_batches = [order[i:i + batch_size]
                             for i in range(0, len(order), batch_size)]
        ep_loss, seen_w = 0.0, 0.0
        for batch_idx in epoch_batches:
            chunk = [train_pos[j] for j in batch_idx]
            for g in optimizer.param_groups:
                g["lr"] = lr_at(step)
            optimizer.zero_grad(set_to_none=True)
            embeds, mask, targets, weights = collate_openended(chunk, stream_model, device, chunk[0]["im_end"])
            hidden = _trunk_hidden(stream_model, embeds, mask)
            sel = targets != -100
            logits = stream_model.lm_logits(hidden[sel])
            ce = F.cross_entropy(logits.float(), targets[sel], reduction="none")
            w = weights[sel]
            loss = (ce * w).sum() / w.sum().clamp(min=1.0)
            if not torch.isfinite(loss):
                skipped += 1
                optimizer.zero_grad(set_to_none=True)
                step += 1
                continue
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
            if not torch.isfinite(grad_norm):
                skipped += 1
                optimizer.zero_grad(set_to_none=True)
                step += 1
                continue
            optimizer.step()
            step += 1
            ep_loss += float(loss.item()) * float(w.sum().item())
            seen_w += float(w.sum().item())
        val_loss = tf_loss(stream_model, val_pos, device, batch_size)
        history.append({"epoch": epoch, "train_loss": ep_loss / max(seen_w, 1.0),
                        "val_tf_loss": float(val_loss),
                        "elapsed_s_cumulative": float(time.perf_counter() - started)})
        print(f"epoch {epoch}: train_loss={history[-1]['train_loss']:.4f} "
              f"val_tf_loss={val_loss:.4f}", flush=True)
        if val_loss < best_loss:
            best_loss, best_epoch = float(val_loss), epoch
            best_state = _state4(stream_model)
    if best_state is not None:
        _restore4(stream_model, best_state)
    return {
        "history": history,
        "best_epoch": int(best_epoch),
        "best_val_tf_loss": float(best_loss),
        "initial_val_tf_loss": float(val_loss0),
        "trainable_param_count": int(sum(p.numel() for p in params)),
        "trainable_param_names_sample": [n for n, p in stream_model.named_parameters() if p.requires_grad][:5],
        "optimizer_steps": int(step),
        "skipped_nonfinite_batches": int(skipped),
        "lr": float(lr), "epochs": int(epochs), "batch_size": int(batch_size),
        "checkpoint_selection": "lowest teacher-forced val TF loss (gen/idle targets); best epoch restored",
        "wall_time_s": float(time.perf_counter() - started),
    }


# ---------------------------------------------------------------------------
# Free-generation schedulers
# ---------------------------------------------------------------------------

def planned_actions(ep: OEEpisode, tokenizer, ids: dict) -> list:
    token_lists = segment_token_lists(ep, tokenizer, ids)
    actions = []
    for seg, toks in zip(ep.segments, token_lists):
        if seg.kind == "event":
            actions.append({"type": "event", "role": seg.role, "tokens": toks})
        elif seg.kind == "idle":
            actions.append({"type": "idle", "role": "idle", "n": len(toks),
                            "teacher_len": len(toks)})
        else:
            final = seg.role in ("gen_b", "alert")
            actions.append({"type": "gen", "role": seg.role,
                            "teacher_len": len(toks),
                            "budget": len(toks) + (24 if final else 0),
                            "stop_on_im_end": final})
    return actions


def _turnbased_actions(actions, ep: OEEpisode):
    for i, a in enumerate(actions):
        if a["type"] == "event" and a["role"] in MID_ROLES:
            if ep.category == "silent_monitor":
                extra = {"type": "idle", "role": "idle_wait_turn",
                         "n": int(ep.meta.get("remaining_idle_after_anomaly", 20)),
                         "teacher_len": int(ep.meta.get("remaining_idle_after_anomaly", 20))}
                return actions[:i] + [extra] + actions[i:]
            stale = dict(actions[i + 1]); stale["role"] = "gen_b_stale"
            final = dict(actions[i + 1]); final["role"] = "gen_b_final"
            return actions[:i] + [stale, actions[i], final]
    return actions


class _Runner:
    def __init__(self, stream_model, tokenizer, ids, device, window=PRIMARY_WINDOW_TOKENS,
                 want_hidden=False, measure=False):
        self.sm = stream_model
        self.tok = tokenizer
        self.ids = ids
        self.device = device
        self.window = window
        self.want_hidden = want_hidden
        self.measure = measure
        self.cache = None
        self.tick = 0
        self.pending_id = None
        self.pending_tick = -1
        self.steps = []
        self.emissions = []
        self.hiddens = []
        self.times_ms = []
        self.vram_mb = []
        self.events = []
        self.stop_ids = {ids["im_end"], ids["eos"]}

    def feed(self, token_id: int, channel: int, role: str):
        sm = self.sm
        t0 = time.perf_counter()
        inp = torch.tensor([[int(token_id)]], device=self.device)
        base_emb = sm.token_embeds(inp)
        emb = base_emb + sm.stream_adapter.offset(channel, base_emb.dtype)
        hidden, self.cache = sm.step_embeds(emb, self.cache, self.tick, window=self.window)
        h = hidden[0] if hidden.dim() > 1 else hidden
        logits = sm.lm_logits(h.unsqueeze(0).float())[0]
        self.pending_id = int(torch.argmax(logits).item())
        self.pending_tick = self.tick
        self.steps.append({"tick": self.tick, "channel": int(channel), "role": role,
                           "input_id": int(token_id), "input_text": _decode(self.tok, [int(token_id)]),
                           "emitted_id": self.pending_id,
                           "emitted_text": _decode(self.tok, [self.pending_id])})
        if self.want_hidden:
            self.hiddens.append(h.detach().float().cpu().numpy().astype(np.float16))
        if self.measure and self.device == "cuda":
            torch.cuda.synchronize(self.device)
        if self.measure:
            self.times_ms.append((time.perf_counter() - t0) * 1000.0)
            if self.device == "cuda":
                self.vram_mb.append(torch.cuda.memory_allocated() / 1e6)
        self.tick += 1
        return h

    def do_event(self, action):
        start = self.tick
        for tid in action["tokens"]:
            self.feed(tid, CHANNEL_EVENT, action["role"])
        ev = {"role": action["role"], "start_tick": start, "end_tick": self.tick - 1,
              "token_ids": [int(t) for t in action["tokens"]]}
        self.events.append(ev)
        return ev

    def do_gen(self, action):
        out_ids = []
        for _ in range(action["budget"]):
            if self.pending_id is None:
                break
            em, em_tick = self.pending_id, self.pending_tick
            self.emissions.append({"tick": em_tick, "id": em,
                                   "text": _decode(self.tok, [em]), "role": action["role"]})
            out_ids.append(em)
            if action.get("stop_on_im_end") and em in self.stop_ids:
                break
            self.feed(em, CHANNEL_GEN, action["role"])
        return out_ids

    def do_idle(self, action):
        out_ids = []
        for _ in range(action["n"]):
            if self.pending_id is None:
                self.feed(self.ids["idle"], CHANNEL_GEN, action["role"])
            em, em_tick = self.pending_id, self.pending_tick
            self.emissions.append({"tick": em_tick, "id": em,
                                   "text": _decode(self.tok, [em]), "role": action["role"]})
            out_ids.append(em)
            self.feed(em, CHANNEL_GEN, action["role"])
        return out_ids

    def run(self, actions):
        for a in actions:
            if a["type"] == "event":
                self.do_event(a)
            elif a["type"] == "gen":
                self.do_gen(a)
            elif a["type"] == "idle":
                self.do_idle(a)
        return self


def _gen_texts_from_emissions(emissions, tokenizer) -> dict:
    by_role: dict[str, list] = {}
    for e in emissions:
        if e["role"] == "idle" or e["role"] == "idle_wait_turn":
            continue
        by_role.setdefault(e["role"], []).append(e["id"])
    out = {}
    for role, id_list in by_role.items():
        # stop-token ids are dropped from display text by the caller when scoring;
        # decode keeps them harmless (rubric checks substrings).
        out[role] = _decode(tokenizer, id_list)
    return out


def _strip_stop_tokens(text: str, tokenizer, ids) -> str:
    for sid in (ids["im_end"], ids["eos"]):
        piece = _decode(tokenizer, [sid])
        if piece:
            text = text.replace(piece, "")
    return text


def _finalize_record(ep, runner: _Runner, tokenizer, ids, mode, extra_compute=None) -> dict:
    gen_texts = {r: _strip_stop_tokens(t, tokenizer, ids)
                 for r, t in _gen_texts_from_emissions(runner.emissions, tokenizer).items()}
    mid = None
    for ev in runner.events:
        if ev["role"] in MID_ROLES:
            mid = ev
            break
    idle_ems = [e for e in runner.emissions if e["role"] in ("idle", "idle_wait_turn")]
    false_alarms = [e["tick"] for e in idle_ems if e["id"] != ids["idle"]]
    # post-event generated text for the rubric
    if ep.category == "silent_monitor":
        post_text = gen_texts.get("alert", "")
    elif mode == "turnbased":
        post_text = gen_texts.get("gen_b_final", "")
    else:
        post_text = gen_texts.get("gen_b", "")
    gen_a_text = gen_texts.get("gen_a", "")
    score = score_episode_text(ep, post_text, extra={"gen_a_text": gen_a_text,
                                                     "false_alarms": len(false_alarms)})
    # cat3 exact-tick: alert must start at the first emission after the anomaly
    # event ends (its tick == anomaly end_tick); idle-only: 0 false alarms.
    alert_latency = None
    if ep.category == "silent_monitor" and ep.subtype == "anomaly" and mid is not None:
        alert_ems = [e for e in runner.emissions if e["role"] == "alert"]
        if alert_ems:
            alert_latency = int(alert_ems[0]["tick"] - mid["end_tick"])
    first_post_tick = None
    if mid is not None:
        cands = [e["tick"] for e in runner.emissions
                 if e["role"] in ("gen_b", "gen_b_final", "alert")
                 and e["tick"] >= mid["start_tick"]]
        if cands:
            first_post_tick = int(min(cands))
    rec = {
        "seed": ep.seed, "split": ep.split, "category": ep.category,
        "subtype": ep.subtype, "mode": mode,
        "meta": {k: v for k, v in ep.meta.items() if k != "distractor_strs"},
        "distractor_strs": ep.meta.get("distractor_strs", []),
        "events": runner.events,
        "mid_event": mid,
        "arrival_tick": (mid["start_tick"] if mid else None),
        "first_post_event_emission_tick": first_post_tick,
        "post_event_latency_ticks": (int(first_post_tick - mid["start_tick"])
                                     if (mid and first_post_tick is not None) else None),
        "alert_latency_from_anomaly_end_ticks": alert_latency,
        "false_alarm_ticks": false_alarms,
        "false_alarms": len(false_alarms),
        "idle_emission_ticks": [e["tick"] for e in idle_ems],
        "gen_texts": {_k: _v for _k, _v in gen_texts.items()},
        "post_event_text": post_text,
        "score": score,
        "ticks_fed": runner.tick,
        "emissions": runner.emissions,
        "steps": runner.steps,
    }
    if runner.hiddens:
        rec["_hidden"] = np.stack(runner.hiddens)
    if runner.times_ms:
        rec["per_tick_ms"] = runner.times_ms
        rec["vram_mb_series"] = runner.vram_mb
    if extra_compute:
        rec["compute"] = extra_compute
    return rec


@torch.no_grad()
def stream_eval_openended(stream_model, ep: OEEpisode, tokenizer, ids, device,
                          mode: str = "streaming", window=PRIMARY_WINDOW_TOKENS,
                          want_hidden=False, measure=False) -> dict:
    was_training = stream_model.training
    stream_model.eval()
    try:
        actions = planned_actions(ep, tokenizer, ids)
        if mode == "turnbased":
            actions = _turnbased_actions(actions, ep)
        runner = _Runner(stream_model, tokenizer, ids, device, window=window,
                         want_hidden=want_hidden, measure=measure)
        if measure and device == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        runner.run(actions)
        wall = time.perf_counter() - t0
        rec = _finalize_record(ep, runner, tokenizer, ids, mode,
                               extra_compute={"wall_s": float(wall),
                                              "forwards": int(runner.tick),
                                              "window_tokens": window})
        return rec
    finally:
        if was_training:
            stream_model.train()


# ---------------------------------------------------------------------------
# Polling baseline (re-prompt every K ticks)
# ---------------------------------------------------------------------------

@torch.no_grad()
def polling_eval_openended(stream_model, ep: OEEpisode, tokenizer, ids, device,
                           K: int = 20, window=PRIMARY_WINDOW_TOKENS) -> dict:
    """Periodic polling: every K emitted ticks, append newly-known events to
    the transcript and re-forward the whole transcript.  Events landing
    between polls are invisible (latency = poll quantization)."""
    was_training = stream_model.training
    stream_model.eval()
    try:
        actions = planned_actions(ep, tokenizer, ids)
        # streaming-schedule arrival ticks per event action
        pos = 0
        arrivals = []  # (tick, role, tokens)
        teacher_total = 0
        for a in actions:
            if a["type"] == "event":
                arrivals.append((pos, a["role"], a["tokens"]))
                pos += len(a["tokens"])
            elif a["type"] == "gen":
                pos += a["teacher_len"]
            else:
                pos += a["n"]
        teacher_total = pos
        mid_arrival = next((t for t, r, _ in arrivals if r in MID_ROLES), None)

        transcript_ids: list = []
        transcript_ch: list = []
        known_roles = set()
        tokens_processed = 0
        forwards = 0

        def add_action(a):
            transcript_ids.extend(a["tokens"])
            transcript_ch.extend([CHANNEL_EVENT] * len(a["tokens"]))

        # initial request known at tick 0
        for a in actions:
            if a["type"] == "event" and a["role"] == "initial_request":
                add_action(a)
                known_roles.add(a["role"])

        def full_forward():
            nonlocal tokens_processed, forwards
            ids_t = torch.tensor([transcript_ids], device=device)
            ch_t = torch.tensor([transcript_ch], device=device)
            embeds = channel_embeds(stream_model, ids_t, ch_t)
            out = stream_model._trunk_forward(embeds, use_cache=True)
            tokens_processed += len(transcript_ids)
            forwards += 1
            cache = StreamingSLM._out_cache(out)
            cache = trim_cache(cache, sink=4, window=window) if cache is not None else cache
            hidden_last = out.last_hidden_state[0, -1, :]
            logits = stream_model.lm_logits(hidden_last.unsqueeze(0).float())[0]
            return cache, int(torch.argmax(logits).item())

        started = time.perf_counter()
        cache, pending = full_forward()
        cur_pos = len(transcript_ids)  # next fed position index
        emissions = []
        mid_known_tick = None
        finished = False
        max_emissions = teacher_total + 80
        stop_ids = {ids["im_end"], ids["eos"]}
        known_idx = {0}  # arrivals indices already added (initial handled separately)

        # mark initial arrival as known
        for idx, (t, r, _toks) in enumerate(arrivals):
            if r == "initial_request":
                known_idx.add(idx)

        while len(emissions) < max_emissions and not finished:
            # one chunk of up to K emissions
            for _ in range(K):
                if len(emissions) >= max_emissions:
                    break
                phase = "post_mid" if mid_known_tick is not None else "pre_mid"
                em = pending
                tick_now = cur_pos - 1
                emissions.append({"tick": int(tick_now), "id": int(em),
                                  "text": _decode(tokenizer, [em]), "role": phase})
                if mid_known_tick is not None and em in stop_ids:
                    finished = True
                    break
                # feed emission
                inp = torch.tensor([[em]], device=device)
                emb = stream_model.token_embeds(inp) + stream_model.stream_adapter.offset(
                    CHANNEL_GEN, stream_model.token_embeds(inp).dtype)
                hidden, cache = stream_model.step_embeds(emb, cache, cur_pos, window=window)
                forwards += 1
                tokens_processed += 1
                h = hidden[0] if hidden.dim() > 1 else hidden
                logits = stream_model.lm_logits(h.unsqueeze(0).float())[0]
                pending = int(torch.argmax(logits).item())
                transcript_ids.append(int(em))
                transcript_ch.append(CHANNEL_GEN)
                cur_pos += 1
            if finished or len(emissions) >= max_emissions:
                break
            # poll: append events whose arrival tick <= cur_pos (known now)
            added_mid = False
            for idx, (t, r, toks) in enumerate(arrivals):
                if idx in known_idx:
                    continue
                if t <= cur_pos:
                    transcript_ids.extend(toks)
                    transcript_ch.extend([CHANNEL_EVENT] * len(toks))
                    known_idx.add(idx)
                    cur_pos += len(toks)
                    if r in MID_ROLES and mid_known_tick is None:
                        mid_known_tick = int(cur_pos - len(toks))
                        added_mid = True
            cache, pending = full_forward()
            cur_pos = len(transcript_ids)
        wall = time.perf_counter() - started

        pre_text = _decode(tokenizer, [e["id"] for e in emissions if e["role"] == "pre_mid"])
        post_text = _strip_stop_tokens(
            _decode(tokenizer, [e["id"] for e in emissions if e["role"] == "post_mid"]), tokenizer, ids)
        pre_clean = _strip_stop_tokens(pre_text, tokenizer, ids)
        # false alarms: non-idle emissions in idle phases before alert (cat3):
        # any non-idle emission while the mid event is not yet known counts
        # when the episode is silent-monitoring (model should idle).
        false_alarms = 0
        if ep.category == "silent_monitor":
            false_alarms = sum(1 for e in emissions
                               if e["role"] == "pre_mid" and e["id"] != ids["idle"])
        # gen_a approximation for cat4 rubric: pre_mid text (original task start)
        score = score_episode_text(
            ep, post_text,
            extra={"gen_a_text": pre_clean, "false_alarms": int(false_alarms)})
        alert_latency = None
        if ep.category == "silent_monitor" and mid_known_tick is not None:
            post_ems = [e for e in emissions if e["role"] == "post_mid"]
            if post_ems:
                alert_latency = int(post_ems[0]["tick"] - (mid_arrival or 0))
        return {
            "seed": ep.seed, "split": ep.split, "category": ep.category,
            "subtype": ep.subtype, "mode": "polling", "K": int(K),
            "meta": {k: v for k, v in ep.meta.items() if k != "distractor_strs"},
            "distractor_strs": ep.meta.get("distractor_strs", []),
            "arrival_tick": mid_arrival,
            "mid_known_tick": mid_known_tick,
            "knowledge_latency_ticks": (int(mid_known_tick - mid_arrival)
                                        if (mid_known_tick is not None and mid_arrival is not None) else None),
            "alert_latency_from_anomaly_end_ticks": alert_latency,
            "false_alarms": int(false_alarms),
            "pre_mid_text": pre_clean,
            "post_event_text": post_text,
            "gen_texts": {"pre_mid": pre_clean, "post_mid": post_text},
            "score": score,
            "emissions": emissions,
            "compute": {"wall_s": float(wall), "forwards": int(forwards),
                        "tokens_processed": int(tokens_processed),
                        "polls": int(forwards - len(emissions)) if forwards >= len(emissions) else 0,
                        "K": int(K), "teacher_ticks": int(teacher_total)},
        }
    finally:
        if was_training:
            stream_model.train()


# ---------------------------------------------------------------------------
# Brain-monitor probes (Phase 4 targets)
# ---------------------------------------------------------------------------

def probe_labels(pos: dict, ep: OEEpisode) -> dict:
    """Per-position probe targets from a build_positions dict."""
    T = len(pos["token_ids"])
    spans = pos["spans"]
    mid_start = None
    mid_end = None
    for sp in spans:
        if sp["role"] in MID_ROLES or sp["role"] == "sensor_normal":
            mid_start = sp["start"]; mid_end = sp["end"]
            break
    relevant = bool(ep.meta.get("relevant_mid"))
    interruption = np.zeros(T, dtype=int)
    if relevant and mid_start is not None:
        interruption[mid_start:] = 1
    dvr_mask = np.zeros(T, dtype=bool)
    dvr = np.zeros(T, dtype=int)
    if mid_start is not None:
        dvr_mask[mid_start:] = True
        dvr[mid_start:] = 1 if relevant else 0
    goal = np.zeros(T, dtype=int)
    if ep.category == "barge_in":
        for sp in spans:
            if sp["role"] == "barge_in":
                goal[sp["end"]:] = 1
    return {"interruption_detected": interruption,
            "distractor_vs_relevant": dvr, "dvr_mask": dvr_mask,
            "current_goal_shift": goal, "mid_start": mid_start, "mid_end": mid_end}


@torch.no_grad()
def collect_tf_hidden(stream_model, eps, tokenizer, ids, device, batch_size: int = 4) -> list:
    stream_model.eval()
    bundles = []
    pos_list = [build_positions(ep, tokenizer, ids) for ep in eps]
    for i in range(0, len(pos_list), batch_size):
        chunk = pos_list[i:i + batch_size]
        embeds, mask, _t, _w = collate_openended(chunk, stream_model, device, chunk[0]["im_end"])
        hidden = _trunk_hidden(stream_model, embeds, mask)
        for j, p in enumerate(chunk):
            ep = p["episode"]
            lab = probe_labels(p, ep)
            bundles.append({
                "episode": ep,
                "hidden": hidden[j, :len(p["token_ids"])].detach().float().cpu().numpy(),
                "roles": p["roles"], "kinds": p["kinds"],
                **lab,
            })
    return bundles


def train_and_evaluate_probes4(train_bundles, val_bundles, test_bundles, device="cuda",
                               streaming_records_by_seed: dict | None = None,
                               probe_sink: dict | None = None) -> dict:
    from .monitor import _probe_predict, _train_logreg

    def _stack(bundles, key, mask_key=None):
        Xs, ys = [], []
        for b in bundles:
            h = b["hidden"]
            y = b[key]
            if mask_key:
                m = b[mask_key]
                Xs.append(h[m]); ys.append(y[m])
            else:
                Xs.append(h); ys.append(y)
        if not Xs:
            return np.zeros((0, bundles[0]["hidden"].shape[1])) if bundles else None, np.array([])
        return np.concatenate(Xs), np.concatenate(ys)

    targets = ["interruption_detected", "distractor_vs_relevant", "current_goal_shift"]
    probes = {}
    Xtr_all = np.concatenate([b["hidden"] for b in train_bundles]) if train_bundles else None
    for name in targets:
        mask_key = "dvr_mask" if name == "distractor_vs_relevant" else None
        _Xtr, ytr = _stack(train_bundles, name, mask_key)
        if ytr is None or len(np.unique(ytr)) < 2:
            probes[name] = None
        else:
            Xuse = _Xtr
            probes[name] = _train_logreg(Xuse, ytr, 2, device)
    if probe_sink is not None:
        probe_sink.update(probes)

    def evaluate(bundles, label):
        out = {"split": label, "episodes": len(bundles)}
        for name in targets:
            probe = probes.get(name)
            if probe is None:
                out[name] = None
                continue
            mask_key = "dvr_mask" if name == "distractor_vs_relevant" else None
            X, y = _stack(bundles, name, mask_key)
            if y is None or len(y) == 0:
                out[name] = None
                continue
            probs = _probe_predict(probe, X, device)
            pred = probs.argmax(axis=1)
            out[name] = {"accuracy": float((pred == y).mean()), "n": int(len(y)),
                         "pos_rate": float(y.mean())}
        # lead times: interruption probe crossing vs emitted pivot (streaming rec)
        leads, lat_from_start = [], []
        cross_rate = 0
        n_rel = 0
        probe = probes.get("interruption_detected")
        if probe is not None:
            for b in bundles:
                ep = b["episode"]
                if not ep.meta.get("relevant_mid") or b["mid_start"] is None:
                    continue
                n_rel += 1
                probs = _probe_predict(probe, b["hidden"], device)
                p1 = probs[:, 1]
                cross = None
                for t in range(b["mid_start"], len(p1)):
                    if p1[t] > 0.5:
                        cross = t
                        break
                if cross is not None:
                    cross_rate += 1
                    lat_from_start.append(int(cross - b["mid_start"]))
                    rec = (streaming_records_by_seed or {}).get((ep.seed, ep.category)) or (streaming_records_by_seed or {}).get(ep.seed)
                    emit_tick = None
                    if rec is not None and rec.get("first_post_event_emission_tick") is not None:
                        emit_tick = rec["first_post_event_emission_tick"]
                    elif b["mid_end"] is not None:
                        emit_tick = b["mid_end"]
                    if emit_tick is not None:
                        leads.append(int(emit_tick - cross))
        out["interruption_lead_time"] = {
            "relevant_episodes": int(n_rel),
            "crossing_rate": float(cross_rate / n_rel) if n_rel else None,
            "latency_from_mid_event_start_ticks": {
                "mean": float(np.mean(lat_from_start)) if lat_from_start else None,
                "median": float(np.median(lat_from_start)) if lat_from_start else None,
                "values": [int(v) for v in lat_from_start]},
            "lead_before_emitted_pivot_ticks": {
                "mean": float(np.mean(leads)) if leads else None,
                "median": float(np.median(leads)) if leads else None,
                "values": [int(v) for v in leads]},
        }
        return out

    return {
        "probe_targets": {
            "interruption_detected": "1 at/after the first relevant mid event (fact_update/barge_in/sensor_anomaly); 0 in distractor/idle-only episodes",
            "distractor_vs_relevant": "positions at/after the mid event only: 1=relevant event episode, 0=distractor or normal-reading episode",
            "current_goal_shift": "1 at/after the barge-in event end in barge_in episodes; 0 elsewhere",
        },
        "train_steps": int(Xtr_all.shape[0]) if Xtr_all is not None else 0,
        "val": evaluate(val_bundles, "val"),
        "test": evaluate(test_bundles, "test"),
        "note": "probes trained on train-split TF hidden states only; lead = emitted pivot tick (streaming record) minus probe crossing tick",
    }
