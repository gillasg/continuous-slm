"""Phase 2 joint training + full-duplex streaming pivot evaluation.

Architecture kept from Phase 1: frozen backbone trunk, ONE shared learned
sensory projector + tick embedding feeding one position per 10 Hz tick
(world ticks use ``tick_embedding + projector(x_t)``; generation ticks use
the real token embedding), bounded sink+rolling cache (semantics for the
hybrid Qwen3.5 trunk are documented in ``model.trim_cache``), and the
idle/act/alert head on the last hidden state.

Training is joint multi-task, pre-registered here before the run:

- Phase 1 episodes contribute per-tick CE on the head (balanced class
  weights, as Phase 1).
- Pivot episodes contribute LM CE on the *next word* at token ticks
  (teacher-forced inputs), with fact-slot outputs weighted 5x.  Gradients
  reach the projector only through world/announce positions -- that is
  the learned steering the pivot benchmark tests.
- Total loss = head_CE + 2.0 * pivot_LM_CE.
- Checkpoint selection: combined score 0.5*(Phase1 val macro-F1 +
  pivot val slot logit-choice accuracy), best epoch restored.
- LoRA trigger (unchanged from Phase 1, pre-registered): rank-8 LoRA is
  trained only if the restored head-only arm's Phase 1 validation
  macro-F1 is < 0.85.  The pivot val accuracy is reported but does NOT
  fire LoRA by itself.
"""

from __future__ import annotations

import math
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from .generator import FEATURE_DIM
from .metrics import tick_metrics
from .pivot import (DESTINATIONS, FACT_SLOT_OUTPUT_WORDS, NUM_FACTS,
                    TEMPLATE_WORDS, PivotEpisode, resolve_template_word)
from .train import _restore_state, _trainable_state, collate, evaluate_full_forward, set_seed

PRIMARY_WINDOW_TOKENS = 64
FACT_SLOT_WEIGHT = 5.0
PIVOT_LOSS_WEIGHT = 2.0
LORA_TRIGGER_VAL_MACRO_F1 = 0.85


def resolve_word_token_ids(tokenizer, words) -> dict[str, int]:
    out = {}
    for w in words:
        ids = tokenizer.encode(w, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"word {w!r} encodes to {len(ids)} tokens {ids}, expected 1")
        out[w] = int(ids[0])
    return out


def template_word_ids(tokenizer) -> dict[str, int]:
    words = set()
    for w in TEMPLATE_WORDS:
        if w == "{fact}":
            words.update(" " + d for d in DESTINATIONS)
        else:
            words.add(w)
    return resolve_word_token_ids(tokenizer, sorted(words))


def fact_token_id_list(word_ids: dict[str, int]) -> list[int]:
    return [word_ids[" " + d] for d in DESTINATIONS]


def _output_word_str(step, episode: PivotEpisode) -> str:
    if step.output_word_idx in FACT_SLOT_OUTPUT_WORDS:
        return " " + DESTINATIONS[int(step.output_fact)]
    return resolve_template_word(int(step.output_word_idx), episode.fact0)


def collate_pivot(episodes, stream_model, word_ids: dict[str, int], device: str):
    """Build padded (inputs_embeds, attention_mask, targets, weights).

    targets[t] = token id the model must predict *after* position t
    (next utterance word) for token ticks, else -100.  weights are 5.0 at
    fact-slot outputs, 1.0 at other token ticks.

    The embedding tensor is built differentiably: world rows come from
    ``tick_embedding + projector(features)`` (gradients flow to the
    projector), token rows from the frozen token embedder.
    """
    max_t = max(ep.ticks for ep in episodes)
    feats = torch.zeros(len(episodes), max_t, FEATURE_DIM)
    token_ids = torch.zeros(len(episodes), max_t, dtype=torch.long)
    is_token = torch.zeros(len(episodes), max_t, dtype=torch.bool)
    mask = torch.zeros(len(episodes), max_t, dtype=torch.long)
    targets = torch.full((len(episodes), max_t), -100, dtype=torch.long)
    weights = torch.zeros(len(episodes), max_t)
    for i, ep in enumerate(episodes):
        for step in ep.steps:
            t = step.tick
            mask[i, t] = 1
            if step.kind == "token":
                is_token[i, t] = True
                token_ids[i, t] = word_ids[step.input_word]
                targets[i, t] = word_ids[_output_word_str(step, ep)]
                weights[i, t] = FACT_SLOT_WEIGHT if step.output_word_idx in FACT_SLOT_OUTPUT_WORDS else 1.0
            else:
                feats[i, t] = torch.from_numpy(step.features)
    world_emb = stream_model.tick_embedding + stream_model.projector(feats.to(device).float())
    token_emb = stream_model.token_embeds(token_ids.to(device))
    world_emb = world_emb.to(token_emb.dtype)
    embeds = torch.where(is_token.unsqueeze(-1).to(device), token_emb, world_emb)
    return (embeds, mask.to(device), targets.to(device), weights.to(device))


def _trunk_hidden(stream_model, inputs_embeds, attention_mask=None):
    try:
        out = stream_model._trunk_forward(inputs_embeds, attention_mask=attention_mask, use_cache=False)
    except Exception:
        out = stream_model._trunk_forward(inputs_embeds, attention_mask=None, use_cache=False)
    return out.last_hidden_state


@torch.no_grad()
def pivot_slot_accuracy_tf(stream_model, episodes, word_ids, fact_ids, device,
                           batch_size: int = 8) -> dict:
    """Teacher-forced slot logit-choice accuracy (candidate argmax)."""
    stream_model.eval()
    stats = {"pivot": [0, 0], "control": [0, 0]}  # correct, total
    for i in range(0, len(episodes), batch_size):
        chunk = episodes[i:i + batch_size]
        embeds, mask, _t, _w = collate_pivot(chunk, stream_model, word_ids, device)
        hidden = _trunk_hidden(stream_model, embeds, mask)
        for j, ep in enumerate(chunk):
            group = "pivot" if ep.is_pivot else "control"
            for sstep in ep.slot_steps():
                logits = stream_model.lm_logits(hidden[j, sstep.tick, :].float())
                cand = logits[fact_ids]
                choice = int(torch.argmax(cand).item())
                stats[group][1] += 1
                stats[group][0] += int(choice == sstep.current_fact)
    out = {}
    tot_c = tot_n = 0
    for g, (c, n) in stats.items():
        out[g] = {"correct": c, "slots": n, "accuracy": float(c / n) if n else None}
        tot_c += c
        tot_n += n
    out["overall_accuracy"] = float(tot_c / tot_n) if tot_n else None
    return out


def train_joint(stream_model, train_eps_p1, val_eps_p1, train_eps_pivot, val_eps_pivot,
                word_ids, fact_ids, device, epochs=10, lr=1e-3, batch_size=8,
                seed=0, weight_decay=0.01, pivot_loss_weight=PIVOT_LOSS_WEIGHT) -> dict:
    """Joint Phase1-head + pivot-LM training (see module docstring)."""
    set_seed(seed)
    stream_model.to(device)
    params = [p for p in stream_model.trainable_parameters() if p.requires_grad]
    if not params:
        raise RuntimeError("no trainable parameters")
    counts = np.bincount(np.concatenate([ep.labels for ep in train_eps_p1]),
                         minlength=3).astype(np.float64)
    weights = counts.sum() / (3.0 * np.maximum(counts, 1.0))
    class_weights = torch.tensor(weights, dtype=torch.float32, device=device)
    head_criterion = torch.nn.CrossEntropyLoss(weight=class_weights, ignore_index=-100)
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    steps_per_epoch = max(math.ceil(len(train_eps_p1) / batch_size),
                          math.ceil(len(train_eps_pivot) / batch_size))
    total_steps = max(epochs * steps_per_epoch, 1)
    warmup = max(int(0.05 * total_steps), 1)

    def lr_at(step):
        if step < warmup:
            return lr * (step + 1) / warmup
        prog = (step - warmup) / max(total_steps - warmup, 1)
        return lr * 0.5 * (1.0 + math.cos(math.pi * prog))

    rng = random.Random(seed)
    order_p1 = list(range(len(train_eps_p1)))
    order_pv = list(range(len(train_eps_pivot)))
    history = []
    best_score, best_state, best_epoch = -1.0, None, -1
    step = 0
    skipped_nonfinite = 0
    started = time.perf_counter()
    for epoch in range(epochs):
        stream_model.train()
        rng.shuffle(order_p1)
        rng.shuffle(order_pv)
        n_batches = steps_per_epoch
        ep_loss1 = ep_loss2 = 0.0
        nb1 = nb2 = 0
        for b in range(n_batches):
            for group in optimizer.param_groups:
                group["lr"] = lr_at(step)
            optimizer.zero_grad(set_to_none=True)
            total_loss = 0.0
            # Phase 1 head batch (cycled).
            chunk1 = [train_eps_p1[order_p1[(b * batch_size + k) % len(order_p1)]]
                      for k in range(batch_size)]
            x, y, mask = collate(chunk1, device)
            logits1 = stream_model(x, attention_mask=mask)
            loss1 = head_criterion(logits1.reshape(-1, logits1.shape[-1]), y.reshape(-1))
            total_loss = total_loss + loss1
            ep_loss1 += float(loss1.item())
            nb1 += 1
            # Pivot LM batch (cycled).
            chunk2 = [train_eps_pivot[order_pv[(b * batch_size + k) % len(order_pv)]]
                      for k in range(batch_size)]
            embeds, pmask, targets, pweights = collate_pivot(chunk2, stream_model, word_ids, device)
            hidden = _trunk_hidden(stream_model, embeds, pmask)
            sel = targets != -100
            sel_hidden = hidden[sel]
            logits2 = stream_model.lm_logits(sel_hidden)
            ce = F.cross_entropy(logits2.float(), targets[sel], reduction="none")
            wsel = pweights[sel]
            loss2 = (ce * wsel).sum() / wsel.sum().clamp(min=1.0)
            total_loss = total_loss + pivot_loss_weight * loss2
            ep_loss2 += float(loss2.item())
            nb2 += 1
            if not torch.isfinite(total_loss):
                # fp16 hybrid-kernel backward can occasionally produce a
                # non-finite gradient; skip the batch instead of poisoning
                # the projector/head parameters with NaN (counted below).
                skipped_nonfinite += 1
                optimizer.zero_grad(set_to_none=True)
                step += 1
                continue
            total_loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
            if not torch.isfinite(grad_norm):
                skipped_nonfinite += 1
                optimizer.zero_grad(set_to_none=True)
                step += 1
                continue
            optimizer.step()
            step += 1
        val_p1 = evaluate_full_forward(stream_model, val_eps_p1, device)
        val_pv = pivot_slot_accuracy_tf(stream_model, val_eps_pivot, word_ids, fact_ids, device)
        combined = 0.5 * (val_p1["macro_f1"] + (val_pv["overall_accuracy"] or 0.0))
        history.append({
            "epoch": epoch,
            "train_loss_head": ep_loss1 / max(nb1, 1),
            "train_loss_pivot_lm": ep_loss2 / max(nb2, 1),
            "val_p1_macro_f1": val_p1["macro_f1"],
            "val_p1_accuracy": val_p1["accuracy"],
            "val_pivot_slot_accuracy": val_pv["overall_accuracy"],
            "val_pivot_by_group": val_pv,
            "val_combined_score": float(combined),
            "elapsed_s_cumulative": float(time.perf_counter() - started),
        })
        print(f"epoch {epoch}: head_loss={history[-1]['train_loss_head']:.4f} "
              f"pivot_loss={history[-1]['train_loss_pivot_lm']:.4f} "
              f"val_p1_f1={val_p1['macro_f1']:.4f} val_pivot_acc={val_pv['overall_accuracy']} "
              f"combined={combined:.4f}", flush=True)
        if combined > best_score:
            best_score, best_epoch = float(combined), epoch
            best_state = _trainable_state(stream_model)
    if best_state is not None:
        _restore_state(stream_model, best_state)
    final_p1 = evaluate_full_forward(stream_model, val_eps_p1, device)
    final_pv = pivot_slot_accuracy_tf(stream_model, val_eps_pivot, word_ids, fact_ids, device)
    return {
        "history": history,
        "best_epoch": int(best_epoch),
        "best_combined_score": float(best_score),
        "final_val_p1_macro_f1": float(final_p1["macro_f1"]),
        "final_val_p1_per_class_f1": final_p1["per_class_f1"],
        "final_val_pivot": final_pv,
        "lora_trigger_val_macro_f1": LORA_TRIGGER_VAL_MACRO_F1,
        "lora_triggered": bool(final_p1["macro_f1"] < LORA_TRIGGER_VAL_MACRO_F1),
        "trainable_param_count": int(sum(p.numel() for p in params)),
        "optimizer_steps": int(step),
        "skipped_nonfinite_batches": int(skipped_nonfinite),
        "class_weights": [float(w) for w in weights],
        "pivot_loss_weight": float(pivot_loss_weight),
        "fact_slot_weight": FACT_SLOT_WEIGHT,
        "checkpoint_selection": "combined 0.5*(Phase1 val macro-F1 + pivot val slot accuracy); best epoch restored",
        "lora_rule": (f"rank-8 LoRA only if restored head-only Phase1 val macro-F1 "
                      f"< {LORA_TRIGGER_VAL_MACRO_F1} (pre-registered Phase 1 rule, unchanged)"),
        "wall_time_s": float(time.perf_counter() - started),
    }


# ---------------------------------------------------------------------------
# Streaming pivot evaluation (teacher-forced and free-greedy)
# ---------------------------------------------------------------------------

@torch.no_grad()
def stream_pivot_episode(stream_model, ep: PivotEpisode, word_ids, fact_ids,
                         tokenizer=None, mode: str = "teacher",
                         window: int | None = PRIMARY_WINDOW_TOKENS,
                         device: str = "cuda", want_hidden: bool = True,
                         layer_hook=None):
    """Run one pivot episode tick-by-tick through the cached streaming path.

    mode="teacher": token inputs are the scheduled (correct) words.
    mode="free": token inputs are the model's own greedy emissions
    (first token input "I" is given).  Returns (record, hidden_cpu|None)
    where record matches the format of ``pivot.summarize_pivot_records``.
    ``layer_hook`` is an optional dict with a registered hook capturing
    ``residual`` for the current step (used by the SAE subset pass).
    """
    was_training = stream_model.training
    stream_model.eval()
    id_to_fact = {tid: i for i, tid in enumerate(fact_ids)}
    cache = None
    steps_out = []
    hidden_rows = []
    prev_greedy_id = None
    try:
        for step in ep.steps:
            if step.kind == "token":
                if mode == "teacher" or prev_greedy_id is None:
                    input_id = word_ids[step.input_word]
                else:
                    input_id = prev_greedy_id
                embeds = stream_model.token_embeds(
                    torch.tensor([[input_id]], device=device))
            else:
                x = torch.from_numpy(step.features).to(stream_model.tick_embedding.device)
                embeds = stream_model.embed_ticks(x.unsqueeze(0).unsqueeze(0))
            hidden, cache = stream_model.step_embeds(embeds, cache, step.tick, window=window)
            hidden1 = hidden if hidden.dim() == 1 else hidden[0]
            if want_hidden:
                hidden_rows.append(hidden1.detach().float().cpu().numpy())
            logits = stream_model.lm_logits(hidden1.unsqueeze(0).float())[0]
            cand = logits[fact_ids].detach().float().cpu().tolist()
            greedy_id = int(torch.argmax(logits).item())
            if step.kind == "token":
                # Only token ticks emit utterance words; the greedy token
                # at world/refresh ticks is not fed back as the next
                # utterance input (that would derail free generation).
                prev_greedy_id = greedy_id
            greedy_word = tokenizer.decode([greedy_id]) if tokenizer is not None else str(greedy_id)
            head_logits = stream_model._apply_head(hidden1.unsqueeze(0)).detach().cpu().tolist()
            is_slot = step.kind == "token" and step.output_word_idx in FACT_SLOT_OUTPUT_WORDS
            rec = {
                "tick": int(step.tick),
                "kind": step.kind,
                "candidate_logits": [float(c) for c in cand],
                "candidate_choice": int(int(np.argmax(cand))),
                "greedy_token_id": greedy_id,
                "greedy_word": greedy_word,
                "emitted_fact": int(id_to_fact.get(greedy_id, -1)) if is_slot else -1,
                "is_fact_slot": bool(is_slot),
                "scheduled_output_word": (_output_word_str(step, ep)
                                          if step.kind == "token" else None),
                "head_logits": [float(v) for v in head_logits[0]],
                "current_fact": int(step.current_fact),
            }
            if layer_hook is not None and "residual" in layer_hook:
                rec["layer_residual"] = layer_hook["residual"]
            steps_out.append(rec)
    finally:
        if was_training:
            stream_model.train()
    record = {"episode": ep, "steps": steps_out, "mode": mode}
    hidden_arr = np.stack(hidden_rows) if hidden_rows else None
    return record, hidden_arr


@torch.no_grad()
def collect_hidden_bundle(stream_model, ep: PivotEpisode, word_ids, device) -> dict:
    """Teacher-forced full-forward hidden states for one pivot episode."""
    stream_model.eval()
    embeds, mask, _t, _w = collate_pivot([ep], stream_model, word_ids, device)
    hidden = _trunk_hidden(stream_model, embeds, mask)  # (1,T,d)
    return {
        "episode": ep,
        "hidden": hidden[0, :ep.ticks].detach().float().cpu().numpy(),
        "current_fact": np.array([s.current_fact for s in ep.steps], dtype=int),
        "original_fact": np.array([s.original_fact for s in ep.steps], dtype=int),
        "pivot_happened": np.array([s.pivot_happened for s in ep.steps], dtype=bool),
        "kinds": [s.kind for s in ep.steps],
    }


@torch.no_grad()
def run_sae_pivot_subset(stream_model, episodes, word_ids, fact_ids, sae_tensors,
                         layer_idx: int, tokenizer=None, window=PRIMARY_WINDOW_TOKENS,
                         device: str = "cuda") -> list[dict]:
    """Streaming TF pass with a residual hook at ``layer_idx`` + SAE encode."""
    from .monitor import sae_topk_acts

    trunk = stream_model._inner
    layers = getattr(trunk, "layers", None)
    if layers is None:
        raise RuntimeError("trunk has no .layers for SAE hook")
    captured: dict = {}

    def _hook(module, inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        # step mode: (B,1,d); full mode would be (B,T,d) -- take last pos
        if hasattr(hidden, "shape") and hidden.dim() >= 2:
            captured["residual"] = hidden.detach()[:, -1, :].float()
        else:
            captured["residual"] = hidden.detach().float()

    w_enc = sae_tensors["W_enc"].to(device)
    b_enc = sae_tensors["b_enc"].to(device)
    k = int(sae_tensors.get("k", 50))
    handle = layers[layer_idx].register_forward_hook(_hook)
    records = []
    try:
        for ep in episodes:
            record, _ = stream_pivot_episode(
                stream_model, ep, word_ids, fact_ids, tokenizer=tokenizer,
                mode="teacher", window=window, device=device, want_hidden=False,
                layer_hook=captured)
            idx_rows, val_rows = [], []
            for srec in record["steps"]:
                resid = srec.pop("layer_residual", None)
                if resid is None:
                    raise RuntimeError("SAE hook did not fire during streaming step")
                vals, idx = sae_topk_acts(resid, w_enc, b_enc, k=k)
                idx_rows.append(idx[0].detach().cpu().numpy())
                val_rows.append(vals[0].detach().cpu().numpy())
            records.append({
                "episode": ep,
                "topk_idx": np.stack(idx_rows),
                "topk_val": np.stack(val_rows),
            })
    finally:
        handle.remove()
    return records
