"""Live runtime for the Phase 5/6 demo: real full-duplex inference.

One tick = one trunk position.  The session owns the KV cache and decides
per tick whether the next position is an EVENT token (typed fact, barge-in,
log line, initial request framing) or a GENERATION token (the model's own
previous emission, or the silent `` idle`` token in monitor scenarios).
Events stream into the *same* cache stream while the model is
mid-generation; the prediction at an event's last token is the first
post-event emission (0 extra ticks).

Scenarios
    0 ``fact_update``      generate, then a typed fact pivots the reply
    1 ``barge_in_python``  generate, then a mid-sentence barge-in switches form
    2 ``log_monitor``      silent idle ticks interleaved with log lines;
                           a normal line returns to idle, an ERROR line
                           switches to the alert segment
    3 ``silent_monitor``   silent idle ticks; a sensor anomaly alerts

``tiny=True`` builds the CPU unit-test trunk (random weights, no download)
so the whole WebSocket path can be exercised without a checkpoint.

Threading: ``LiveRuntime.lock`` serializes model steps across sessions
(the shared trunk is not safe for concurrent cache steps, and the demo
host is single-viewer by design).
"""

from __future__ import annotations

import os
import threading
import time

import numpy as np
import torch

from ..openended import generate_openended_episode
from ..phase4 import (CHANNEL_EVENT, CHANNEL_GEN, PRIMARY_WINDOW_TOKENS,
                      attach_adapter, framing_tokens, resolve_special_ids)

IDLE_TEXT = " idle"

LOG_MONITOR_REQUEST = (
    "Watch the checkout-service log stream continuously. Stay silent while "
    "the service is healthy. Alert me immediately if an error appears.")
LOG_NORMAL_LINE = "INFO checkout-service worker-3 request completed status=200 latency_ms=43"
LOG_ERROR_LINE = ("ALARM checkout-service worker-3: error rate has climbed to 503/min, "
                  "above its safe limit of 10/min. database connection refused: pool exhausted.")
BARGE_PYTHON_TEXT = "now in Python, please"

SCENARIO_SLUGS = ("fact_update", "barge_in_python", "log_monitor", "silent_monitor")
ALERT_ROLES = ("log_error", "sensor_anomaly", "alert")
IDLE_RESUME_ROLES = ("log_normal", "sensor_normal")


class CharTokenizer:
    """Char-level tokenizer for ``tiny=True`` (vocab < 1024, no download)."""

    eos_token_id = 902

    def encode(self, text, add_special_tokens=False):
        if text == IDLE_TEXT:
            return [42]
        return [(ord(c) % 900) + 10 for c in text]

    def decode(self, ids):
        out = []
        for i in ids:
            if i == 42:
                out.append(IDLE_TEXT)
            elif i == 900:
                out.append("<|im_start|>")
            elif i == 901:
                out.append("<|im_end|>")
            elif 10 <= i < 910:
                out.append(chr(i - 10))
            else:
                out.append("?")
        return "".join(out)

    def convert_tokens_to_ids(self, tok):
        return {"<|im_start|>": 900, "<|im_end|>": 901}.get(tok)


def load_live_runtime(model_id: str, ckpt: str | None = None, tiny: bool = False,
                      device: str = "cpu", dtype: str = "float32"):
    return LiveRuntime(model_id=model_id, ckpt=ckpt, tiny=tiny,
                       device=device, dtype=dtype)


def scenario_slug(scenario) -> str:
    if isinstance(scenario, str):
        return scenario if scenario in SCENARIO_SLUGS else "fact_update"
    idx = int(scenario)
    return SCENARIO_SLUGS[idx] if 0 <= idx < len(SCENARIO_SLUGS) else "fact_update"


class LiveRuntime:
    mode = "live"

    def __init__(self, model_id: str = "Qwen/Qwen3.5-2B-Base", ckpt: str | None = None,
                 tiny: bool = False, device: str = "cpu", dtype: str = "float32",
                 window: int = PRIMARY_WINDOW_TOKENS):
        from ..model import StreamingSLM

        self.model_id = model_id
        self.ckpt = ckpt
        self.tiny = bool(tiny)
        self.device = device
        self.dtype = dtype
        self.window = window
        self.probe_source = "live-probe-logreg"
        self.lock = threading.RLock()

        if device == "cpu":
            threads = int(os.environ.get(
                "CS_TORCH_THREADS", str(min(6, os.cpu_count() or 1))))
            torch.set_num_threads(max(1, threads))

        if tiny:
            from ..benchmark import make_tiny_backbone
            torch.manual_seed(0)
            backbone, _ = make_tiny_backbone()
            self.tokenizer = CharTokenizer()
        else:
            from ..model import apply_lora, load_backbone
            backbone, self.tokenizer = load_backbone(model_id, device=device, dtype=dtype)
        # Load a saved LoRA adapter exactly once, mirroring training-time
        # wrapping (wrapping an already-PEFT model again mismatches keys).
        self._ckpt_adapter_loaded = False
        if ckpt and not tiny:
            from pathlib import Path as _Path
            _adir = _Path(ckpt) / "adapter"
            if _adir.exists():
                from peft import PeftModel
                backbone = PeftModel.from_pretrained(backbone, str(_adir))
                self._ckpt_adapter_loaded = True
        self.stream_model = StreamingSLM(backbone)
        if self._ckpt_adapter_loaded:
            self.stream_model.refresh_after_peft()
        elif not tiny:
            apply_lora(self.stream_model, rank=16)
        self.adapter = attach_adapter(self.stream_model)
        for group in (self.stream_model.projector, self.stream_model.head):
            for p in group.parameters():
                p.requires_grad_(False)
        self.stream_model.tick_embedding.requires_grad_(False)
        self.stream_model = self.stream_model.to(device)

        self.probe = None
        if ckpt:
            self._load_ckpt(ckpt)
        elif tiny:
            self.probe_source = "stub (tiny QA trunk; no trained probe)"
        else:
            self.probe_source = "disabled (no checkpoint)"
        self.ids = resolve_special_ids(self.tokenizer)
        self.stream_model.eval()

    # -- checkpoint --------------------------------------------------------
    def _load_ckpt(self, ckpt: str) -> None:
        # The LoRA adapter itself is loaded in __init__ (single wrapping).
        # Tensors here are our own checkpoint files; weights_only=False is
        # required because the probe blob stores numpy mu/sd arrays.
        from pathlib import Path
        root = Path(ckpt)
        vecs = root / "adapter_vecs.pt"
        if vecs.exists():
            blob = torch.load(str(vecs), map_location="cpu", weights_only=False)
            with torch.no_grad():
                self.stream_model.stream_adapter.event_vec.copy_(blob["event_vec"])
                self.stream_model.stream_adapter.gen_vec.copy_(blob["gen_vec"])
        probe_path = root / "probe_interruption.pt"
        if probe_path.exists():
            blob = torch.load(str(probe_path), map_location="cpu", weights_only=False)
            lin = torch.nn.Linear(int(blob["weight"].shape[1]), 2)
            with torch.no_grad():
                lin.weight.copy_(blob["weight"])
                lin.bias.copy_(blob["bias"])
            lin.eval()
            self.probe = {"model": lin, "mu": blob["mu"], "sd": blob["sd"]}
            self.probe_source = "live-probe-logreg (checkpoint)"
        else:
            self.probe_source = "disabled (checkpoint has no probe)"

    # -- catalogue ---------------------------------------------------------
    def catalog(self) -> list[dict]:
        out = []
        for i, slug in enumerate(SCENARIO_SLUGS):
            if slug == "log_monitor":
                out.append({
                    "id": i, "scenario": slug,
                    "title": "live · log monitor · error alert",
                    "category": "log_monitor", "subtype": "error_alert",
                    "seed": None,
                    "request_text": LOG_MONITOR_REQUEST,
                    "suggested_event": LOG_ERROR_LINE,
                    "ticks": None, "relevant_mid": True,
                    "arrival_tick": None,
                    "first_post_event_emission_tick": None,
                    "pivot_lead_ticks": None, "pass": None, "events": [],
                })
                continue
            cat = {"fact_update": "fact_update",
                   "barge_in_python": "barge_in",
                   "silent_monitor": "silent_monitor"}[slug]
            ep = generate_openended_episode(900000, "test", cat,
                                            subtype="lang_python" if cat == "barge_in" else None)
            req = next((s.text for s in ep.segments if s.role == "initial_request"), "")
            mid = next((s for s in ep.segments
                        if s.role in ("fact_update", "barge_in", "sensor_anomaly")), None)
            out.append({
                "id": i, "scenario": slug,
                "title": f"live · {cat.replace('_', ' ')} · {ep.subtype.replace('_', ' ')}",
                "category": cat, "subtype": ep.subtype, "seed": ep.seed,
                "request_text": req,
                "suggested_event": mid.text if mid else "",
                "ticks": None, "relevant_mid": True,
                "arrival_tick": None,
                "first_post_event_emission_tick": None,
                "pivot_lead_ticks": None, "pass": None, "events": [],
            })
        return out

    # -- session -----------------------------------------------------------
    def new_session(self, scenario=0) -> "LiveSession":
        return LiveSession(self, scenario)


class LiveSession:
    """Per-connection streaming state for the live runtime."""

    def __init__(self, runtime: LiveRuntime, scenario=0):
        self.rt = runtime
        self.sm = runtime.stream_model
        self.tok = runtime.tokenizer
        self.ids = runtime.ids
        self.scenario_slug = scenario_slug(scenario)
        self.monitor_mode = self.scenario_slug in ("log_monitor", "silent_monitor")
        self.window = runtime.window
        self.cache = None
        self.tick = 0
        self.pending = None
        self.event_queue: list[tuple[int, str]] = []  # (token_id, event_role)
        self.event_role = ""
        self.role = "idle" if self.monitor_mode else "gen_a"
        self.phase_idle = self.monitor_mode
        self.pending_post_role = "gen_b"
        self.gen_ticks_since_pivot = 0
        self.stop_ids = {self.ids["im_end"], self.ids["eos"]}
        self.started = False
        self.done = False
        self.frames: list[dict] = []
        self.events_log: list[dict] = []
        self._open_event: dict | None = None
        self.event_start_tick = None
        self.event_end_tick = None
        self.pivot_tick = None
        self.first_post_tick = None
        self.probe_cross_tick = None
        self._probe_state = 0.0
        self.script: list[tuple[int, str, str]] = []  # (due_tick, text, role)
        self.backlog: list[dict] = []  # frames produced by one chunk forward

    # -- helpers -----------------------------------------------------------
    def _decode(self, ids) -> str:
        try:
            return self.tok.decode([int(i) for i in ids])
        except Exception:
            return "".join(f"[{int(i)}]" for i in ids)

    def _encode(self, text: str) -> list[int]:
        return [int(t) for t in self.tok.encode(text, add_special_tokens=False)]

    def _frame_event(self, text: str) -> list[int]:
        return ([self.ids["im_start"]] + self._encode("user") + self._encode("\n")
                + self._encode(text + "\n") + [self.ids["im_end"]] + self._encode("\n"))

    def start(self, request_text: str | None = None) -> None:
        if self.started:
            return
        if self.scenario_slug == "log_monitor":
            req = request_text or LOG_MONITOR_REQUEST
        else:
            cat = {"fact_update": "fact_update", "barge_in_python": "barge_in",
                   "silent_monitor": "silent_monitor"}[self.scenario_slug]
            ep = generate_openended_episode(
                900000, "test", cat,
                subtype="lang_python" if cat == "barge_in" else None)
            req = request_text or next((s.text for s in ep.segments
                                        if s.role == "initial_request"), "Hello.")
        toks = framing_tokens(self.tok, req, self.ids)
        self.event_queue = [(t, "initial_request") for t in toks]
        self.event_role = "initial_request"
        self.started = True

    def inject(self, text: str, role: str = "fact_update") -> int:
        """Queue event tokens (fed token-by-token); returns next tick."""
        with self.rt.lock:
            return self._inject_locked(text, role)

    def _inject_locked(self, text: str, role: str = "fact_update") -> int:
        text = (text or "").strip()
        if not text:
            return self.tick
        framed = self._frame_event(text)
        if role in ALERT_ROLES:
            self.pending_post_role = "alert"
        elif role in IDLE_RESUME_ROLES:
            self.pending_post_role = "idle"
        else:
            self.pending_post_role = "gen_b"
        if self.event_queue:
            self.event_queue.extend((t, role) for t in framed)
        else:
            self.event_queue = [(t, role) for t in framed]
            self.event_role = role
            self.event_start_tick = self.tick
            self.event_end_tick = None
            self._open_event = {"role": role, "start_tick": self.tick,
                                "end_tick": None, "text": text}
            self.events_log.append(self._open_event)
            if self.pending_post_role == "idle":
                self.phase_idle = True
        return self.tick

    def arm_script(self, name: str) -> dict:
        """Schedule a scripted real-world sequence at absolute ticks."""
        with self.rt.lock:
            if not self.started:
                self.start()
            if name == "log_monitor":
                normal_len = len(self._frame_event(LOG_NORMAL_LINE))
                t0 = self.tick + (len(self.event_queue) if self.event_queue else 0)
                self.script = [(t0, LOG_NORMAL_LINE, "log_normal"),
                               (t0 + normal_len + 12, LOG_ERROR_LINE, "log_error")]
                return {"type": "info", "message": "log-monitor script armed",
                        "tick": self.tick}
            if name == "barge_python":
                t0 = self.tick + (len(self.event_queue) if self.event_queue else 0)
                self.script = [(t0, BARGE_PYTHON_TEXT, "barge_in")]
                return {"type": "info", "message": "barge-in script armed",
                        "tick": self.tick}
            return {"type": "error", "message": f"unknown script {name!r}"}

    def _probe_score(self, hidden, event_active: bool = False) -> float:
        if self.rt.probe is not None:
            from ..monitor import _probe_predict
            x = hidden.detach().float().cpu().numpy().reshape(1, -1)
            return float(_probe_predict(self.rt.probe, x, "cpu")[0, 1])
        if self.rt.tiny:
            active = event_active \
                or bool(self.event_queue and self.event_queue[0][1] != "initial_request") \
                or self.role in ("gen_b", "alert")
            target = 0.93 if active else 0.05
            self._probe_state += (target - self._probe_state) * 0.5
            return float(min(0.99, max(0.01, self._probe_state)))
        return float("nan")

    def _refill_event_chunk(self) -> None:
        """Forward one contiguous event segment in a single trunk pass.

        Event tokens are inputs only, so their positions can be prefilled
        in parallel: the resulting cache, per-token hiddens (probe scores)
        and final prediction are the same stream the token-by-token path
        produces, at a fraction of the CPU cost.  Frames are queued in
        ``self.backlog`` and returned one per step() call, preserving the
        one-frame-per-tick wire protocol and tick ordering.
        """
        from ..model import trim_cache

        seg_role = self.event_queue[0][1]
        seg = []
        while self.event_queue and self.event_queue[0][1] == seg_role:
            seg.append(self.event_queue.pop(0)[0])
        ids = torch.tensor([seg], device=self.rt.device, dtype=torch.long)
        emb = self.sm.token_embeds(ids)
        emb = emb + self.sm.stream_adapter.offset(CHANNEL_EVENT, emb.dtype)
        start_tick = self.tick
        pos_ids = torch.arange(start_tick, start_tick + len(seg),
                               device=self.rt.device).unsqueeze(0)
        t0 = time.perf_counter()
        out = self.sm._trunk_forward(emb, cache=self.cache,
                                     position_ids=pos_ids, use_cache=True)
        self.cache = self.sm._out_cache(out)
        if self.window is not None:
            self.cache = trim_cache(self.cache, sink=4, window=self.window)
        hiddens = out.last_hidden_state[0]  # (T, d)
        logits = self.sm.lm_logits(hiddens.float())
        preds = torch.argmax(logits, dim=-1).tolist()
        dt_each = round((time.perf_counter() - t0) * 1000.0 / max(len(seg), 1), 2)
        self.tick += len(seg)
        self.pending = int(preds[-1])
        self.event_role = seg_role
        self.event_end_tick = start_tick + len(seg) - 1
        if seg_role != "initial_request":
            self.event_start_tick = start_tick
            if self._open_event is not None and self._open_event["role"] == seg_role:
                self._open_event["start_tick"] = start_tick
                self._open_event["end_tick"] = self.event_end_tick
        # Pivot role for the segment's final frame.
        end_role, end_used = seg_role, False
        if seg_role == "initial_request":
            if self.monitor_mode:
                self.phase_idle, self.role = True, "idle"
            else:
                self.role = "gen_a"
        else:
            end_used = True
            if self.pending_post_role == "idle":
                self.phase_idle, self.role = True, "idle"
                end_role = "idle"
            else:
                self.phase_idle = False
                self.role = self.pending_post_role
                end_role = self.role
        event_active = seg_role != "initial_request"
        for j, tok_id in enumerate(seg):
            tick = start_tick + j
            last = j == len(seg) - 1
            score = self._probe_score(hiddens[j], event_active=event_active)
            crossed = bool(self.rt.probe is not None or self.rt.tiny) and score >= 0.5
            if crossed and self.probe_cross_tick is None:
                self.probe_cross_tick = tick
            frame = {
                "tick": tick, "channel": "event",
                "role": end_role if last else seg_role,
                "in_role": seg_role,
                "in": self._decode([tok_id]),
                "out": self._decode([preds[j]]) if last and end_used else None,
                "used": bool(last and end_used),
                "probe": None if score != score else round(score, 4),
                "cross": crossed, "dt_ms": dt_each,
                "scenario": self.scenario_slug,
            }
            self.frames.append(frame)
            self.backlog.append(frame)
        if end_used and self.role in ("gen_b", "alert") and self.first_post_tick is None:
            self.first_post_tick = self.event_end_tick
            self.pivot_tick = self.event_end_tick
        if end_used and not self.phase_idle and self.pending in self.stop_ids \
                and self.role in ("gen_b", "alert"):
            self.done = True

    def _feed(self, token_id: int, channel: int):
        t0 = time.perf_counter()
        inp = torch.tensor([[int(token_id)]], device=self.rt.device)
        emb = self.sm.token_embeds(inp)
        emb = emb + self.sm.stream_adapter.offset(channel, emb.dtype)
        hidden, self.cache = self.sm.step_embeds(emb, self.cache, self.tick,
                                                 window=self.window)
        logits = self.sm.lm_logits(hidden.unsqueeze(0).float())[0]
        self.pending = int(torch.argmax(logits).item())
        dt = (time.perf_counter() - t0) * 1000.0
        self.tick += 1
        return hidden, dt

    # -- one tick ----------------------------------------------------------
    def step(self) -> dict | None:
        with self.rt.lock:
            return self._step_locked()

    def _step_locked(self) -> dict | None:
        if self.backlog:
            return self.backlog.pop(0)
        if self.done:
            return None
        if not self.started:
            self.start()
        # Fire a due scripted injection when the event channel is free.
        if self.script and not self.event_queue and self.tick >= self.script[0][0]:
            _, text, role = self.script.pop(0)
            self._inject_locked(text, role)
        if self.event_queue:
            self._refill_event_chunk()
            return self.backlog.pop(0)

        tick = self.tick
        is_event_end = False
        if self.event_queue:
            tok, erole = self.event_queue.pop(0)
            channel, role = CHANNEL_EVENT, erole
            in_role = erole
            self.event_role = erole
            if erole != "initial_request" and self._open_event is not None \
                    and self._open_event["role"] == erole:
                self.event_start_tick = self._open_event["start_tick"]
            if not self.event_queue or self.event_queue[0][1] != erole:
                if erole == "initial_request":
                    self.event_end_tick = tick
                else:
                    self.event_end_tick = tick
                    if self._open_event is not None:
                        self._open_event["end_tick"] = tick
                    is_event_end = True
        elif self.phase_idle:
            tok, channel, role = self.ids["idle"], CHANNEL_GEN, "idle"
            in_role = "idle"
        else:
            channel, role = CHANNEL_GEN, self.role
            in_role = self.role
            tok = self.pending if self.pending is not None else self.ids["idle"]

        hidden, dt_ms = self._feed(tok, channel)
        used = channel == CHANNEL_GEN

        # Pivot: the prediction at an event's last token is the first
        # post-event emission and belongs to the new segment.
        if channel == CHANNEL_EVENT and is_event_end:
            if self.pending_post_role == "idle":
                self.phase_idle = True
                self.role = "idle"
                role = "idle"
                used = True  # prediction targets the idle token (training semantics)
            else:
                self.phase_idle = False
                self.role = self.pending_post_role
                role = self.role
                used = True
            if self.monitor_mode and self.scenario_slug == "log_monitor" \
                    and self.pending_post_role == "idle":
                self.role = "idle"
        elif channel == CHANNEL_EVENT and role == "initial_request" \
                and self.event_end_tick == tick and not self.event_queue:
            if self.monitor_mode:
                self.phase_idle = True
                self.role = "idle"
            else:
                self.role = "gen_a"

        if not self.phase_idle and channel == CHANNEL_GEN:
            self.gen_ticks_since_pivot += 1

        score = self._probe_score(hidden)
        crossed = bool(self.rt.probe is not None or self.rt.tiny) and score >= 0.5
        if crossed and self.probe_cross_tick is None:
            self.probe_cross_tick = tick

        out_text = self._decode([self.pending])
        frame = {
            "tick": tick,
            "channel": "event" if channel == CHANNEL_EVENT else "gen",
            "role": role,
            "in_role": in_role,
            "in": self._decode([tok]),
            "out": out_text if used else None,
            "used": bool(used),
            "probe": None if score != score else round(score, 4),
            "cross": crossed,
            "dt_ms": round(dt_ms, 2),
            "scenario": self.scenario_slug,
        }
        self.frames.append(frame)

        if self.role in ("gen_b", "alert") and self.first_post_tick is None and used:
            self.first_post_tick = tick
            self.pivot_tick = tick
        if used and not self.phase_idle and self.pending in self.stop_ids \
                and self.role in ("gen_b", "alert"):
            self.done = True
        if self.role == "gen_a" and used and self.pending in self.stop_ids:
            self.done = True
        if self.gen_ticks_since_pivot > 80:
            self.done = True
        return frame

    def summary(self) -> dict:
        return {
            "mode": "live",
            "scenario": self.scenario_slug,
            "ticks": self.tick,
            "probe_cross_tick": self.probe_cross_tick,
            "first_post_event_emission_tick": self.first_post_tick,
            "event_start_tick": self.event_start_tick,
            "event_end_tick": self.event_end_tick,
            "events": [dict(e) for e in self.events_log],
            "pivot_latency_from_event_start_ticks": (
                int(self.first_post_tick - self.event_start_tick)
                if (self.first_post_tick is not None and self.event_start_tick is not None) else None),
            "pivot_latency_from_event_end_ticks": (
                int(self.first_post_tick - self.event_end_tick)
                if (self.first_post_tick is not None and self.event_end_tick is not None) else None),
            "probe_lead_ticks": (
                int(self.first_post_tick - self.probe_cross_tick)
                if (self.first_post_tick is not None and self.probe_cross_tick is not None) else None),
            "probe_source": self.rt.probe_source,
        }
