"""Live runtime for the Phase 5 demo: real full-duplex inference.

One tick = one trunk position.  The session owns the KV cache and decides
per tick whether the next position is an EVENT token (typed fact, barge-in,
initial request framing) or a GENERATION token (the model's own previous
emission, or the silent `` idle`` token).  Typing into the demo therefore
streams new tokens into the *same* cache stream while the model is
mid-sentence; the first generation position after the event's last token is
the pivot, and it lands on the event's final tick (0 extra ticks).

Requires torch.  ``tiny=True`` builds the CPU unit-test trunk (random
weights, no download) so the whole WebSocket path can be exercised without a
checkpoint or a GPU; that mode is for QA of the plumbing, not a language
demo.
"""

from __future__ import annotations

import time

import numpy as np
import torch

from ..openended import generate_openended_episode
from ..phase4 import (CHANNEL_EVENT, CHANNEL_GEN, PRIMARY_WINDOW_TOKENS,
                      attach_adapter, framing_tokens, resolve_special_ids)

IDLE_TEXT = " idle"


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


class LiveRuntime:
    mode = "live"

    def __init__(self, model_id: str = "Qwen/Qwen3.5-2B", ckpt: str | None = None,
                 tiny: bool = False, device: str = "cpu", dtype: str = "float32",
                 window: int = PRIMARY_WINDOW_TOKENS):
        from ..model import StreamingSLM

        self.model_id = model_id
        self.ckpt = ckpt
        self.tiny = bool(tiny)
        self.device = device
        self.window = window
        self.probe_source = "live-probe-logreg"

        if tiny:
            from ..benchmark import make_tiny_backbone
            torch.manual_seed(0)
            backbone, _ = make_tiny_backbone()
            self.tokenizer = CharTokenizer()
        else:
            from ..model import apply_lora, load_backbone
            backbone, self.tokenizer = load_backbone(model_id, device=device, dtype=dtype)
        self.stream_model = StreamingSLM(backbone)
        if not tiny:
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
        from pathlib import Path
        root = Path(ckpt)
        adapter_dir = root / "adapter"
        if adapter_dir.exists():
            from peft import PeftModel
            self.stream_model.backbone_outer = PeftModel.from_pretrained(
                self.stream_model.backbone_outer, str(adapter_dir))
            self.stream_model.refresh_after_peft()
        vecs = root / "adapter_vecs.pt"
        if vecs.exists():
            blob = torch.load(str(vecs), map_location="cpu")
            with torch.no_grad():
                self.stream_model.stream_adapter.event_vec.copy_(blob["event_vec"])
                self.stream_model.stream_adapter.gen_vec.copy_(blob["gen_vec"])
        probe_path = root / "probe_interruption.pt"
        if probe_path.exists():
            blob = torch.load(str(probe_path), map_location="cpu")
            from ..monitor import _train_logreg  # noqa: F401  (import check only)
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
        cats = [("fact_update", 0), ("barge_in", 0), ("barge_in", 1),
                ("silent_monitor", 0)]
        out = []
        for i, (cat, off) in enumerate(cats):
            ep = generate_openended_episode(900000 + off, "test", cat)
            req = next((s.text for s in ep.segments if s.role == "initial_request"), "")
            mid = next((s for s in ep.segments
                        if s.role in ("fact_update", "barge_in", "sensor_anomaly")), None)
            out.append({
                "id": i,
                "title": f"live · {cat.replace('_', ' ')} · {ep.subtype.replace('_', ' ')}",
                "category": cat,
                "subtype": ep.subtype,
                "seed": ep.seed,
                "request_text": req,
                "suggested_event": mid.text if mid else "",
                "ticks": None,
                "relevant_mid": True,
                "arrival_tick": None,
                "first_post_event_emission_tick": None,
                "pivot_lead_ticks": None,
                "pass": None,
                "events": [],
            })
        return out

    # -- session -----------------------------------------------------------
    def new_session(self, scenario: int = 0) -> "LiveSession":
        return LiveSession(self, scenario)


class LiveSession:
    """Per-connection streaming state for the live runtime."""

    def __init__(self, runtime: LiveRuntime, scenario: int = 0):
        self.rt = runtime
        self.sm = runtime.stream_model
        self.tok = runtime.tokenizer
        self.ids = runtime.ids
        self.scenario = int(scenario)
        self.window = runtime.window
        self.cache = None
        self.tick = 0
        self.pending = None
        self.event_queue: list[int] = []
        self.event_role = ""
        self.role = "gen_a"
        self.gen_budget = 48
        self.stop_ids = {self.ids["im_end"], self.ids["eos"]}
        self.started = False
        self.done = False
        self.frames: list[dict] = []
        self.event_start_tick = None
        self.event_end_tick = None
        self.pivot_tick = None
        self.first_post_tick = None
        self.probe_cross_tick = None
        self._probe_state = 0.0

    # -- helpers -----------------------------------------------------------
    def _decode(self, ids) -> str:
        try:
            return self.tok.decode([int(i) for i in ids])
        except Exception:
            return "".join(f"[{int(i)}]" for i in ids)

    def _encode(self, text: str) -> list[int]:
        return [int(t) for t in self.tok.encode(text, add_special_tokens=False)]

    def start(self, request_text: str | None = None) -> None:
        if self.started:
            return
        ep = generate_openended_episode(
            900000 + (0 if self.scenario in (0, 2) else 1), "test",
            ("fact_update", "barge_in", "barge_in", "silent_monitor")[self.scenario])
        req = request_text or next((s.text for s in ep.segments
                                    if s.role == "initial_request"), "Hello.")
        self.event_queue = framing_tokens(self.tok, req, self.ids)
        self.event_role = "initial_request"
        self.started = True

    def inject(self, text: str, role: str = "fact_update") -> int:
        """Queue a typed event; returns the tick it will start at."""
        text = (text or "").strip()
        if not text:
            return self.tick
        framed = ([self.ids["im_start"]] + self._encode("user") + self._encode("\n")
                  + self._encode(text + "\n") + [self.ids["im_end"]] + self._encode("\n"))
        if self.event_queue:
            self.event_queue.extend(framed)
        else:
            self.event_queue = framed
            self.event_role = role
            self.event_start_tick = self.tick
            self.event_end_tick = None
        return self.tick

    def _probe_score(self, hidden) -> float:
        if self.rt.probe is not None:
            from ..monitor import _probe_predict
            x = hidden.detach().float().cpu().numpy().reshape(1, -1)
            return float(_probe_predict(self.rt.probe, x, "cpu")[0, 1])
        if self.rt.tiny:
            # QA stub: stands in for the trained probe so the pipe's ordering
            # can be exercised without weights.  Rises only for a real
            # (non-framing) event, not for the initial request.
            active = ((self.event_queue and self.event_role != "initial_request")
                      or self.role == "gen_b")
            target = 0.93 if active else 0.05
            self._probe_state += (target - self._probe_state) * 0.5
            return float(min(0.99, max(0.01, self._probe_state)))
        return float("nan")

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
        if self.done:
            return None
        if not self.started:
            self.start()
        tick = self.tick
        in_role = self.role
        if self.event_queue:
            tok = self.event_queue.pop(0)
            channel, role = CHANNEL_EVENT, self.event_role
            in_role = self.event_role
            if not self.event_queue:
                self.event_end_tick = tick
        else:
            if self.event_start_tick is not None and self.role == "gen_a":
                self.role = "gen_b"
            channel, role = CHANNEL_GEN, self.role
            tok = self.pending if self.pending is not None else self.ids["idle"]
            if self.pending is None:
                tok = self.ids["idle"]

        hidden, dt_ms = self._feed(tok, channel)
        # The prediction at the event's last token IS the pivot emission; it
        # belongs to the post-event generation segment, so switch the role on
        # this very tick (sub-tick pivot: 0 extra ticks after the event ends).
        if (channel == CHANNEL_EVENT and tick == self.event_end_tick
                and self.event_role != "initial_request"):
            self.role = "gen_b"
            role = self.role  # the pivot emission belongs to the new segment
        used = channel == CHANNEL_GEN or tick == self.event_end_tick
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
        }
        self.frames.append(frame)

        if used and self.pending in self.stop_ids:
            self.done = True
        if self.role == "gen_b" and self.first_post_tick is None:
            self.first_post_tick = tick
        self.gen_budget -= 1
        if self.gen_budget < -400:
            self.done = True
        return frame

    def summary(self) -> dict:
        return {
            "ticks": self.tick,
            "probe_cross_tick": self.probe_cross_tick,
            "first_post_event_emission_tick": self.first_post_tick,
            "event_start_tick": self.event_start_tick,
            "event_end_tick": self.event_end_tick,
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
