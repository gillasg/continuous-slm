"""Phase 5 live demo: WebSocket full-duplex stream with a live probe meter.

Two runtimes share one frame protocol:

* ``timeline`` — replays the recorded Phase-4 per-tick stream (real emitted
  tokens, real event spans, real probe crossing ticks). Pure stdlib/JSON, no
  torch; this is the default and what the QA harness drives.
* ``live`` — runs the Phase-4 model for real (Qwen3.5-2B + LoRA adapter +
  dual-channel offsets) and accepts typed facts/barge-ins mid-generation.
  Needs a saved checkpoint (see ``benchmark4 --save-dir``) and torch.

See ``reports/phase5-live-demo.md`` for what is measured vs reconstructed.
"""

__all__ = ["timeline", "server"]
