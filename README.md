# Continuous-SLM

Bounded-state, decoupled-clocks continuous-stream SLM benchmark (Phase 1).

A frozen `Qwen/Qwen3-0.6B` backbone receives one continuous embedding per
simulated 10 Hz sensory tick — a learned sensory projector output **added
to a tick-token embedding** — keeps a bounded sink+rolling KV cache, and a
learned head emits `idle` / `act` / `alert` per tick. The stream must learn
composite temporal rules (A...B within a window = act; sustained high
energy for 3 ticks = alert) from the sensory features alone.

Head-to-head baseline: the same frozen backbone polled every 10 ticks with
a fixed few-shot text prompt over the tick window. Metrics on held-out
episodes: per-tick and per-event F1, reaction latency in ticks,
false-alarm rate on idle ticks, and measured compute (forward passes/sec,
tokens/sec) on an L4 GPU.

## Layout

- `src/continuous_slm/generator.py` — deterministic synthetic benchmark
- `src/continuous_slm/model.py` — projector + tick embedding + head + bounded KV
- `src/continuous_slm/baseline.py` — turn-based polling baseline
- `src/continuous_slm/benchmark.py` — runner; writes `reports/metrics.json`
- `tests/` — light CPU unit tests (no weight downloads)
- `reports/phase1-rubato-stream.md` — paper-grade Phase 1 report

## Quick start

```bash
pip install -e ".[test,lora]"
python -m pytest

# CPU smoke run with a tiny random trunk (no downloads)
python -m continuous_slm.benchmark --tiny-smoke \
  --train-episodes 32 --val-episodes 8 --test-episodes 8 \
  --epochs 2 --skip-baseline --out /tmp/smoke-metrics.json

# Real run (GPU recommended)
python -m continuous_slm.benchmark --device cuda --out reports/metrics.json
```

See `AGENTS.md` for project rules. Phase 1 results: `reports/`.
