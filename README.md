# Continuous-SLM

Bounded-state, decoupled-clocks continuous-stream SLM benchmark (Phases 1-3).

Phase 1: a frozen `Qwen/Qwen3-0.6B` backbone receives one continuous embedding per
simulated 10 Hz sensory tick — a learned sensory projector output **added
to a tick-token embedding** — keeps a bounded sink+rolling KV cache, and a
learned head emits `idle` / `act` / `alert` per tick. The stream must learn
composite temporal rules (A...B within a window = act; sustained high
energy for 3 ticks = alert) from the sensory features alone.

Phase 2-3: the backbone is upgraded to `Qwen/Qwen3.5-2B-Base` (actual verified
HF id; the brief id `Qwen/Qwen3.5-2B` is the instruct release of the same
base). The same frozen-trunk + projector/head architecture is retrained
jointly on (a) the Phase 1 task and (b) a full-duplex pivot benchmark:
world-state destination announcements arrive on world ticks *while* the
model generates a multi-token utterance on token ticks in the same step
stream, and a mid-utterance fact change must pivot the continuation.
The turn-based polling baseline is re-run fairly with supervised
label-token logit-choice scoring (closing Phase 1's free-generation format
failure), and a brain monitor (Qwen-Scope SAE compatibility/hook analysis
plus linear probes on the residual stream) tracks when the new fact becomes
internally represented. Phase 3 exports a <10 MB replay JSON.

Head-to-head baseline: the same frozen backbone polled every 10 ticks with
a fixed few-shot text prompt over the tick window. Metrics on held-out
episodes: per-tick and per-event F1, reaction latency in ticks,
false-alarm rate on idle ticks, and measured compute (forward passes/sec,
tokens/sec) on an L4 GPU; pivot latency/accuracy on pivot episodes versus
non-pivot controls.

## Layout

- `src/continuous_slm/generator.py` — deterministic synthetic benchmark (Phase 1)
- `src/continuous_slm/pivot.py` — pivot episodes: world stream while generating + pivot metrics
- `src/continuous_slm/model.py` — projector + tick embedding + head + bounded KV
- `src/continuous_slm/phase2.py` — joint training + streaming pivot evaluation
- `src/continuous_slm/supervised.py` — supervised logit-choice polling baseline
- `src/continuous_slm/monitor.py` — SAE check/hooks + linear probes
- `src/continuous_slm/benchmark.py` — Phase 1 runner; writes `reports/metrics.json`
- `src/continuous_slm/benchmark2.py` — Phase 2-3 runner; writes `reports/metrics-phase2.json` + replay
- `tests/` — light CPU unit tests (no weight downloads)
- `reports/` — Phase 1 report (`phase1-rubato-stream.md`), Phase 2-3 report (`phase2-3-fullduplex.md`)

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
python -m continuous_slm.benchmark2 --device cuda --out reports/metrics-phase2.json
```

See `AGENTS.md` for project rules. Phase 1 results: `reports/`.
