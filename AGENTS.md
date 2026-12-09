# Continuous-SLM — Project Rules

Bounded-state decoupled-clocks continuous-stream benchmark (Phase 1 only).
A frozen small language model consumes one learned continuous embedding per
simulated 10 Hz sensory tick (no chat prompts in the streaming arm), with a
bounded sink+rolling KV cache, and a learned head emits idle/act/alert per
tick. It is benchmarked head-to-head against a turn-based polling baseline
(same frozen backbone, text prompts every 10 ticks) on a deterministic
synthetic generator whose composite labels are correct by construction.

## Scope

- **Phase 1 only.** Do not add Phase 2+ features (new backbones, latent-burst
  mechanisms, real sensor feeds) without an approved spec.
- Backbone: `Qwen/Qwen3-0.6B` frozen (public, ungated, Apache-2.0).
  `LiquidAI/LFM2-1.2B` is a documented fallback **only** if Qwen access
  fails; record the choice and the failure in `reports/metrics.json`.
- Trainable in the streaming arm: sensory projector, tick embedding, head.
  Rank-8 LoRA only when the head-only arm underfits under the
  pre-registered rule in `benchmark.py` (validation macro-F1 < 0.85).

## Non-negotiables

1. **Generator invariants are the ground truth.** Labels come only from the
   rule in `generator.labels_from_masks` / `labels_from_features`. Any
   generator change must keep the invariant tests green (act only at a B
   tick with a prior A within the window; alert only after 3 consecutive
   high-energy ticks; singletons/pulses/decoys/blips are idle).
2. **Split seeds stay disjoint:** train `[0, N)`, val `[100000, ...)`,
   test `[200000, ...)`. Never evaluate on training seeds; never tune on
   test episodes.
3. **No turn-based chat prompts in the streaming arm.** One tick = one
   sequence position = one forward pass at inference.
4. **Bounded state is part of the claim.** Streaming inference must use
   the sink+rolling KV trim (`model.trim_cache`) with an explicit token
   cap; report the cap with every streaming number.
5. **Honest metrics.** Use the fixed definitions in `metrics.py` for both
   arms. The polling baseline emits decisions only at poll ticks; other
   ticks score as idle -- say so wherever its numbers appear.
6. **Light tests.** Unit tests must run on CPU without downloading model
   weights (tiny random trunk only). Real-weight runs happen on Colab L4.
7. **GPU hygiene (Colab).** One named L4 session per run; on teardown stop
   the session and verify `Active assignments: 0` **twice**; print the CU
   balance before and after. Check for an existing idle L4 first and
   prefer reusing it over creating a second billable session. Never stop
   a session you did not create (check the session name first).
8. **No AI attribution** in code, docs, commits, or report copy.

## Commands

```bash
python -m pytest                                   # light CPU unit tests
python -m continuous_slm.benchmark --tiny-smoke \
    --train-episodes 32 --val-episodes 8 --test-episodes 8 \
    --epochs 2 --skip-baseline --out /tmp/smoke-metrics.json

# Real run (Colab L4): see scripts/colab_bootstrap.py
python -m continuous_slm.benchmark --device cuda \
    --train-episodes 512 --val-episodes 64 --test-episodes 128 \
    --epochs 15 --baseline-episodes 24 --out reports/metrics.json
```

## Layout

- `src/continuous_slm/generator.py` — deterministic episodes + labelling rule.
- `src/continuous_slm/model.py` — projector, tick embedding, head, bounded KV.
- `src/continuous_slm/train.py` — projector/head (+LoRA) training loop.
- `src/continuous_slm/baseline.py` — turn-based polling baseline (text prompt).
- `src/continuous_slm/metrics.py` — fixed per-tick/per-event/latency metrics.
- `src/continuous_slm/benchmark.py` — head-to-head runner, writes metrics.json.
- `scripts/colab_bootstrap.py` — executed inside the Colab VM via `colab exec`.
- `reports/` — Phase 1 report (`phase1-rubato-stream.md`) + `metrics.json`.
