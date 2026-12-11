# Continuous-SLM — Project Rules

Bounded-state decoupled-clocks continuous-stream benchmark (Phase 1; Phase 2-3:
full-duplex pivot benchmark on the upgraded backbone; Phase 4 approved spec:
true open-ended full-duplex English brain).
A frozen small language model consumes one learned continuous embedding per
simulated 10 Hz sensory tick (no chat prompts in the streaming arm), with a
bounded sink+rolling KV cache, and a learned head emits idle/act/alert per
tick. It is benchmarked head-to-head against a turn-based polling baseline
(same frozen backbone, text prompts every 10 ticks) on a deterministic
synthetic generator whose composite labels are correct by construction.

## Scope

- **Phases 1-4.** Phase 2 upgrades the backbone and adds the full-duplex
  mid-sentence pivot benchmark, the fair supervised (logit-choice) polling
  baseline, and the brain monitor (SAE check + linear probes); Phase 3 is the
  replay export + `reports/phase2-3-fullduplex.md`. **Phase 4** (new approved
  spec): true open-ended full-duplex English — async natural-language
  events/barge-ins interleaved token-by-token with free generation (or
  silent ` idle` ticks), 5-category benchmark (fact update, barge-in,
  silent monitor, distractor immunity, long horizon), turn-based + polling
  baselines, brain-monitor probes; results in
  `reports/phase4-openended-fullduplex.md` + `metrics-phase4-openended.json`.
  **Phase 5 (Part A, approved): live WebSocket full-duplex demo** —
  `src/continuous_slm/demo/` serves a single self-contained page with a
  tick-by-tick stream of the recorded Phase-4 run (replay runtime, torch-free)
  plus a real live runtime (`--live --ckpt`, needs a saved checkpoint), a live
  interruption-probe meter, an event log, a systemd user unit and headless
  Playwright QA (`scripts/qa_demo_playwright.py`); results in
  `reports/phase5-live-demo.md` + `metrics-phase5-demo.json`. **Phase 6**:
  retrain with persisted weights (`checkpoints/phase6`, gitignored, sha256
  manifest inside), recipe oversample + custom substitution augmentation
  and long-idle training (`phase6.py`, `benchmark6.py`), live demo served
  from the checkpoint on CPU (`--live --ckpt checkpoints/phase6`, dtype
  float32; event segments prefilled in one forward, generation sequential),
  log-monitor/barge-in scenarios in `demo/live.py`, QA in
  `scripts/qa_phase6_playwright.py`; results in
  `reports/phase6-live-brain.md` + `metrics-phase6-live-brain.json`.
  **Phase 7 (UI):** the demo page is rebuilt as an ultra-minimal single stream
  view (health pill, three one-click presets, inline interruption/pivot
  markers, one interruption input, thin probe meter); QA in
  `scripts/qa_phase7_playwright.py` with screenshots in
  `reports/phase7-ui-qa/`. Backend and all four scenarios are unchanged.
- Phase 4 backbone: `Qwen/Qwen3.5-2B` instruct (public, ungated,
  Apache-2.0; verified live on HF), rank-16 LoRA always-on per the Phase 4
  spec (Q/K/V/O + MLP) plus the Dual-Channel Stream Adapter (learned
  event/gen embedding offsets; KV cap 256 on full-attention layers + O(1)
  recurrent state on linear layers). Phase 4 splits are entity/phrasing
  disjoint by construction (seeds train `[700000,...)`, val `[800000,...)`,
  test `[900000,...)`; see `openended.split_disjointness_report`).
- Phase 1 backbone: `Qwen/Qwen3-0.6B` frozen (public, ungated, Apache-2.0).
  `LiquidAI/LFM2-1.2B` was a documented fallback **only** if Qwen access
  failed (it did not).
- Phase 2 backbone (actual id, verified via the HF API): `Qwen/Qwen3.5-2B-Base`
  frozen (public, ungated, Apache-2.0). The brief id `Qwen/Qwen3.5-2B` is the
  instruct multimodal release (same text config); `-Base` is its base model
  and the SAE's base model, so `-Base` is used and the substitution is
  documented in `reports/metrics-phase2.json`. Qwen3.5 is hybrid: 18/24
  linear-attention layers (fixed-size recurrent state) + 6/24 full-attention
  layers (rolling KV cap applies) -- report bounded state in exactly those
  terms.
- Trainable in the streaming arm: sensory projector, tick embedding, head
  (jointly with the pivot LM-steering loss in Phase 2). Rank-8 LoRA only when
  the head-only arm underfits under the pre-registered rule (restored
  validation macro-F1 < 0.85 on the Phase 1 task; pivot val accuracy alone
  never fires LoRA).

## Non-negotiables

1. **Generator invariants are the ground truth.** Labels come only from the
   rule in `generator.labels_from_masks` / `labels_from_features`. Any
   generator change must keep the invariant tests green (act only at a B
   tick with a prior A within the window; alert only after 3 consecutive
   high-energy ticks; singletons/pulses/decoys/blips are idle).
2. **Split seeds stay disjoint:** Phase 1 train `[0, N)`, val `[100000, ...)`,
   test `[200000, ...)`; pivot train `[300000, ...)`, val `[400000, ...)`,
   test `[500000, ...)`; Phase 4 (per category) train `[700000, ...)`,
   val `[800000, ...)`, test `[900000, ...)` with entity/phrasing pools
   disjoint across splits (proof: `openended.split_disjointness_report`).
   Never evaluate on training seeds; never tune on test episodes.
3. **No turn-based chat prompts in the streaming arm (Phases 1-3).** One tick = one
   sequence position = one forward pass at inference. In pivot episodes,
   generation ticks use real token embeddings in the same step stream as
   world/projector ticks (full duplex); that is streaming, not chat.
   Phase 4 keeps the same one-position-per-tick stream: EVENT positions
   (real tokens of an incoming natural-language event) and GEN positions
   (the model's own emissions, or the single ` idle` token when silent)
   share one cache stream; the Phase-1 projector/head are unused in
   Phase 4 (trainable = rank-16 LoRA + adapter channel vectors).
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

# Phase 1 real run (Colab L4): see scripts/colab_bootstrap.py
python -m continuous_slm.benchmark --device cuda \
    --train-episodes 512 --val-episodes 64 --test-episodes 128 \
    --epochs 15 --baseline-episodes 24 --out reports/metrics.json

# Phase 2-3 real run (Colab L4): see scripts/colab_bootstrap2.py
python -m continuous_slm.benchmark2 --device cuda \
    --model-id Qwen/Qwen3.5-2B-Base --epochs 10 \
    --out reports/metrics-phase2.json --replay-out reports/replay-phase2.json

# Phase 5 demo (CPU host): replay runtime + systemd unit + headless QA
python -m continuous_slm.demo --host 0.0.0.0 --port 8770
python scripts/qa_demo_playwright.py       # 22 tick-ordering assertions
python scripts/build_demo_metrics.py

# Phase 4 real run (Colab L4): see scripts/colab_bootstrap4.py (env-counted)
python -m continuous_slm.benchmark4 --device cuda \
    --model-id Qwen/Qwen3.5-2B --epochs 3 \
    --out reports/metrics-phase4-openended.json \
    --replay-out reports/replay-phase4-openended.json \
    --save-dir reports/ckpt-phase4   # persists LoRA + channels + probe for the live demo

# Phase 6 real run (Colab L4): see scripts/colab_bootstrap6.py
python -m continuous_slm.benchmark6 --device cuda \
    --model-id Qwen/Qwen3.5-2B-Base --epochs 2 --seeds 0,1 \
    --out reports/metrics-phase6-live-brain.json \
    --save-dir checkpoints/phase6   # LoRA + channels + probe + sha256sums.json

# Phase 6 live demo (MacBook MPS, from the saved checkpoint; loopback only)
# Started/stopped on the Mac by scripts/demo-mac-control.sh (via Lattice
# Start/Stop); the old Contabo systemd unit is disabled, not deleted.
python -m continuous_slm.demo --live --ckpt checkpoints/phase6 \
    --model-id Qwen/Qwen3.5-2B-Base --device mps --dtype bfloat16 \
    --host 127.0.0.1 --port 8770
python scripts/qa_phase6_playwright.py   # against the running service
python scripts/qa_phase7_playwright.py --phase core   # UI: presets, pivot, probe
python scripts/qa_phase7_playwright.py --phase silent # UI: silent-monitor preset
```

## Layout

- `src/continuous_slm/generator.py` — deterministic Phase 1 episodes + labelling rule.
- `src/continuous_slm/pivot.py` — Phase 2 pivot episodes (world stream while generating) + pivot metrics.
- `src/continuous_slm/model.py` — projector, tick embedding, head, bounded KV.
- `src/continuous_slm/train.py` — Phase 1 projector/head (+LoRA) training loop.
- `src/continuous_slm/phase2.py` — joint Phase1-head + pivot-LM training; streaming pivot eval.
- `src/continuous_slm/baseline.py` — Phase 1 turn-based polling baseline (free generation).
- `src/continuous_slm/supervised.py` — Phase 2 supervised logit-choice polling (both tasks).
- `src/continuous_slm/monitor.py` — SAE compatibility/hook analysis + linear probes.
- `src/continuous_slm/metrics.py` — fixed per-tick/per-event/latency metrics.
- `src/continuous_slm/benchmark.py` — Phase 1 runner, writes metrics.json.
- `src/continuous_slm/benchmark2.py` — Phase 2-3 runner, writes metrics-phase2.json + replay.
- `src/continuous_slm/openended.py` — Phase 4 generator (5 categories, disjoint pools) + rubric (torch-free).
- `src/continuous_slm/phase4.py` — Phase 4 adapter, training, streaming/turn-based/polling schedulers, probes.
- `src/continuous_slm/benchmark4.py` — Phase 4 runner, writes metrics-phase4-openended.json + replay.
- `src/continuous_slm/phase6.py` — Phase 6 augmentation (recipe oversample, custom substitutions disjoint from all Phase 4 pools, long-idle episodes).
- `src/continuous_slm/benchmark6.py` — Phase 6 runner: seed selection by validation generation rubric, test eval, long-silence probe, checkpoint + sha256 manifest, metrics-phase6-live-brain.json.
- `scripts/colab_bootstrap.py` — Phase 1 exec entrypoint inside the Colab VM.
- `scripts/colab_bootstrap2.py` — Phase 2-3 exec entrypoint inside the Colab VM.
- `scripts/colab_bootstrap4.py` — Phase 4 exec entrypoint inside the Colab VM (env-counted smoke/full).
- `scripts/colab_bootstrap6.py` — Phase 6 exec entrypoint inside the Colab VM (env knobs P6_*; tars checkpoint to /content/ckpt-phase6.tgz).
- `src/continuous_slm/demo/` — Phase 5 Part A live demo: `server.py` (FastAPI + WebSocket),
  `timeline.py` (recorded replay runtime), `live.py` (real model runtime), `static/index.html`
  (single-file UI).
- `scripts/continuous-slm-demo.service` + `scripts/install-demo-service.sh` — systemd user unit.
- `scripts/qa_demo_playwright.py` — headless tick-ordering QA (+ screenshots in `reports/phase5-demo-qa/`).
- `scripts/qa_phase6_playwright.py` — Phase 6 live-service QA (barge-in, log-monitor, typed fact; screenshots in `reports/phase6-demo-qa/`).
- `scripts/qa_phase7_playwright.py` — Phase 7 ultra-minimal live-UI QA (status pill, three presets, inline pivot markers, probe meter, console errors; screenshots in `reports/phase7-ui-qa/`).
- `scripts/build_demo_metrics.py` — writes `reports/metrics-phase5-demo.json`.
- `reports/` — Phase 1 report + metrics; Phase 2-3 report + metrics + replay JSON; Phase 4 report + metrics + replay JSON; Phase 5 demo report + metrics + QA screenshots; Phase 6 live-brain report + metrics + QA screenshots; Phase 7 UI QA artefacts. Trained weights live in `checkpoints/phase6/` (gitignored, never committed).
