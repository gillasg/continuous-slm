# Phase 6 — Live Generative Brain (Saved Weights, Recipe Fix, Long Silence, Live Demo)

*Continuous-stream SLM, Phase 6. Machine-readable results:
[`metrics-phase6-live-brain.json`](./metrics-phase6-live-brain.json).
QA artefacts: [`phase6-demo-qa/`](./phase6-demo-qa/) (5 screenshots, `qa-results.json`, 17 checks).
Prior phases: [`phase4-openended-fullduplex.md`](./phase4-openended-fullduplex.md),
[`phase5-live-demo.md`](./phase5-live-demo.md).*

**Running now:** `http://127.0.0.1:8770/` (Contabo VPS, Tailscale), systemd user unit
`continuous-slm-demo.service`, bound `0.0.0.0:8770`, mode `live` (verified via `/health`:
`mode=live`, `probe_source=live-probe-logreg (checkpoint)`).

## TL;DR

- Phase 4 weights were never persisted. Phase 6 retrains the same architecture
  (Qwen3.5-2B-Base text trunk, rank-16 LoRA, dual-channel stream adapter, KV cap 256),
  selects the checkpoint on held-out validation generation, and saves it to disk with a
  sha256 manifest (below). The serving path was audited against the saved file: a loaded
  LoRA tensor matches the safetensors entry with max diff 0.0.
- Recipe fact-update slice (held-out test, same 40 fact episodes as Phase 4):
  **3/7 (Phase 4) → 7/7 (Phase 6)**. All 7 recipe transcripts name the new ingredient
  and assert no stale ingredient; samples are in the metrics file.
- Long-horizon silence: Phase 4 emitted about 1,050 non-idle tokens across each 1,050-tick
  idle stretch. Phase 6 measured **0 false alarms in 2,100 idle ticks** (idle-only probe)
  and **0 false alarms in 2,100 idle ticks with alert latency 0 ticks** (anomaly probe).
  The standard long-horizon test episode (seed 900000, 1,242 ticks fed) also shows
  0 false alarms, down from 1,050.
- The browser demo now runs live inference from the saved checkpoint (no replay in the
  serving configuration): typed facts, a mid-sentence Python barge-in, and a log-monitor
  script (INFO line, silent idle ticks, ERROR line, alert) all enter the same KV-cache
  stream. Headless Playwright QA against the running service passes **17/17 checks**,
  including tick ordering in all three scenarios (table in the QA section).
- One regression is stated plainly: distractor immunity on the first 12 test episodes
  fell from 11/12 (Phase 4, same subset) to 5/12. Validation selection did not include
  distractor episodes. See Limitations.

## Saved weights

Local path (gitignored, never committed): `checkpoints/phase6/` in the repo clone
(`/home/dev/continuous-slm/checkpoints/phase6` on the serving host).
Verified on both Oracle (training download) and Contabo (serving copy): manifest matches.

| file | bytes | sha256 |
|---|---|---|
| `adapter/adapter_model.safetensors` | 43,672,224 | `56b12aa2c9f3d57cb10994ce4eb4defdbc4aa9c7614e872196711c2f9c158424` |
| `adapter_vecs.pt` | 18,253 | `8f7ad923ce2f60466bd4c3aa7229c129aaedbf008f3f19852b2d1d46e17f4557` |
| `probe_interruption.pt` | 41,277 | `16aaddcd9e4efd6be1d0f47020aee004e4583c56fb98772afcb69c76202802ab` |
| `adapter/adapter_config.json` | 1,199 | `640bc9c8f0563c58dab2d57d5eef11774d26f7bc9b6d22c2b629cb67784f2391` |
| `adapter/README.md` | 5,194 | `678ea4670b5dbd40f594cb2743c69f19fbd3a9fdee1da8c257218ab0e1d02714` |
| `ckpt-info.json` | 229 | `a4d58bd7f0df3905ae14bbf1f4830c42c83645ab32897933c1738af696f097a0` |

`ckpt-info.json`: model `Qwen/Qwen3.5-2B-Base`, trainable params 10,915,840, best seed 0,
best epoch 0 (by teacher-forced val loss; seed selection itself used validation generation).

Backbone note: Phase 4 trained on the instruct checkpoint `Qwen/Qwen3.5-2B`. Phase 6 uses
`Qwen/Qwen3.5-2B-Base` per the Phase 6 brief. Same text trunk config (hidden 2048,
24 layers, 18 linear-attention + 6 full-attention). Before/after comparisons below use the
same test split and rubric, so the split itself is unchanged.

## What changed in training (`phase6.py`, `benchmark6.py`)

Base set unchanged: train 160/cat × 4 = 640, val 32/cat = 128 (Phase 4 seeds and pools).
Augmentation (190 train episodes, train split only):

| addition | n | construction |
|---|---|---|
| forced-domain recipe oversample | 96 | `fact_update` with `subtype=recipe`, train seeds 710000+ |
| custom substitution episodes | 64 | 8 dish/ingredient pairs absent from all Phase 4 pools, Phase 6 phrasings, train seeds 720000+ |
| long silent-monitor episodes | 24 | idle totals 260–699 ticks, anomaly/idle-only alternating, seeds 730000+ |
| long-horizon training episodes | 6 | 600 idle ticks, seeds 740000+ |

Disjointness is asserted in code and tests: custom entities intersect no Phase 4 pool
(train/val/test), custom template strings intersect no Phase 4 phrasing list
(`custom_recipes_disjoint_from_test`, `custom_templates_disjoint_from_phase4`).

Two training-loop changes in `phase4.train_openended` (opt-in flag):

- Length-grouped batches with a 1,000-token budget per batch. A fixed batch of 4
  long episodes (~700 tokens each) OOMed the 22 GB L4 in the first attempt; the budget
  caps long batches at 1–2 episodes.
- Seed selection by validation generation rubric (recipe 16 forced + fact 16 + monitor 8,
  streamed). Seed 0 scored recipe 16/16, fact 16/16, monitor 8/8, best val TF loss 2.9835
  (epoch 0 of 2, cosine schedule), and the seed loop stopped there. Phase 4 training was
  bistable across identical-spec runs; selection on val generation is the guard used here.
  Only one seed was trained, so bistability is contained by selection, not characterised.

## Results (held-out test, streaming arm, same split as Phase 4)

| slice | Phase 4 | Phase 6 |
|---|---|---|
| fact-update total | 35/40 | **38/40** (flight 6/7, price 3/3, sensor 7/7, recipe 7/7, sports 6/6, weather 9/10) |
| recipe subset | 3/7 | **7/7** |
| barge-in | 48/48 (full) | 24/24 (subset: 8/subtype) |
| silent monitor anomaly | 20/20 (full) | 10/10 (subset) |
| silent monitor idle-only | 20/20 (full) | 9/10 (subset) |
| distractor | 38/40 (full), 11/12 (first 12) | **5/12 (first 12)** |
| long-horizon pivot | 2/2, 1,050 false alarms each | 1/1 evaluated, 0 false alarms |

Silence probes (custom, test split seeds 930000/930001, 2,100 planned idle ticks each;
the Phase 4 trained idle range was 24–44 ticks, so 2,100 is 48–88× that range):

| probe | idle emissions | false alarms | alert latency | pass |
|---|---|---|---|---|
| idle-only, 2,100 ticks | 2,100 | 0 | n/a | yes |
| anomaly, 2,100 ticks | 2,100 | 0 | 0 ticks from anomaly end | yes |

Brain monitor (probes trained on train split TF hiddens, test n=32 episodes):
interruption_detected accuracy 0.856, distractor_vs_relevant 0.831, current_goal_shift 0.896.
Interruption crossing rate 20/20 relevant episodes, mean latency 0.15 ticks from mid-event
start, mean lead 31.75 ticks (median 27) before the first post-event emission. Phase 4
values were 0.892 / lead 31.5 for comparison.

## Live demo

Serving: `python -m continuous_slm.demo --live --ckpt checkpoints/phase6 --device cpu
--dtype float32` on Contabo (systemd user unit, updated ExecStart). CPU tick cost after
warmup is roughly 1–9 s per generation tick on this host (first chunk forward in a fresh
process includes about 2–5 min of kernel warmup); event segments are prefilled in one
chunked forward and framed out one tick at a time, generation remains sequential.
Peak service memory measured 9.4 GB (fp32 weights dominate) on an 11 GB host.
Model steps run in a worker thread (`asyncio.to_thread`); inject/script/load handlers do
the same so the event loop never waits on the model lock (a synchronous lock wait in the
handler froze `/health` during long steps in an earlier build; fixed and retested).

Scenarios (catalogue):

1. `fact_update`: generated weather reply pivots on a typed fact.
2. `barge_in_python`: mid-sentence barge-in, "now in Python, please".
3. `log_monitor`: silent idle ticks interleaved with log lines. INFO line returns to idle;
   the ALARM line (error rate climbed to 503/min, above a 10/min limit, database pool
   exhausted) switches the segment to `alert`. A plainer ERROR phrasing produced idle
   tokens instead of an alert in a direct trial; the alarm-structured phrasing produced
   alert text (below). The scenario line is a demo prompt; weights are unchanged.
4. `silent_monitor`: sensor anomaly alert, as in Phase 5.

The interruption-probe meter is live: score computed per tick from the saved probe on the
final hidden state, threshold 0.50, sparkline + crossing tick + lead readout in the UI.

### QA — tick ordering (Playwright, against the running service, 17/17 pass)

Full records: [`phase6-demo-qa/qa-results.json`](./phase6-demo-qa/qa-results.json).

| scenario | event span | probe cross | first post-event emission | check |
|---|---|---|---|---|
| barge-in | 30–40 | 35 | 40 | pivot == event end (0 extra ticks); post text starts ` — here it is in Python:\n``` ` |
| log monitor | INFO 33–56, ERROR 69–110 | 69 (at ERROR start) | 110 (alert) | 13 idle ticks before ERROR; alert lands on ERROR last tick |
| typed fact | ends 44 | 35 | 44 | pivot == event end |

Log-monitor alert text (live model output, first tokens):
`Warning — checkout-service worker-3 is at 503/min, past the 10/min limit, so inspect it now.`

Screenshots: [`01-live-loaded.png`](./phase6-demo-qa/01-live-loaded.png),
[`02-barge-mid-generation.png`](./phase6-demo-qa/02-barge-mid-generation.png),
[`03-barge-pivot.png`](./phase6-demo-qa/03-barge-pivot.png),
[`04-log-monitor-alert.png`](./phase6-demo-qa/04-log-monitor-alert.png),
[`05-typed-fact-pivot.png`](./phase6-demo-qa/05-typed-fact-pivot.png).

Unit tests: 86 collected, 86 passed on the Contabo host (`pytest -q`, CPU, includes
Phase 6 augmentation disjointness and tiny-trunk live ordering tests).

## GPU accounting

Account `default`, one session `continuous-slm-p6` (L4), created only after the account
was free (a foreign L4 session held it at task start; it was not stopped by us).
Balance at our session creation: 143.67 CU. At teardown: 141.94 CU. Spend: **1.73 CU**,
against the 8.0 CU cap. The spend includes one OOM-aborted training attempt (fixed with
the token-budget batching, then rerun in the same session). Benchmark wall time 1,736 s
for the completed run (training 2 epochs, val generation, test subsets, silence probes,
probes, checkpoint save).

Teardown: session stopped by name, then `Active assignments: 0` verified twice, plus
`No active sessions found on server` twice and usage rate 0.00/hr. No other session was
created, stopped, or used.

## Limitations

1. Distractor regression: 5/12 on the Phase 4-comparable subset (Phase 4: 11/12 on the
   same 12, 38/40 full). Validation selection scored recipe/fact/monitor only. A future
   run should include distractor (and a short silence check) in the selection composite.
2. Standard silent-monitor idle-only scored 9/10 (subset) while the 2,100-tick silence
   probes scored 0 false alarms. Different seeds and horizons; neither number covers the
   other. One short idle-only failure remains unexplained at episode level (per-episode
   transcripts for that slice were not exported).
3. One seed trained. Val-generation selection guards the recipe/fact/monitor slices for
   this seed; it does not estimate run-to-run variance (Phase 4 attempt 1 vs 2 differed
   sharply under an identical spec).
4. CPU serving latency is seconds per token. The demo is a research instrument on a
   shared 6-core host, not a real-time service. fp32 serving peaked at 9.4 GB on an
   11 GB host; the service was OOM-killed once when a second model copy was started
   next to it for testing (since removed; the service auto-restarted and was then
   restarted cleanly with fixes). Do not run a second copy on this host.
5. The rubric is the Phase 4 lexical rubric (new-fact presence + stale-sentence check).
   It does not judge topical correctness beyond those checks.
6. Checkpoint selection used epoch 0 by val TF loss within the selected seed, as in
   Phase 4. Val TF loss rose in epoch 1 (2.98 → 3.10) while train loss fell to 0.025.

## Reproduce

```bash
python -m pytest
# GPU run (Colab L4, scripts/colab_bootstrap6.py, env knobs P6_*):
python -m continuous_slm.benchmark6 --device cuda \
    --model-id Qwen/Qwen3.5-2B-Base --epochs 2 --seeds 0,1 \
    --out reports/metrics-phase6-live-brain.json \
    --save-dir checkpoints/phase6
# Live demo (CPU host):
python -m continuous_slm.demo --live --ckpt checkpoints/phase6 \
    --model-id Qwen/Qwen3.5-2B-Base --device cpu --dtype float32 --port 8770
python scripts/qa_phase6_playwright.py   # against the running service
```
