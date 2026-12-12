# Phases 2-3 — Full-Duplex Pivot Benchmark on Qwen3.5-2B-Base

*Continuous-stream SLM, Phases 2-3 (approved; stops here, no Phase 4).
Machine-readable results: [`metrics-phase2.json`](./metrics-phase2.json);
replay export: [`replay-phase2.json`](./replay-phase2.json) (440,988 bytes).
Phase 1 baseline for comparison: [`phase1-rubato-stream.md`](./phase1-rubato-stream.md).*

## TL;DR

- Backbone upgraded to **`Qwen/Qwen3.5-2B-Base`** (actual verified HF id;
  see verification below), frozen, with the Phase 1 architecture kept:
  sensory projector (+tick embedding) at 10 Hz ticks, bounded state,
  idle/act/alert head — jointly retrained with a pivot LM-steering loss.
  **Rank-8 LoRA not triggered**: restored head-only Phase 1 val macro-F1
  **1.0000** (pre-registered trigger < 0.85, unchanged from Phase 1).
- Phase 1 task on the new backbone (64 held-out test episodes,
  4,933 ticks): streaming **accuracy 1.0000, macro-F1 1.0000**, act recall
  117/117, alert recall 95/95, latency 0 ticks, false alarms 0.
- **Pivot benchmark** (96 test episodes, 55 pivot / 41 control):
  teacher-forced **and** free-greedy pivot slot accuracy **110/110 = 1.000**;
  non-pivot control slot accuracy 79/82 TF (0.963) / 77/82 free (0.939);
  stale (old-fact) continuations **0** in both passes. Internal pivot
  latency (announce tick → first tick whose candidate distribution picks
  the new fact): **mean 0.36 ticks, median 0, max 1**, flip rate 55/55.
  Emitted-slot latency: mean 3.6 ticks — that is the announce→next-slot
  distance in the tick schedule, not model slowness.
- **Fair supervised polling** (label-token logit-choice, no generation —
  closes Phase 1's 178/178-unparsed format failure):
  - Phase 1 task: macro-F1 **0.3293** despite working format. At poll
    ticks directly it scores only **65/178 = 0.365** (always-idle would
    score 165/178): the frozen base model is heavily alert-biased on the
    text-rendered stream (alert chosen at 115/178 polls). Format fixed;
    perception through text prompts was not.
  - Pivot task: pivot-slot accuracy **62/110 = 0.564** vs control
    **82/82 = 1.000**; 44/110 pivot slots were provably stale (pivot
    announce after the last poll before the slot), capping any polling
    policy at 66/110 = 0.600. First poll that can know the new fact:
    mean **4.89 ticks** after the announce (structural poll quantization).
    The streaming policy flips internally in ≤1 tick.
- **Brain monitor.** SAE: the brief's exact id does not exist; the real
  `Qwen/SAE-Res-Qwen3.5-2B-Base-W32K-L0_50` is **dimensionally compatible**
  with the -Base backbone (d_model 2048, 24 layers, resid_post) and was
  hooked at layer 12 on 24 pivot episodes — top feature AUC 0.326
  (post-pivot *lower*), best post-higher feature AUC 0.615: weak, as
  expected off-distribution. Linear probes on the residual stream are
  strong: held-out test current-fact accuracy **0.972** (token steps
  0.972), pivot-happened crossing at the announce tick in 26/26 test
  pivot episodes (mean lead before the emitted slot 3.81 ticks).

## HF verification: brief ids vs actual ids

Verified via the Hugging Face API (`/api/models/<id>` + `config.json`)
before the run; recorded verbatim in `metrics-phase2.json:hf_verification`.

| brief id | exists | gated | license | actual used |
|---|---|---|---|---|
| `Qwen/Qwen3.5-2B` | yes | false | apache-2.0 | exists, but it is the **instruct** `Qwen3_5ForConditionalGeneration` release |
| `Qwen/Qwen3.5-2B-Base` | yes | false | apache-2.0 | **used** — identical text config; the base model of both the instruct id and the SAE |
| `Qwen/SAE-Res-Qwen3.5-2B-Base-W32K` | **no (401)** | — | — | does not exist |
| `Qwen/SAE-Res-Qwen3.5-2B-Base-W32K-L0_50` | yes | false | other (Qwen) | **used** (k=50; `-L0_100` k=100 also exists) |

Backbone text config (both ids): `Qwen3_5ForConditionalGeneration` /
text trunk loads via `AutoModelForCausalLM` as `Qwen3_5ForCausalLM`,
hidden 2048, 24 layers, vocab 248,320, tied embeddings, **hybrid**:
18 linear-attention (gated delta rule) layers + 6 full-attention layers
(every 4th), `full_attention_interval=4`. AutoModelForCausalLM loading
and cached step forwards were probe-verified on the L4 before the run.

Bounded-state semantics on this trunk (stated wherever numbers appear):
the rolling cap trims keys/values on the 6 full-attention layers only;
linear layers carry fixed-size recurrent/conv state that is never
trimmed. "Bounded" here = cap 64 positions (primary) on full-attention
KV + fixed-size recurrent state per linear layer — not a pure KV cap.

## Architecture (unchanged in kind from Phase 1)

```
world tick x_t (8-dim, 10 Hz) ──Projector──┐
                                            ├─► frozen Qwen3.5-2B-Base trunk
token tick (prev. emitted word) ──embed─────┘   (1 position per tick,
                                                 sink+rolling cap 64)
last hidden state ──► idle/act/alert head  (Phase 1 task)
last hidden state ──► LM head              (utterance words; pivot slots)
```

One tick = one position. World ticks and generation (token) ticks share
the same step stream (full duplex): the model keeps ingesting world
announcements while it is mid-utterance. Trainable (head-only arm):
projector (8→256→256→2048), tick embedding, classification head —
**1,125,907 params**; backbone frozen throughout.

## Pivot benchmark specification

Generator: `src/continuous_slm/pivot.py` (Phase 1 generator untouched).
Utterance template (fixed): `I will head <FACT> and then confirm <FACT> ready .`
with `<FACT>` ∈ {north, south, east, west} at slots after ` head` and
after ` confirm`. Schedule: tick 0 announces F0 (one-hot dims 0–3 +
update marker dim 4); between utterance words, 0–2 refresh world ticks
(noise only — fact memory must persist in state from the announce tick);
token ticks feed the previous utterance word and predict the next.
Pivot episodes (60% by construction): one extra announce of F1 ≠ F0 at a
uniformly randomised gap before the slot-2 tick (before slot 1, between
slots, or immediately before slot 2). Controls: no change announce.
Correct fact at a slot = latest announced fact at that slot tick.
Seeds disjoint: pivot train [300000, 512), val [400000, 64),
test [500000, 96) → test has 55 pivot / 41 control episodes, 192 fact
slots (110 pivot / 82 control), 1,886 ticks.

Player-visible metrics (fixed definitions in `pivot.summarize_pivot_records`):
pivot accuracy (choice among the 4 fact tokens at slots, and separately
the greedily emitted token in free generation), non-pivot control
accuracy, stale rate (emitting F0 after the pivot), internal pivot
latency (announce tick → first tick with candidate argmax = F1),
emitted pivot latency (announce tick → first post-pivot slot emitting F1).

## Training (joint, pre-registered before the run)

Loss = Phase 1 per-tick head CE (balanced class weights, as Phase 1)
+ 2.0 × pivot LM CE (next-word at token ticks; fact-slot outputs ×5).
Checkpoint: combined 0.5·(Phase 1 val macro-F1 + pivot val slot accuracy),
best epoch restored (epoch 6). LoRA rule unchanged from Phase 1 and
registered in the code before training: rank-8 LoRA only if restored
head-only Phase 1 val macro-F1 < 0.85; pivot val accuracy alone never
fires it. Optimizer AdamW lr 1e-3 cosine, batch 8+8, 10 epochs / 640 steps,
512 Phase 1 + 512 pivot train episodes (Phase 1 splits and counts as
Phase 1). A finite-loss/gradient guard skips non-finite batches instead
of poisoning parameters (0 batches skipped in the final run; see GPU
accounting for why the guard exists).

| epoch | head loss | pivot LM loss | Phase 1 val F1 | pivot val slot acc |
|---|---|---|---|---|
| 0 | 0.4752 | 4.6122 | 0.7696 | 0.734 |
| 1 | 0.0802 | 0.1983 | 0.8891 | 0.945 |
| 2 | 0.0357 | 0.0447 | 0.9016 | 0.992 |
| 3 | 0.0269 | 0.0077 | 0.9246 | 0.992 |
| 4 | 0.0068 | 0.0086 | 0.9941 | 0.977 |
| 5 | 0.0009 | 0.0104 | 0.9970 | 0.992 |
| 6 (best) | 0.0003 | 0.0002 | **1.0000** | 0.992 |
| 7–9 | ~0.0001 | ~0.0001 | 1.0000 | 0.992 |

Final val: Phase 1 macro-F1 1.0000 (all classes); pivot slots 127/128
(pivot 78/78, control 49/50). **LoRA trigger state: not fired** (1.0000 ≥ 0.85).

## Results — Phase 1 task on the new backbone (held-out test)

| metric | streaming (64 eps, 4,933 ticks) | supervised polling (24 eps, 1,873 ticks) | Phase 1 free-gen polling (for reference) |
|---|---|---|---|
| Accuracy | **1.0000** | 0.8879 | 0.9413 (= idle rate) |
| Macro-F1 | **1.0000** | 0.3293 | 0.3232 |
| F1 idle/act/alert | 1.0 / 1.0 / 1.0 | 0.9429 / 0 / 0.0449 | 0.9697 / 0 / 0 |
| False-alarm rate | **0.0000** | 0.0590 (104 idle ticks) | 0.0000 (never fired) |
| Act recall | **117/117** | 0/47 | 0/47 |
| Alert recall | **95/95** | 4/34 events (0.118) | 0/34 |
| Act latency | **0 ticks** | 1 tick on its single within-window hit | undefined |
| Unparsed | n/a | **0 by construction** (logit choice) | 178/178 |

Poll-tick reckoning (same 24-episode subset, derived from the confusion
matrix + poll-final-tick label counts): only 9/178 polls land on an act
final tick and 4/178 on an alert final tick, so per-tick F1 is structurally
capped for any 10-tick polling policy. But the supervised baseline also
fails the polls it does get: 65/178 poll decisions correct (idle polls
61/165, act 0/9, alert 4/4) vs 165/178 for always-idle — it chooses
`alert` at 115/178 polls. Logit-choice scoring fixed Phase 1's format
failure; it did not make the frozen base model read the text-rendered
stream well. Decisions exist only at poll ticks; all other ticks score
idle, as in Phase 1.

Memory-window ablation (streaming, 16 test episodes, primary cap 64
elsewhere): cap 8 → macro-F1 0.8638, act-event recall 0.429 (same
class-specific signature as Phase 1); caps 16/64 → 1.0000. Caveat, hybrid
trunk: the cap trims only full-attention KV; linear-attention recurrent
state still carries compressed history, so this sweep no longer isolates
total memory the way it did on Qwen3-0.6B.

Compute (L4, fallback linear-attention kernels — see Limitations):
streaming 19.74 forwards/s = 50.7 ms/tick at the 64-token cap (Phase 1
Qwen3-0.6B: 23.84/s, 41.9 ms); supervised polling 4.48 forwards/s,
208,732 prompt tokens / 178 polls (~1,173 tokens per decision, no prefix
caching), 5,252 prompt tokens/s.

## Results — pivot benchmark (96 held-out test episodes)

| metric | streaming TF | streaming free-greedy | supervised polling |
|---|---|---|---|
| Pivot slot accuracy | **110/110 = 1.000** | **110/110 = 1.000** (emitted) | 62/110 = 0.564 |
| Control slot accuracy | 79/82 = 0.963 | 77/82 = 0.939 (emitted) | 82/82 = 1.000 |
| Stale (old-fact) slots | 0 | 0 | 44 slots with stale known fact |
| Internal pivot latency | mean 0.36 / median 0 / max 1 ticks | (same schedule) | first-knowing poll mean 4.89 ticks |
| Emitted pivot latency | — | mean 3.6 / median 3 / max 10 ticks (= schedule distance to slot) | capped at 66/110 by staleness |
| Template next-word agreement (free) | — | 0.9942 | — |

Reading: after the announce tick is ingested, the model's fact-candidate
distribution already favours the new fact at that same tick in 35/55
episodes (latency 0) and by the next tick in all 55 — the steering is in
the representation, not deferred to the slot. The emitted latency is
dominated by when the next fact slot is scheduled (announces land 1–10
ticks before it). Fact slots the model gets wrong are all in control
episodes (no pivot): TF slot-1 94/96, slot-2 95/96 overall. Free-greedy
stays on-template (99.42% next-word agreement), so free emitted accuracy
matches TF choice accuracy on pivots exactly; the 2 extra free control
errors are template derailments, stated in Limitations.

Polling pivot analogue: at each slot the prompt carries the latest fact
a poll strictly before the slot could have delivered (poll ticks
9, 19, …). It matches the known fact at 188/192 slots — it faithfully
says what it knows — but 44/110 pivot slots are decided before any poll
could know the pivot (accuracy ceiling 0.600; achieved 0.564, with 4
further errors where the known fact was fresh). Control episodes are
perfect because F0 never changes. This is the clean structural latency
separation Phase 1 could not measure with a non-functioning baseline:
streaming internal flip ≤1 tick vs polling knowledge at mean 4.89 ticks
(0–9 by poll phase), decisions/s 17.82 streaming steps/s vs 11.41 polling
forwards/s on short prompts.

## Brain monitor

**SAE compatibility verdict** (`monitor.sae_compatibility_verdict`, full
record in metrics): requested id does not exist (above); actual
`…-W32K-L0_50` config — d_model 2048, d_sae 32768, k=50, 24 layers
(0–23), hook `resid_post`, base `Qwen/Qwen3.5-2B-Base` — matches the
backbone text config (hidden 2048, 24 layers): **compatible** with the
-Base backbone (the instruct id shares shapes but is post-trained, so
its residuals would be off-distribution for this SAE). Hook run: layer 12
residual captured per tick on 24 test pivot episodes via a forward hook
on the trunk decoder layer, TopK-50 encoded. Top discriminative features
(post- vs pre-pivot steps): #7850 AUC 0.326 (mean 3.31 → 2.40, *lower*
after pivot), #19694 AUC 0.615 (0.030 → 0.078). For #7850 the
first-crossing latency from the announce tick is mean 0.5 ticks with
mean lead 3.38 ticks before the first post-pivot slot — but at
|AUC−0.5| ≈ 0.17 this is weak/exploratory, and world-tick residuals are
off-distribution for a text-trained SAE (documented caveat, not hidden).

**Linear probes** (fallback/comparison readout, trained on 128 train
episodes only; targets are generator ground-truth world-state variables
per tick: `current_fact` 4-way, `pivot_happened` binary,
`original_fact` 4-way):

| probe | test all steps | test token steps | val all steps |
|---|---|---|---|
| current_fact | **0.972** | 0.972 | 0.986 |
| pivot_happened | 0.956 | 0.951 | 0.967 |
| original_fact | 0.978 | 0.979 | 0.978 |

`pivot_happened` probe crosses 0.5 at the announce tick in 26/26 test
pivot episodes (latency 0, 1 episode with a pre-pivot false crossing);
mean lead before the first post-pivot slot tick 3.81 ticks. The new fact
is linearly present in the residual stream essentially immediately, and
the original fact remains decodable after the pivot (retained memory).

## Replay export (Phase 3)

`reports/replay-phase2.json` — 440,988 bytes (<10 MB): 32 pivot test
episodes (10 Hz world stream: per-tick kind, 8-dim features,
current/original fact, pivot flag; outputs: candidate fact logits,
greedy word, head logits; internal features: final hidden stride-64
subsample per tick, plus SAE layer-12 top-10 features on the 17 replay
episodes that overlap the SAE subset), plus 4 Phase 1 test episodes
(features, labels, predictions, head logits per tick).

## Limitations (stated plainly)

1. **The pivot task is as separable as Phase 1 was.** The announce is a
   clean one-hot + marker; the projector only has to route 4 facts into
   embedding directions the frozen LM head decodes, and the utterance is
   one fixed template (free-greedy template agreement 0.9942 — this is
   template-faithful generation, not open-ended pivoting). Values are
   4-way, slots are known positions, and refresh ticks carry no noise
   fact to confuse memory. Real narrative updates (entangled, referring,
   multi-fact) are unmeasured.
2. **Internal latency 0 is definitional**: the distribution *at* the
   announce position already conditions on the announce embedding. The
   meaningful comparison is ≤1 tick (streaming) vs mean 4.89 ticks to
   first knowing poll (polling), and both are schedule-relative.
3. **Supervised polling perception failure is prompt-specific**: one
   fixed few-shot prompt, one backbone. A better prompt/instruction-tuned
   backbone would poll better; the structural claims (poll quantization,
   staleness ceiling 66/110, Phase-1-task poll opportunities 9 act + 4
   alert of 178) are prompt-independent.
4. **SAE readout is weak and off-distribution** (above); probes are the
   credible monitor. SAE AUCs are exploratory (pooled steps, TopK ties).
5. **Hybrid bounded state**: recurrent state retains compressed history
   beyond the KV cap; cap-8 degradation (act recall 0.429) shows the cap
   still binds through full-attention layers, but total state size is
   cap + fixed recurrent state, and long-horizon (10k+ tick) behaviour
   was not stressed (episodes ≤ ~100 ticks; pivot episodes ~20 ticks).
6. **Single seed, fp16, fallback kernels**: `causal_conv1d` and
   flash-linear-attention are absent on the Colab image, so linear
   attention runs reference implementations (timings are pessimistic vs
   installed kernels). Hybrid-kernel backward is occasionally
   non-finite in fp16 — one intermediate run's head-only arm diverged to
   NaN (see GPU accounting); the final code guards non-finite
   loss/gradient batches (0 skipped in the final run, 640 steps).
7. **Pivot polling transcript is teacher-forced**: slots are scored with
   the scheduled transcript (matching streaming TF scoring). A deployed
   polling system grades its own earlier (possibly stale) emissions;
   its pivot accuracy would be no better than reported.
8. **Compute is batch-1 HF-path** on one L4 including Python overhead.

## GPU accounting & teardown

- Accounts checked first (the control host `colab-acct`, MacBook CLI
  cross-check): `YOUR_COLAB_ACCOUNT` 0 active assignments, balance **182.20 CU**;
  `YOUR_COLAB_ACCOUNT` 0 active, 386.50 CU. One named L4 session `continuous-slm-p23`
  on `YOUR_COLAB_ACCOUNT` only; the `YOUR_COLAB_ACCOUNT` account was never used for compute.
- A short probe session (same name, stopped after) verified
  `AutoModelForCausalLM` loading, stepping, and tokenisation before the
  benchmark code was finalised.
- The first full-run attempt lost its Jupyter-exec tunnel before
  executing (session idle while the client waited; ~5.5 CU of wall time,
  no results — transport failure, not a benchmark result). Execution was
  switched to SSH into the same session, which is stable. Three further
  full runs (19–26 min VM wall each): run 1 exposed a free-greedy
  feed bug in our evaluator (world-tick greedy tokens fed back as
  utterance inputs; fixed before run 2) and a dtype crash in LM-head
  scoring (fixed); run 2's head-only arm diverged to NaN in epoch 0
  (fp16 hybrid backward), spuriously firing the LoRA trigger — the
  finite-batch guard was added and run 3 (reported here) is the clean
  head-only run. Polling numbers reproduced deterministically across
  runs 1→3 (macro-F1 0.3293; pivot polling 62/110, 82/82), which is the
  run-to-run consistency check. Reported metrics are run 3 only.
- Final run VM wall time 1,166 s (training 323 s). Teardown: session
  stopped; `Active assignments: 0` verified **twice** on `YOUR_COLAB_ACCOUNT`
  (plus "No active sessions found on server"), balance **172.19 CU** —
  **Δ 10.01 CU** for the whole session (probe + dead-tunnel idle +
  micro-benchmark + 3 runs) at 2.73 CU/hr. MacBook cross-check at
  teardown: `YOUR_COLAB_ACCOUNT` showed 1 active assignment (386.50 → 376.75 CU)
  belonging to another worker's session started after our initial check;
  it was never exec'd into, stopped, or touched.

## Reproduce

```bash
python -m pytest   # 51 light CPU tests, no downloads

# Real run on a Colab L4 (scripts/colab_bootstrap2.py is the exec entrypoint;
# it also runs over SSH into a named session)
#   tar the repo → upload to /content/continuous-slm.tgz →
#   colab-acct YOUR_COLAB_ACCOUNT exec -s continuous-slm-p23 -f scripts/colab_bootstrap2.py
```

## Phase 2-3 verdict

The Phase 1 architecture carries over to the hybrid Qwen3.5-2B-Base
unchanged in kind: frozen trunk, one learned embedding per 10 Hz tick,
bounded state (now cap-on-full-attention + fixed recurrent state),
per-tick head — perfect on the Phase 1 task with no LoRA. In the
full-duplex setting the same step stream ingests world announcements
while generating: a mid-utterance fact change flips the model's
candidate distribution within ≤1 tick and the emitted continuation is
correct at both fact slots in 110/110 pivot slots (free greedy included),
while a fair supervised polling policy — format failure fixed — is
capped at 66/110 by poll staleness and achieves 62/110. Internally, the
new fact is linearly decodable from the residual stream at the announce
tick (probe 0.972; crossing latency 0); the text-trained SAE is
dimension-compatible and hookable at layer 12 but only weakly tracks the
pivot (best AUC 0.615 post-higher | 0.326 top-|Δ|), consistent with
off-distribution world-tick residuals. Stops here; no Phase 4 was run.
