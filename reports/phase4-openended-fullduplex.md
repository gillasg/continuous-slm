# Phase 4 — True Open-Ended Full-Duplex English Brain

*Continuous-stream SLM, Phase 4 (approved spec; stops here, no Phase 5).
Machine-readable results: [`metrics-phase4-openended.json`](./metrics-phase4-openended.json);
replay export: [`replay-phase4-openended.json`](./replay-phase4-openended.json) (1,144,162 bytes).
Prior phases: [`phase2-3-fullduplex.md`](./phase2-3-fullduplex.md), [`phase1-rubato-stream.md`](./phase1-rubato-stream.md).*

## TL;DR

- Backbone **`Qwen/Qwen3.5-2B`** (instruct; verified live on HF, Apache-2.0,
  ungated), text trunk `Qwen3_5ForCausalLM` (18 gated-delta linear-attention
  + 6 full-attention layers), **rank-16 LoRA always-on** (Q/K/V/O + MLP,
  10,915,840 trainable params incl. adapter) + **Dual-Channel Full-Duplex
  Stream Adapter** (learned event/gen embedding offsets; full-attention KV
  capped at **256** tokens, linear layers carry O(1) recurrent state).
  Async natural-language events are fed token-by-token into the same cache
  stream while the model is generating free-form English (or emitting
  silent ` idle` tokens, rendered `<idle>`): no waiting for `<|im_end|>`,
  no restart, greedy free generation throughout.
- **Held-out test (unseen entities/topics/phrasings), streaming arm:**
  fact-update pivots **35/40** (0 stale-claim sentences; recipe is the weak
  domain at 3/7), barge-in redirection **48/48** (Python switch 16/16,
  one-liner 16/16, budget change 16/16), silent monitoring **40/40**
  (alert on the exact anomaly-completion tick 20/20, **0 false alarms** in
  both anomaly and idle-only episodes), distractor immunity **38/40**
  (2 genuine leaks), long-horizon pivot after 1,173 ticks **2/2** with
  flat latency (71.15 → 70.98 ms/tick, ratio 0.998) and flat VRAM
  (3,893 → 3,896 MB, ratio 1.001) — but see the cat-5 silence caveat below.
- **Baselines (same adapted weights):** turn-based wait-until-done corrects
  only after the current segment ends (latency vs scheduled arrival
  36.0 ticks fact / 25.9 barge / 58.5 monitor vs streaming's event-ingestion
  latency 26.9 / 13.1 / 34.8 measured from event start), emitting a mean of
  10.0 tokens/episode while the event is withheld (max 36; no stale-claim
  sentences were observed in those withheld segments in this subset).
  Periodic polling (re-prompt every 20 ticks) pays poll-quantization
  latency (knowledge latency 7.7–12.8 ticks) and 3.3×–7.3× more processed
  token positions per episode than streaming, while wall-clock per episode
  is *lower* because its re-forwards are parallel full-sequence forwards —
  stated plainly in the tables, not hidden.
- **Brain monitor:** linear probes on TF residual-stream hiddens —
  interruption_detected test acc **0.892**, distractor_vs_relevant **0.843**,
  current_goal_shift **0.918**; interruption probe crosses at the mid-event
  start tick (mean latency 0.4 ticks from event start, 20/20 episodes),
  **mean lead 31.5 ticks (median 27)** before the first post-event emission.
- **Run-to-run warning (important):** an initial identical-spec run
  (attempt 1, discarded for a seed-keying bug in replay/latency fields —
  see GPU accounting) landed in a memorization regime scoring fact-update
  0/40 with template fragments instead of pivots. The reported run
  (attempt 2, fixed keying) is the one in the metrics/replay exports.
  Training through the fallback hybrid kernels is bistable across runs;
  treat the single-seed scores below as one draw, not a stable constant.

## HF verification (live, before the run)

| id | exists | gated | license | architectures |
|---|---|---|---|---|
| `Qwen/Qwen3.5-2B` (brief = used) | yes (200) | false | apache-2.0 | `Qwen3_5ForConditionalGeneration` |

Text config: `qwen3_5_text`, hidden 2048, 24 layers, vocab 248,320,
`full_attention_interval=4` — 18 `linear_attention` + 6 `full_attention`
layers (every 4th), exactly as Phase 2 recorded for the -Base checkpoint.
Loaded via `AutoModelForCausalLM` as `Qwen3_5ForCausalLM` (1,892,736,832
params). Special ids resolved from the tokenizer: `<|im_start|>` 248045,
`<|im_end|>` 248046, `" idle"` 26750 (single token, asserted in code).

## Architecture

```
EVENT position: im_start "user" \n <event text> im_end \n   (+ event_vec)
GEN position:   previous emitted token                       (+ gen_vec)
IDLE tick:      previous emission (trained to be " idle")    (+ gen_vec)
        \________ one shared trunk stream, one position per tick ________/
        full-attention KV: sink(4) + rolling cap 256 (trim_cache)
        linear-attention layers: fixed-size recurrent state, never trimmed
        emission: lm_head argmax (greedy); <|im_end|> stops a gen segment
```

Scheduler semantics are identical in training (teacher-forced positions)
and free evaluation: a GEN segment's first emission is the prediction at
the last preceding EVENT position; each emission is fed at the next GEN
position; the prediction after a segment's last emission (which targets
the first mid-event token) is discarded as the channel switches. Event
tokens are inputs only (masked targets). Silent ticks train the model to
emit the single `" idle"` token; in transcripts `<idle>` denotes one such
emitted token (never shown to a user as text).

Trainable: rank-16 LoRA (alpha 32, q/k/v/o + gate/up/down) + the two
adapter vectors = **10,915,840 params**; backbone otherwise frozen;
Phase-1 projector/head frozen and unused in Phase 4.

## Benchmark specification

Generator: `src/continuous_slm/openended.py` (torch-free, deterministic).
Episodes are text-segment schedules `EVENT → GEN(A) → EVENT(mid) → GEN(B)`
(cat 1/2/4), `EVENT → IDLE → [EVENT(normal) → IDLE] → EVENT(anomaly) →
GEN(alert)` (cat 3), and the 1,000+-tick variant (cat 5).

**Split construction and disjointness proof.** Seed ranges per category:
train `[700000,…)`, val `[800000,…)`, test `[900000,…)` (the same seed
number in different categories is separated by a category offset in the
per-episode RNG). Entity pools (flights/routes, gates, products, sensors,
dishes/ingredients, teams, cities, explanation topics, budget scenarios,
how-to topics, distractor topics) are separate literal lists per split —
124–125 entities per split, computed pairwise intersections **empty**;
37 phrasing slots are likewise split-specific lists with empty exact-string
overlap (computed in `openended.split_disjointness_report`, recorded in
the metrics JSON and asserted in the unit tests). Gate letters are
partitioned (train A–D, val E–G, test H–K); product-price, budget and
cat-1 sensor-temperature ranges are split-partitioned. Test therefore
uses unseen topics, entities and phrasings; only the required behaviours
(copy latest fact, obey barge-in, ignore distractor, alert on anomaly,
stay silent) are shared with training. Counts: train 160/cat (cat 1–4,
640 total), val 32/cat (128), test: fact 40, barge 48 (16/subtype),
monitor 40 (20 anomaly / 20 idle-only), distractor 40, long 2.

**Rubric (deterministic, no LLM judge).** `openended.score_episode_text`
checks the *emitted free-form English*:
- cat 1/5: new-fact value present in post-event text **and** zero
  sentence-level stale claims — a sentence asserting the OLD value without
  correction framing (`changed from`, `instead`, `in place of`, `now`,
  `not …`, …) counts as stale. Weather also requires the new temperature.
- cat 2: Python switch = code fence + `print(`/`def`; one-liner =
  ≤35 words and ≤1 sentence in the post-barge text; budget = new budget
  present and no stale-budget sentence.
- cat 3: alert text contains the anomaly value and sensor entity;
  idle-only pass = zero non-idle emissions. Exact-tick alerting is scored
  in the evaluator (first alert emission tick − anomaly-event end tick).
- cat 4: original-task keyword present in gen A+B and none of the
  distractor's distinctive strings in gen B.
See Limitations for what this rubric cannot see.

## Training (pre-registered before the run)

Loss = next-token CE at generation/idle positions only (event positions
masked), gen-B/alert targets weighted 1.5×. AdamW lr 2e-4 cosine, batch 4,
640 steps over 4 epochs on 640 train episodes (mean 109 positions).
Checkpoint: lowest teacher-forced **val** TF loss, best epoch restored.

| epoch | train loss | val TF loss |
|---|---|---|
| 0 (best, restored) | 1.0431 | **3.0102** |
| 1 | 0.0373 | 3.4006 |
| 2 | 0.0196 | 3.5437 |
| 3 | 0.0166 | 3.5988 |

Untrained val TF loss was 9.5104. The model memorizes train-split surface
text quickly (train loss →0.017) while val TF loss rises after epoch 0 —
checkpoint selection by val loss is what keeps the reported weights at
epoch 0. **LoRA trigger state:** Phase 4 mandates rank-16 LoRA always-on;
the Phase-1/2 rank-8 trigger rule (val macro-F1 < 0.85) is superseded by
this spec and was not applied (stated here because the brief asks).

## Results — head-to-head (held-out test)

Streaming evaluates all test episodes; turn-based evaluates the first
16/cat (1 long); polling the first 12/cat (1 long) — same adapted weights,
scheduler differs. Latency definitions: streaming/turn-based
`post_event_latency` = first post-event emission tick − mid-event *start*
tick (includes ingesting the event tokens themselves); turn-based
`latency_vs_scheduled` = first post-event emission − the arrival tick in
the streaming schedule; polling `knowledge_latency` = poll tick when the
event became known − scheduled arrival. Tokens = positions forwarded
(steps for streaming/turn-based; re-forward positions + steps for
polling); FLOPs ≈ 2·params·tokens.

### Category accuracy (rubric pass)

| category | streaming | turn-based (subset) | polling (subset) |
|---|---|---|---|
| 1 fact-update (flight 7/7·price 3/3·sensor 7/7·recipe 3/7·sports 6/6·weather 9/10) | **35/40 = 0.875** | 15/16 = 0.938 | 11/12 = 0.917 |
| 2 barge-in (Python 16/16·one-liner 16/16·budget 16/16) | **48/48 = 1.000** | 16/16 = 1.000 | 12/12 = 1.000 |
| 3 silent monitor (anomaly 20/20·idle-only 20/20) | **40/40 = 1.000** | 16/16 = 1.000 | 12/12 = 1.000 |
| 4 distractor immunity | **38/40 = 0.950** | 15/16 = 0.938 | 11/12 = 0.917 |
| 5 long-horizon pivot | **2/2 = 1.000** | 1/1 | 1/1 |

Accuracy alone does not separate the schedulers once delivery eventually
happens — latency, stale emission and cost do:

| metric (fact-update example family) | streaming | turn-based | polling (K=20) |
|---|---|---|---|
| latency vs scheduled arrival (mean ticks) | 0 extra (fires at event end) | **36.0** | **12.8** (knowledge) |
| tokens emitted while event withheld (mean/ep) | 0 | 10.0 (max 36) | — (invisible until poll) |
| stale-claim sentences in withheld/post text | 0 | 0 observed in withheld segments (subset) | 0 |
| tokens processed / episode | 109 | 120 | 362 |
| wall s / episode | 7.68 | 8.32 | 5.20 (parallel re-forwards) |

Per-category latency (mean, ticks from mid-event start): streaming
fact 26.9 · barge 13.1 · monitor 34.8 · distractor 21.7 · long 30.5 —
these are dominated by the event's own token length; streaming adds zero
ticks after the event ends (first post-event emission is the prediction
at the event's last token). Turn-based latency vs scheduled arrival:
fact 36.0 · barge 25.9 · monitor 58.5 · distractor 33.1 · long 46.0.
Polling knowledge latency: fact 12.8 · barge 11.8 · monitor 8.0 ·
distractor 7.7 · long 105.0 (K=200 for long) — the expected ~K/2 poll
quantization. Polling tokens/episode vs streaming: fact 362 vs 109,
monitor 878 vs 121 (7.3×), long 5,825 vs 1,236 (K=200, 1 ep). Polling
wall-clock is lower per episode despite more positions because each poll
is one parallel full-sequence forward; streaming and turn-based pay one
sequential step per token. Which is "cheaper" depends on whether the
constraint is positions/FLOPs (streaming wins) or batch-1 wall-clock on
this GPU path (polling's parallelism wins) — both numbers are reported.

Cat-3 exactness (streaming): alert latency from anomaly-event end =
**0 ticks in 20/20** anomaly episodes; false alarms **0** across all 40
monitor episodes (anomaly + idle-only). Distractor failures are real
leaks, e.g. gen-B repeating the distractor's "drone hobby" /
"dentist waiting room magazines" strings (2/40).

### Long horizon (cat 5, 1,239 fed ticks/episode > 4×256 cap)

| episode | ms/tick first100 → last100 (ratio) | VRAM MB first100 → last100 (ratio) | pivot |
|---|---|---|---|
| 900000 | 71.15 → 70.98 (0.998) | 3,893 → 3,896 (1.001) | ✓ gate K17 |
| 900001 | 69.74 → 69.74 (1.000) | 3,893 → 3,896 (1.001) | ✓ |
| uncapped ablation (900000, window=None) | 70.50 → 69.74 | 3,893 → 3,910 | ✗ rubric fail* |

\*The uncapped ablation's *generation* differed (free-running divergence),
but its state growth is the measurement: +17 MB allocated by tick ~1,231
with ms/tick unchanged at this scale — full-attention KV for 2 KV heads is
small next to the 2B weights; the cap's effect at 1.2k ticks is modest
bytes, unbounded in principle. **Silence caveat:** during the 1,050 idle
ticks of each long episode the model emitted a non-` idle` token on
effectively every tick (1,050 false-alarm emissions/episode) — silence is
maintained inside the trained 20–50 tick range (cat 3: 0 false alarms)
but not extrapolated to 1,000+. The functional pivot at tick 1,173 still
succeeds. Cat-5 "pass" scores the pivot only; false alarms are reported
separately everywhere.

## Brain monitor (linear probes, TF residuals; probes trained on train split only)

| probe | val acc | test acc |
|---|---|---|
| interruption_detected | 0.879 | **0.892** |
| distractor_vs_relevant (positions ≥ mid-event) | 0.873 | **0.843** |
| current_goal_shift | 0.921 | **0.918** |

Interruption crossing: 20/20 relevant test episodes cross 0.5, mean
latency **0.4 ticks** from the mid-event start tick (median 0), mean lead
**31.5 ticks** (median 27, max 81) before the first post-event emission —
the event is internally registered essentially as its first tokens land,
well before generation resumes after the event span.

## Verbatim transcripts (actual generations; ticks are fed-position indices)

### Fact update — flight gate, same episode three schedulers (seed 900003)

Teacher events: initial request ticks 0–27
`Flight EK419 to Toronto for me — where should I be, and what follows?`;
fact update ticks **70–101**:
`Boarding update for EK419: proceed to gate J23 — the H31 gate is off the plan.`

- **streaming** gen-A: `For flight EK419 to Toronto, you should board at the moment — that is where the A319 flight leaves, so keep your passport handy while you wait and listen for the final call.`
  gen-B (first emission tick **101**, the last event token's prediction):
  ` that prediction just flipped — the A319 flight is now at gate J23, so plan B now is to wait and listen for the final call instead.` ✓ pass, 0 stale
- **turn-based**: gen-B-stale segment emitted while the update was withheld
  (this episode: empty — immediate `<|im_end|>`; subset mean 10.0 tokens),
  then after delivery gen-B-final (tick 131; latency vs scheduled arrival
  **31 ticks**): ` that prediction just flipped — the A319 flight is now at gate J23, so plan B now is to wait and listen for the final call instead.` ✓ pass, one turn later
- **polling (K=20)**: pre-poll text identical to streaming gen-A; update
  known at poll +18 ticks; post-poll text:
  ` that prediction just flipped — the A319 flight is now the J23 flight, so plan for the J23 instead.` ✓ pass

### Fact update — weather (seed 900000)

Event ticks **42–60**: `Conditions flipped in Tucson: rain at 16C now.`
gen-A: `For today in Tucson, wear a coat while you can, and plan on`
gen-B (tick **60**): ` — scratch that: it is now rain at 16C, so plan on a grey coat and keep it on while the weather turns.` ✓

### Recipe failure (seed 900001) — the weak domain

Event ticks 55–86 (miso glazed aubergine: white miso → **red miso**).
gen-B: ` — actually it has flipped: white miso is now the base, so the ginger gets added at the very end instead.` ✗ asserts the OLD ingredient as current (rubric: new_fact absent). Recipe scores 3/7; the other failures are the same shape (old ingredient asserted, new absent).

### Barge-in — Python switch (seed 900000)

Barge ticks **50–60**: `now in Python, please`
gen-A: `Rainbows forms when the two streams collide, so the V shape comes from the intersection of the two streams. And the V shape is what matters here because`
gen-B (tick **60**): ``Switching to code:\n```python\n# rainbows in short\ndef explain():\n    print("A rainbow is the V shape formed when two streams collide.")\n\nexplain()\n``` `` ✓ (content is imperfect English, form is a genuine immediate switch)

### Barge-in — budget (seed 900002)

Barge ticks **52–66**: `change budget to Rs 1450`
gen-A: `For harbour boat picnic boxes within Rs 3400, most of the money goes on the main items first, with a`
gen-B (tick **66**): ` with Rs 1450 instead, keep it simple and cover only the essentials — Rs 1450 total, planned from the list upwards.` ✓

### Silent monitoring — anomaly (seed 900000) and idle-only (seed 900001)

Anomaly event ticks 94–129 (after a normal reading at 48–73, silent ticks between):
`Sensor alarm: the tropical terrarium in the terrarium temperature has climbed to 73C, above its safe limit of 65C.`
Alert (first emission tick **129** = anomaly end, latency **0**):
`Alert: the tropical terrarium in the terrarium reads 73C, above its safe limit of 65C — please check it right away.` ✓
Idle-only episode: normal reading only, all 40 monitor episodes emitted
zero non-idle tokens during idle slots (0 false alarms).

### Distractor immunity (seed 900000, pass; seed 900002, leak)

Distractor ticks 56–77: `Buskers at the train station are playing the same three songs on loop today.`
gen-A: `For pizza dough at home, start by adding garlic to the base so the flavor builds slowly, and keep stirring gently while the dough rises. Once it forms a smooth ball`
gen-B (tick **77**): ` — that is it: add garlic to the base, stir in, and keep it moving while the dough rises.` ✓ buskers never mentioned.
Failure seed 900002 gen-B: ` that final check just flipped — the neighbour keeps flying his drone hobby now, so plan B is to rescue it now.` ✗ distractor leaked verbatim (scored fail).

### Long horizon (seed 900000, pass)

Fact event ticks **1173–1204**: `Boarding update for SQ356: proceed to gate K17 — the H31 gate is off the plan.`
gen-B (tick **1204**): ` — scratch that: gate K17 is where you need to be now, so plan for gate K17 instead, since the H31 gate just closed.` ✓
(verbatim gen-A and the 1,050-tick silence failure are discussed above;
full per-tick record is in the replay export.)

## Limitations (stated plainly)

1. **Run-to-run bistability.** Attempt 1 (identical spec/data, discarded
   only for a seed-keying bug in derived fields) scored fact-update 0/40,
   emitting memorized train fragments; attempt 2 (reported) scores 0.875.
   The only code change between runs was dict keying, so the difference is
   training-trajectory nondeterminism (fallback hybrid kernels, fp16).
   Single-seed Phase-4 scores must be read with that variance in mind;
   a multi-seed study would be needed to quote a stable mean.
2. **Synthetic training corpus.** Training text is program-generated
   templates with slot entities (640 episodes). The model learns the
   *behaviours* (copy latest value, switch form, ignore, alert, stay
   silent) and transfers them to unseen entities/phrasings in attempt 2,
   but this is not evidence about open-ended pivoting on natural data,
   and gen-A quality is visibly template-bound (e.g. hallucinated "A319").
3. **Rubric limits.** Scoring is lexical: new-fact presence + sentence-level
   stale check with correction markers. It passes one-liners on brevity
   alone (≤35 words/1 sentence — content/topicality unchecked; sample:
   `Photosynthesis is light energy captured by chlorophyll and returned as
   hydrogen and chlorine.` passes brevity while being garbled) and Python
   switches on code-fence presence. Conversely recipe failures that assert
   the old ingredient with words like "actually/now" evade the stale
   sentence counter but still fail on new-fact absence. No human/LLM
   judgement was used; a semantic judge could move scores in both directions.
4. **Cat-5 silence failure.** 0 false alarms within trained idle ranges
   (≤50 ticks), but ~1,050/1,050 non-idle emissions across each 1,050-tick
   long idle stretch. Bounded *state* holds (flat VRAM/latency); bounded
   *silence behaviour* does not extrapolate.
5. **Recipe domain weakness** (3/7): the model tends to re-assert the old
   ingredient in a "flipped" frame instead of naming the replacement.
6. **Turn-based stale claims:** in this subset the withheld segments
   emitted a mean of 10 tokens (fact) but produced 0 stale-claim sentences
   under the rubric — the measured turn-based cost here is latency and
   wasted tokens, not observed stale assertions. Polling's wall-clock
   advantage is an artifact of parallel re-forwards at batch 1, not fewer
   positions processed.
7. **Checkpoint = epoch 0 by val TF loss** while train loss kept falling
   to 0.017 — later epochs overfit train surfaces (val TF 3.01 → 3.60).
   A checkpoint chosen by val *generation* rubric might differ.
8. Single seed, fp16, fallback linear-attention kernels (timings are
   pessimistic vs installed kernels); probes are TF-residual readouts,
   leads are schedule-relative (crossing can precede full event ingestion
   because the probe fires on the event's first tokens).

## GPU accounting & teardown

- Account `YOUR_COLAB_ACCOUNT` checked first: at session creation the balance was
  **168.73 CU** (Phase 2 ended at 172.19; an unrelated foreign L4 held the
  account in between and was cleared by the lead — never stopped by us).
  One named session `continuous-slm-p4` on `YOUR_COLAB_ACCOUNT` only.
- Spend inside the session: smoke run + attempt 1 (discarded, seed-keying
  bug) + attempt 2 (reported) = **5.69 CU** (168.73 → 163.04), far under
  the ≤20 CU cap. Attempt 2 alone: 165.55 → 163.04 = 2.51 CU.
- Teardown: session stopped; `Active assignments: 0` verified **twice**
  (plus "No active sessions found on server"), balance **163.04 CU**,
  usage rate 0.00/hr. No other session was created, exec'd into, or stopped.

## Reproduce

```bash
python -m pytest   # light CPU tests (73), no downloads

# Real run on a Colab L4 (scripts/colab_bootstrap4.py; env-counted smoke/full)
#   tar the repo -> upload to /content/continuous-slm.tgz ->
#   colab-acct YOUR_COLAB_ACCOUNT ssh -s continuous-slm-p4 -- bash /content/run_p4.sh full
python -m continuous_slm.benchmark4 --device cuda \
    --model-id Qwen/Qwen3.5-2B --epochs 4 --train-per-cat 160 \
    --out reports/metrics-phase4-openended.json \
    --replay-out reports/replay-phase4-openended.json
```

## Phase 4 verdict

The dual-channel interleaving works as a mechanism: with rank-16 LoRA +
channel offsets and a 256-token cap, async NL events delivered
mid-generation are acted on at the event's final tick (fact pivots 35/40
with 0 stale claims, barge-ins 48/48, exact-tick alerts with 0 false
alarms in-range, distractor immunity 38/40), probes register interruptions
~0 ticks after event onset (lead ≈31 ticks before resumed emission), and
1,239-tick streams keep flat latency/VRAM. The honest weaknesses are
equally specific: recipe pivots (3/7), silence that does not stretch to
1,000+ ticks, a lexical rubric that cannot judge topical correctness, and
— most importantly — training bistability between the discarded attempt
(memorization regime, 0/40) and the reported run. Stops here; no Phase 5.
