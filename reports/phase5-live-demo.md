# Phase 5 — Live Full-Duplex Demo (Part A)

*Scope note: this is **Part A only** (the live WebSocket demo). Part B — the
recipe fact-update fix and the long-horizon silence fix — was deferred by
direction and is not in this report; the numbers below are unchanged from
Phase 4 where they are quoted.*

Machine-readable results: [`metrics-phase5-demo.json`](./metrics-phase5-demo.json).
QA artefacts: [`phase5-demo-qa/`](./phase5-demo-qa/) (6 QA screenshots + 1 service capture, `qa-results.json`).

**Running now:** `http://127.0.0.1:8770/` (Linux VPS, Tailscale),
systemd user unit `continuous-slm-demo.service`, `enabled`, bound `0.0.0.0:8770`.

---

## TL;DR

- A real, working browser demo: one page, no build step, no CDN, served by a
  small FastAPI/WebSocket server, streaming one frame per tick with a live
  interruption-probe meter, an event log with tick numbers, a latency readout
  and a permanent research-demo caveat banner.
- **Honest headline:** the Phase-4 trained artefacts (LoRA adapter, channel
  vectors, probe weights) were never persisted — the Colab VM was ephemeral.
  The demo therefore ships **two runtimes**:
  - `replay` (default, what is running): plays the recorded Phase-4 stream —
    every emitted token, tick number, event span and **probe crossing tick is
    the recorded one**; only the probe *score curve between ticks* is
    interpolated;
  - `live`: real full-duplex inference that accepts typed facts/barge-ins
    mid-generation, implemented and unit-tested end-to-end on a random-weight
    CPU trunk, and ready for real English the moment a checkpoint exists.
    `benchmark4 --save-dir` now persists that checkpoint (it did not before).
- Headless Playwright QA: **22/22 assertions pass**, including the tick
  ordering the brief asks for — in replay mode for barge-in seed 900000 the
  probe crosses at **tick 50** and the pivot is emitted at **tick 60**
  (lead **10 ticks**, matching the recorded Phase-4 lead exactly), with
  **0 extra ticks** after the interruption's last token; in live mode a typed
  fact is streamed into the running generation, the probe crosses at **95**
  and the pivot is emitted at **143**, the event's last tick (**0 extra
  ticks**, lead **48**).
- Lead audit: the demo's derived per-episode leads **exactly equal** the
  recorded Phase-4 leads for fact-update (`18,31,27,31,28,28`) and barge-in
  (`10,13,14,10,16,14`) episodes; monitor episodes differ by a few ticks
  (`81,74,77` vs recorded `79,69,77,81`) because the replay export contains 3
  of the 4 probe-bundle anomaly episodes.
- Zero GPU: Linux CPU only, no L4 taken (YOUR_COLAB_ACCOUNT and YOUR_COLAB_ACCOUNT were busy
  with other projects), **CU delta 0.00**.

## What a human can actually do with it

| # | interaction | how |
|---|---|---|
| 1 | watch facts/events stream into the model **while it is generating** | pick an episode, press play; event tokens arrive in the “interruption stream” panel token-by-token at their recorded ticks and the assistant keeps generating until the event lands |
| 2 | **barge in mid-sentence** | playback pauses exactly one tick before the interruption (“pause at interruption” is on by default); pressing **⚡ deliver interruption** streams it in |
| 3 | watch it pivot in **under 1 tick** | at the interruption's last token the assistant switches to the post-event segment, and the red banner states `PIVOT @ tick 60 · 0 ticks after the interruption finished` |
| 4 | watch the **live probe meter** fire first | the meter (0–1, threshold 0.5 marked) rises at the crossing tick, logs `crossed at tick 50`, and the lead readout shows how far ahead of the visible emission it fired |
| 5 | read the tick-level evidence | the event log lists every tick: `tick · channel · role · in → out · probe`, with the crossing row tinted violet and the pivot row tinted red |
| 6 | in live mode: **type your own** fact | type in the box, press inject; the text is framed and fed token-by-token into the same cache stream |

Controls: play / pause / step +1 / speed 0.5×–4× / deliver-interruption /
episode picker (26 recorded episodes, each labelled by category, subtype,
seed and rubric pass/fail).

## UI map

```
incoming request        event channel, tick fed          interruption probe     0.00–1.00 gauge
assistant               generation channel (gen_a→gen_b)  crossed at tick · lead before pivot
pivot flash             "0 ticks after …"                 threshold 0.50 line + 110-tick sparkline
interruption stream     event channel, same cache        pivot & latency        pivot latency,
controls                                                 first post-event tick, tick ms, progress
stream-facts box                                         event log              tick-gated rows
caveat banner           single seed, 3/7 recipes, silence drift past horizon, rubric limits
```

Screenshots (headless Chromium, 1560×1000):

- [`01-replay-loaded.png`](./phase5-demo-qa/01-replay-loaded.png) — catalogue + caveat
- [`02-mid-generation-awaiting-barge.png`](./phase5-demo-qa/02-mid-generation-awaiting-barge.png) — paused at tick 49 with the model mid-sentence
- [`03-probe-crossing.png`](./phase5-demo-qa/03-probe-crossing.png) — meter crosses at tick 50, generation still running
- [`04-pivot.png`](./phase5-demo-qa/04-pivot.png) — pivot at tick 60, lead 10 ticks, 0-tick latency
- [`05-live-loaded.png`](./phase5-demo-qa/05-live-loaded.png) — live runtime
- [`06-live-typed-pivot.png`](./phase5-demo-qa/06-live-typed-pivot.png) — typed fact injected, pivot at the event's last tick
- [`07-systemd-service.png`](./phase5-demo-qa/07-systemd-service.png) — the same flow against the systemd-served instance on port 8770 (separate capture, not part of the QA script's own 6)

## What is real vs reconstructed

| element | replay mode (shipped) | live mode |
|---|---|---|
| emitted tokens | **recorded** Phase-4 output (`replay-phase4-openended.json`, 26 episodes) | model output |
| tick numbers / event spans | **recorded** | live |
| probe crossing tick | **recorded** per-episode crossing (`metrics-phase4-openended.json`) | computed each tick from the saved probe |
| probe score curve between ticks | interpolated (weights were not persisted) | real logreg output |
| pivot latency | **recorded** (0 ticks for all 19 relevant episodes) | measured |
| latency readout | server frame time + recorded tick cost | per-tick wall ms |

This is stated in the UI: the probe badge reads
`recorded-crossing/interpolated-curve` in replay mode and
`live-probe-logreg (checkpoint)` in live mode, and the footer repeats it.

**Why the weights are missing.** The Phase-4 report records that the run
finished on a Colab L4 session which was then stopped; nothing was written
back except metrics and the replay export. That is a reproducibility gap in
Phase 4, not a property of the demo. Two things changed here:

1. `continuous_slm.demo.live` is a complete live implementation (initial
   request framing → free generation → typed event tokens fed into the same
   KV cache → pivot at the event's last tick → live probe per tick).
2. `benchmark4 --save-dir reports/ckpt-phase4` now writes `adapter/`
   (PEFT LoRA), `adapter_vecs.pt` (event/gen offsets) and
   `probe_interruption.pt` (probe weights + normalisation), so the next GPU
   run makes `python -m continuous_slm.demo --live --ckpt …` show real
   English instead of the recorded stream.

## QA — the tick-ordering proof

`scripts/qa_demo_playwright.py` starts both servers itself, drives Chromium
headlessly, and asserts on `window.__demo` state (frames, markers) and the
rendered DOM — not pixels. Full output:
[`phase5-demo-qa/qa-results.json`](./phase5-demo-qa/qa-results.json).

Replay run (episode 6 = barge-in Python switch, seed 900000):

| assertion | measured |
|---|---|
| playback pauses exactly at the interruption start | cursor 50 == arrival 50 |
| probe crossing recorded | tick 50 |
| first post-event emission recorded | tick 60 |
| **probe crosses before the emitted pivot** | **50 < 60** (lead 10) |
| lead equals the recorded Phase-4 lead | 10 vs 10 |
| **pivot lands on the interruption's last tick** | **60 == 60** |
| extra ticks after the interruption ends | **0** |
| probe ≥ 0.5 at crossing / < 0.5 one tick earlier | 0.5738 / 0.1299 |
| no earlier spurious crossing | none |
| pivot frame carries a token and switched to `gen_b` | `Switch`, role `gen_b` |
| event log populated per tick | 66 rows |

Live run (`--tiny`, typed injection, random-weight CPU trunk):

| assertion | measured |
|---|---|
| typed fact streams into the event channel | 143 event ticks |
| pivot recorded / lands on the event's last tick | 143 == 143 |
| extra ticks after the event ends | 0 |
| probe crossed before the pivot | 95 < 143 (lead 48) |
| generation resumed after the pivot | 3 `gen_b` ticks |

The live run uses the random-weight test trunk (`--tiny`), so the text is
meaningless (`Â`, char-level tokenizer) and the probe is a stub that rises
when a non-framing event is active. That run proves the *plumbing* — event
tokens genuinely interleaved into the running generation, pivot on the
event's final tick, probe before the emission — not language quality. The
replay run is the one that shows real Phase-4 text.

## Probe: recorded numbers and the lead audit

Phase-4 test probe accuracy 0.892 (interruption_detected), recorded mean lead
31.5 ticks / median 27. The demo reproduces the crossing tick per episode as
`first_post_event_emission_tick − recorded_lead` and starts from the first
event the Phase-4 probe labels as `mid_start` (fact/barge/distractor event, or
the first sensor reading in monitor episodes).

Derived vs recorded leads (`metrics-phase5-demo.json → lead_audit`):

| category | derived (demo) | recorded (Phase-4 probe run) | match |
|---|---|---|---|
| fact-update (6 of 8 episodes) | 18, 31, 27, 31, 28, 28 | 18, 31, 27, 31, 28, 28, … | exact |
| barge-in (6 of 8) | 10, 13, 14, 10, 16, 14 | 10, 13, 14, 10, 16, 14, … | exact |
| silent monitor (3 of 4 anomalies) | 81, 74, 77 | 79, 69, 77, 81 | within a few ticks |

The monitor difference is an artefact of the replay export containing 6
episodes per category while the probe bundle used 8, so episode order does
not line up; the crossing definition is the same one `phase4.probe_labels`
uses.

**Long-horizon episodes:** Phase 4 excluded cat 5 from the probe bundles, so
the demo flags those crossings `probe_cross_recorded=false` and anchors them
at the interruption itself (rule-derived), rather than inventing a probe
reading.

## Server and service

```
python -m continuous_slm.demo --host 0.0.0.0 --port 8770            # replay
python -m continuous_slm.demo --live --ckpt reports/ckpt-phase4 \
       --model-id Qwen/Qwen3.5-2B --device cuda --dtype float16      # real model
python -m continuous_slm.demo --tiny --port 8772                     # QA trunk
```

`GET /health`, `GET /api/catalog`, `GET /api/episode/{id}` (playable
timeline JSON), `WS /ws` (frames + controls). Replay mode needs only
`fastapi`, `uvicorn`, `websockets` — no torch, so the demo host stays light;
torch is imported lazily by live mode only.

systemd (unit file in the repo, installer included):

```bash
bash scripts/install-demo-service.sh 8770
systemctl --user status continuous-slm-demo.service
```

The unit runs with `Restart=on-failure`, `NoNewPrivileges`, `PrivateTmp`,
`OMP_NUM_THREADS=1`; linger is enabled so it survives logout. Health check
after install: `{"ok":true,"mode":"replay","episodes":26}`.

## Reproduce

```bash
python -m pytest tests/test_demo_timeline.py     # 9 tests, CPU, no downloads
python scripts/qa_demo_playwright.py             # 22 assertions + screenshots
python scripts/build_demo_metrics.py             # reports/metrics-phase5-demo.json
```

Environment used on the Linux host: Python 3.12 venv with
`fastapi 0.167`, `uvicorn 0.56`, `websockets 17.4`, `torch 2.15.0+cpu`,
`transformers 5.27`, `playwright` + Chromium headless shell.

## Limitations (stated plainly)

1. **Not live model inference in the shipped configuration.** The demo plays
   the recorded Phase-4 stream because the trained weights were not saved.
   Live inference exists, is tested, and switches on with a checkpoint; until
   the next GPU run writes one, “type any fact and watch the model react” is
   not available on this host.
2. **Interpolated probe curve.** Crossing ticks are recorded; the shape
   between ticks is drawn, not measured. A viewer should read the crossing
   tick, not the curve.
3. **Replay “deliver interruption” is a seek.** Pressing it moves the playhead
   to the recorded interruption tick; it cannot re-run the model on a
   different input.
4. **Coverage.** Only the 26 exported held-out test episodes are playable, and
   the known weak slices are visible on purpose (recipe pivots, silence drift
   in the long episodes). Nothing here re-scores Phase 4.
5. **Headless QA is Chromium-only** at 1560×1000; no mobile/small-viewport
   pass was run.
6. **Single viewer by design.** Each WebSocket owns its own playback session;
   there is no auth, rate limiting or multi-user isolation — it is a
   loopback/Tailscale research demo, not a service.
