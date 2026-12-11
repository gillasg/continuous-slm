"""Unit tests for the Phase 5 demo runtimes (CPU only, no downloads).

The replay tests are torch-free and assert the tick ordering the demo is
supposed to show: probe crossing strictly before the emitted pivot, and the
pivot landing on the interruption's final tick (0 extra ticks).
"""

from __future__ import annotations

from pathlib import Path

import pytest

REPORTS = Path(__file__).resolve().parents[1] / "reports"
REPLAY = REPORTS / "replay-phase4-openended.json"
METRICS = REPORTS / "metrics-phase4-openended.json"

pytestmark = pytest.mark.skipif(not REPLAY.exists(), reason="phase4 replay export missing")


@pytest.fixture(scope="module")
def runtime():
    from continuous_slm.demo.timeline import ReplayRuntime
    return ReplayRuntime(REPLAY, METRICS)


def test_catalog_shape(runtime):
    cat = runtime.catalog()
    assert len(cat) == 26
    assert [c["id"] for c in cat] == list(range(26))
    cats = {c["category"] for c in cat}
    assert {"fact_update", "barge_in", "silent_monitor", "distractor"} <= cats
    for c in cat:
        assert c["ticks"] > 0
        assert c["events"][0]["role"] == "initial_request"


def test_probe_crosses_before_emission(runtime):
    """The demo's headline ordering: probe crossing < first post-event emission."""
    checked = 0
    for info in runtime.catalog():
        if not info["relevant_mid"]:
            continue
        tl = runtime.build(info["id"])
        meta = tl["meta"]
        cross = meta["probe_cross_tick"]
        first_post = meta["first_post_event_emission_tick"]
        assert cross is not None
        assert first_post is not None
        assert cross < first_post, (info["id"], cross, first_post)
        assert meta["probe_lead_ticks"] == first_post - cross
        checked += 1
    assert checked >= 15


def test_probe_threshold_matches_crossing(runtime):
    """Reading the curve at 0.5 reproduces the recorded crossing tick exactly."""
    for info in runtime.catalog():
        if not info["relevant_mid"]:
            continue
        tl = runtime.build(info["id"])
        frames = tl["frames"]
        cross = tl["meta"]["probe_cross_tick"]
        at = next(f for f in frames if f["tick"] == cross)
        before = next(f for f in frames if f["tick"] == cross - 1) if cross > 0 else None
        assert at["probe"] >= 0.5
        assert at["cross"] is True
        if before is not None:
            assert before["probe"] < 0.5
        # never crosses earlier than the recorded crossing
        earlier = [f for f in frames if f["tick"] < cross and f["probe"] >= 0.5]
        assert not earlier


def test_distractor_probe_stays_below_threshold(runtime):
    for info in runtime.catalog():
        if info["category"] != "distractor":
            continue
        tl = runtime.build(info["id"])
        assert tl["meta"]["probe_cross_tick"] is None
        assert max(f["probe"] for f in tl["frames"]) < 0.5


def test_pivot_lands_on_interruption_end_tick(runtime):
    """Sub-tick pivot: the first post-event emission is at the event's last tick."""
    for info in runtime.catalog():
        if not info["relevant_mid"]:
            continue
        tl = runtime.build(info["id"])
        meta = tl["meta"]
        mid = meta["mid_event"]
        assert meta["first_post_event_emission_tick"] == mid["end"]
        assert meta["pivot_latency_from_event_end_ticks"] == 0


def test_derived_leads_match_recorded(runtime):
    audit = runtime.lead_audit()
    recorded = audit["recorded_values"]
    assert recorded, "phase-4 recorded lead list missing"
    derived = audit["derived_values"]
    fact = [d for d in derived[: len(derived)]][:6]
    assert fact == recorded[:6], (fact, recorded[:6])
    assert derived[6:12] == recorded[8:14], (derived[6:12], recorded[8:14])


def test_frames_are_contiguous_ticks(runtime):
    tl = runtime.build(0)
    ticks = [f["tick"] for f in tl["frames"]]
    assert ticks == list(range(len(ticks)))


def test_generation_text_reassembles(runtime):
    """Concatenated gen-channel frames reproduce the recorded gen text."""
    tl = runtime.build(0)
    gen_a = "".join(f["out"] for f in tl["frames"]
                    if f["out"] and f["role"] == "gen_a")
    assert len(gen_a) > 40
    assert gen_a.strip()[:20] == tl["meta"]["gen_texts"]["gen_a"].strip()[:20]


# ---------------------------------------------------------------------------
# Live (torch) plumbing: event tokens interleave into the running generation
# ---------------------------------------------------------------------------
def test_live_runtime_pivots_on_event_end_tick():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from continuous_slm.demo.live import LiveRuntime

    rt = LiveRuntime(tiny=True, device="cpu")
    sess = rt.new_session(0)
    sess.start("Tell me about the weather in Tucson.")

    # feed the initial request (event chunks prefill in one forward and
    # frame out of the backlog one tick at a time)
    for _ in range(60):
        if not sess.event_queue and not sess.backlog:
            break
        sess.step()
    assert sess.event_queue == []
    gen_frames = [sess.step() for _ in range(6)]
    assert all(f["channel"] == "gen" for f in gen_frames)

    inject_tick = sess.inject("Conditions flipped in Tucson: rain at 16C now.")
    assert inject_tick >= 6
    n_event = len(sess.event_queue) + 1
    frames = [sess.step() for _ in range(n_event + 2)]
    event_frames = [f for f in frames if f["channel"] == "event"]
    assert event_frames, "typed fact never entered the stream"

    summary = sess.summary()
    assert summary["event_end_tick"] is not None
    assert summary["first_post_event_emission_tick"] == summary["event_end_tick"]
    assert summary["pivot_latency_from_event_end_ticks"] == 0
    assert summary["probe_cross_tick"] is not None
    assert summary["probe_cross_tick"] < summary["first_post_event_emission_tick"]
