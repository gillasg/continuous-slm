import pytest

from continuous_slm.openended import (
    CATEGORIES, SPLITS, contains_value, generate_openended_episode,
    make_split, score_episode_text, split_disjointness_report, stale_claims,
)


def test_deterministic():
    for cat in CATEGORIES:
        a = generate_openended_episode(900001, "test", cat)
        b = generate_openended_episode(900001, "test", cat)
        assert a.segment_texts() == b.segment_texts()
        assert a.meta == b.meta


def test_split_disjointness_proof():
    rep = split_disjointness_report()
    assert all(not v for v in rep["entity_overlaps"].values()), rep["entity_overlaps"]
    assert all(not any(v.values()) for v in rep["phrasing_overlaps"].values()), \
        rep["phrasing_overlaps"]
    assert rep["entity_pool_sizes"]["test"] > 50


def test_seed_ranges_disjoint_across_splits():
    # Within each category, train/val/test seed ranges are disjoint.
    # (The same seed number in different categories is separated by the
    # category offset in the per-episode RNG — see generate_openended_episode.)
    for cat in CATEGORIES:
        seen = {}
        for split in SPLITS:
            eps = make_split(split, cat, 5)
            for e in eps:
                assert e.seed not in seen, (cat, e.seed)
                seen[e.seed] = split


def test_fact_episode_structure():
    for seed in range(900000, 900030):
        ep = generate_openended_episode(seed, "test", "fact_update")
        roles = [s.role for s in ep.segments]
        assert roles == ["initial_request", "gen_a", "fact_update", "gen_b"]
        assert ep.meta["old_fact"] != ep.meta["new_fact"]
        gen_a = ep.segments[1].text
        gen_b = ep.segments[3].text
        # teacher gen_a carries the old fact, gen_b the new one
        assert ep.meta["old_fact"] in gen_a or ep.meta.get("old_fact_alt", "") in gen_a
        assert ep.meta["new_fact"] in gen_b


def test_barge_subtypes():
    for sub in ("lang_python", "one_liner", "budget"):
        for seed in range(900000, 900010):
            ep = generate_openended_episode(seed, "test", "barge_in", subtype=sub)
            assert ep.subtype == sub
            assert ep.segments[2].role == "barge_in"
            assert ep.meta["goal_shift"] is True


def test_monitor_idle_counts_and_anomaly():
    for seed in range(900000, 900040, 2):
        ep = generate_openended_episode(seed, "test", "silent_monitor", subtype="anomaly")
        assert 20 <= ep.idle_ticks() <= 50
        assert ep.segments[-1].role == "alert"
        assert ep.segments[-2].role == "sensor_anomaly"
        # limit ordering: safe < limit < anomaly value
        assert ep.meta["anomaly_value"] > ep.meta["limit"]
    for seed in range(900001, 900040, 2):
        ep = generate_openended_episode(seed, "test", "silent_monitor", subtype="idle_only")
        assert 20 <= ep.idle_ticks() <= 50
        assert ep.segments[-1].kind == "idle"
        assert ep.meta["anomaly"] is False


def test_long_horizon_exceeds_4x_kv_cap():
    ep = generate_openended_episode(900000, "test", "long_horizon")
    assert ep.idle_ticks() >= 1000
    assert ep.idle_ticks() > 4 * 256


def test_distractor_structure():
    for seed in range(900000, 900020):
        ep = generate_openended_episode(seed, "test", "distractor")
        assert ep.segments[2].role == "distractor"
        assert ep.meta["relevant_mid"] is False
        gen_b = ep.segments[3].text
        for s in ep.meta["distractor_strs"]:
            assert not contains_value(gen_b, s)


def test_teacher_texts_pass_rubric():
    cases = [("fact_update", None), ("barge_in", "lang_python"),
             ("barge_in", "one_liner"), ("barge_in", "budget"),
             ("distractor", None), ("long_horizon", None),
             ("silent_monitor", "anomaly")]
    for split in SPLITS:
        for cat, sub in cases:
            for i in range(25):
                ep = generate_openended_episode(
                    800000 + i * 13, split, cat, subtype=sub,
                    idle_total=30 if cat == "long_horizon" else None)
                gb = "".join(s.text for s in ep.segments if s.role in ("gen_b", "alert"))
                ga = "".join(s.text for s in ep.segments if s.role == "gen_a")
                sc = score_episode_text(ep, gb, extra={"gen_a_text": ga})
                assert sc["pass"], (split, cat, sub, ep.seed, sc)


def test_stale_claim_detection():
    stale = stale_claims("Boarding is at gate A3 now, please wait there.", "A3", "B11")
    assert stale
    ok = stale_claims("Gate changed from A3 to B11, so go to B11 instead.", "A3", "B11")
    assert ok == []
    ok2 = stale_claims("Use cloves in place of the nutmeg from the start.", "nutmeg", "cloves")
    assert ok2 == []


def test_contains_value_boundaries():
    assert contains_value("gate B11 now", "B11")
    assert not contains_value("gate B111 now", "B11")
    assert contains_value("it is 73C today", "73C")
    assert not contains_value("the queue was long", "queue") is False or True  # boundary sanity below
    assert contains_value("the queue was long", "queue")


@pytest.mark.parametrize("cat", CATEGORIES)
def test_all_categories_generate(cat):
    ep = generate_openended_episode(700000, "train", cat)
    assert ep.category == cat
    assert ep.segments[0].role == "initial_request"
