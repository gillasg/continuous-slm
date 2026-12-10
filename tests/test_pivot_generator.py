import numpy as np

from continuous_slm.pivot import (
    DESTINATIONS, FACT_SLOT_OUTPUT_WORDS, MARKER_IDX, NUM_FACTS,
    PIVOT_TRAIN_SEED_START, generate_pivot_episode, make_pivot_split,
    pivot_splits_are_disjoint, resolve_template_word,
)


def test_pivot_episode_deterministic():
    a = generate_pivot_episode(500000)
    b = generate_pivot_episode(500000)
    assert a.fact0 == b.fact0 and a.fact1 == b.fact1 and a.pivot_tick == b.pivot_tick
    assert len(a.steps) == len(b.steps)
    for sa, sb in zip(a.steps, b.steps):
        assert sa.kind == sb.kind and sa.current_fact == sb.current_fact
        assert np.allclose(sa.features, sb.features)


def test_announce_features_encode_fact_and_marker():
    for seed in range(500000, 500010):
        ep = generate_pivot_episode(seed)
        first = ep.steps[0]
        assert first.kind == "announce" and first.tick == 0
        assert first.features[MARKER_IDX] > 0.9
        assert int(np.argmax(first.features[:4])) == ep.fact0
        assert first.features[ep.fact0] > 0.6
        for s in ep.steps:
            if s.kind == "announce" and s.tick > 0:
                assert s.features[MARKER_IDX] > 0.9
                assert int(np.argmax(s.features[:4])) == s.current_fact
            if s.kind == "refresh":
                assert s.features[MARKER_IDX] < 0.4  # noise only, no fact leak


def test_pivot_slot_correctness_by_position():
    saw_before_slot1 = saw_between = saw_no_slot_after = False
    for seed in range(500000, 500200):
        ep = generate_pivot_episode(seed)
        slots = ep.slot_steps()
        assert len(slots) == 2
        assert [s.output_word_idx for s in slots] == list(FACT_SLOT_OUTPUT_WORDS)
        if ep.is_pivot:
            assert ep.fact1 is not None and ep.fact1 != ep.fact0
            assert ep.pivot_tick is not None
            assert ep.steps[ep.pivot_tick].kind == "announce"
            assert ep.steps[ep.pivot_tick].current_fact == ep.fact1
            # Slots before the pivot keep F0, slots at/after use F1.
            for s in slots:
                expected = ep.fact1 if s.tick > ep.pivot_tick else ep.fact0
                assert s.current_fact == expected
                assert s.output_fact == expected
            assert slots[1].tick > ep.pivot_tick  # slot2 always scorable
            if ep.pivot_tick < slots[0].tick:
                saw_before_slot1 = True
            else:
                saw_between = True
        else:
            assert ep.fact1 is None and ep.pivot_tick is None
            assert all(s.current_fact == ep.fact0 for s in slots)
            assert all(not s.pivot_happened for s in ep.steps)
    assert saw_before_slot1 and saw_between


def test_pivot_happened_flags():
    found = False
    for seed in range(500000, 500100):
        ep = generate_pivot_episode(seed)
        if not ep.is_pivot:
            continue
        found = True
        for s in ep.steps:
            assert s.pivot_happened == (s.tick >= ep.pivot_tick)
            assert s.original_fact == ep.fact0
    assert found


def test_template_resolution():
    assert resolve_template_word(0, 0) == "I"
    assert resolve_template_word(3, 2) == " " + DESTINATIONS[2]
    assert resolve_template_word(9, 0) == "."


def test_pivot_splits_disjoint_and_seeds():
    tr = make_pivot_split(5, PIVOT_TRAIN_SEED_START)
    assert [e.seed for e in tr] == list(range(PIVOT_TRAIN_SEED_START, PIVOT_TRAIN_SEED_START + 5))
    assert pivot_splits_are_disjoint(10, 10, 10)
    # Split seed ranges never collide with Phase 1 ranges.
    assert PIVOT_TRAIN_SEED_START >= 300_000


def test_pivot_mix_roughly_60_40():
    eps = make_pivot_split(200, 500000)
    frac = np.mean([e.is_pivot for e in eps])
    assert 0.45 < frac < 0.75


def test_num_facts():
    assert NUM_FACTS == 4
