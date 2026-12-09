import numpy as np

from continuous_slm.generator import (
    ACT, ALERT, DEFAULT_WINDOW, FEATURE_DIM, IDLE, TEST_SEED_START,
    TRAIN_SEED_START, VAL_SEED_START, generate_episode, labels_from_features,
    labels_from_masks, make_split, seed_range, splits_are_disjoint,
)


def test_deterministic_same_seed():
    a = generate_episode(123)
    b = generate_episode(123)
    assert np.array_equal(a.features, b.features)
    assert np.array_equal(a.labels, b.labels)
    assert a.events == b.events


def test_shapes_and_ranges():
    for seed in (0, 1, 7, 42, 999):
        ep = generate_episode(seed)
        assert ep.features.shape == (ep.ticks, FEATURE_DIM)
        assert 50 <= ep.ticks <= 100
        assert ep.labels.shape == (ep.ticks,)
        assert set(np.unique(ep.labels)).issubset({IDLE, ACT, ALERT})


def test_labels_rederivable_from_features():
    # Threshold rule on the features alone must reproduce the labels.
    for seed in range(20):
        ep = generate_episode(seed)
        assert np.array_equal(labels_from_features(ep.features, ep.window),
                              ep.labels), seed


def test_every_episode_has_act_and_alert():
    for seed in range(30):
        ep = generate_episode(seed)
        assert (ep.labels == ACT).any(), seed
        assert (ep.labels == ALERT).any(), seed


def test_act_only_at_b_with_prior_a_within_window():
    from continuous_slm.generator import IDX

    for seed in range(20):
        ep = generate_episode(seed)
        a_ticks = np.flatnonzero(ep.features[:, IDX["chan_a"]] > 0.6)
        b_ticks = set(int(x) for x in np.flatnonzero(
            ep.features[:, IDX["chan_b"]] > 0.6))
        for t in np.flatnonzero(ep.labels == ACT):
            assert int(t) in b_ticks
            assert any(t - ep.window <= a < t for a in a_ticks)
        # Every B completing a pair is act (unless alert took priority,
        # which the placer prevents; assert the strong form).
        for t in b_ticks:
            if any(t - ep.window <= a < t for a in a_ticks):
                assert ep.labels[t] == ACT


def test_alert_only_after_three_sustained():
    from continuous_slm.generator import IDX

    for seed in range(20):
        ep = generate_episode(seed)
        high = ep.features[:, IDX["sustained_energy"]] > 0.6
        for t in np.flatnonzero(ep.labels == ALERT):
            assert high[t] and high[t - 1] and high[t - 2]
        # Short energy blips (1-2 ticks) never alert.
        for ev in ep.events:
            if ev["type"] == "energy_blip":
                seg = ep.labels[ev["start"]:ev["end"]]
                assert not (seg == ALERT).any() or ev["end"] - ev["start"] >= 3


def test_singletons_do_not_complete_pairs():
    from continuous_slm.generator import IDX

    for seed in range(20):
        ep = generate_episode(seed)
        for ev in ep.events:
            if ev["type"] != "singleton":
                continue
            tick = ev["tick"]
            if ev["kind"] == "a":
                b_high = ep.features[:, IDX["chan_b"]] > 0.6
                assert not b_high[tick + 1: tick + ep.window + 1].any()
            else:
                a_high = ep.features[:, IDX["chan_a"]] > 0.6
                assert not a_high[max(0, tick - ep.window):tick].any()


def test_label_rule_hand_cases():
    # A...B within window -> act at B; A alone -> idle.
    a = np.zeros(10, dtype=bool); b = np.zeros(10, dtype=bool)
    s = np.zeros(10, dtype=bool)
    a[1] = True; b[4] = True
    labels = labels_from_masks(a, b, s, window=12)
    assert labels[4] == ACT and labels[1] == IDLE
    # B outside the window -> idle.
    labels = labels_from_masks(a, b, s, window=2)
    assert labels[4] == IDLE
    # Alert fires at the 3rd consecutive high tick; before that the
    # completing B tick is still act.
    s2 = np.zeros(10, dtype=bool); s2[3:6] = True
    labels = labels_from_masks(a, b, s2, window=12)
    assert labels[5] == ALERT and labels[4] == ACT and labels[3] == IDLE
    # Priority: alert beats act on the same tick.
    b[5] = True
    labels = labels_from_masks(a, b, s2, window=12)
    assert labels[5] == ALERT


def test_split_seeds_disjoint():
    assert splits_are_disjoint(512, 64, 128)
    train = seed_range(TRAIN_SEED_START, 512)
    val = seed_range(VAL_SEED_START, 64)
    test = seed_range(TEST_SEED_START, 128)
    assert not (train & val) and not (train & test) and not (val & test)
    eps = make_split(4, TEST_SEED_START)
    assert [e.seed for e in eps] == sorted(seed_range(TEST_SEED_START, 4))


def test_default_window_is_12():
    assert DEFAULT_WINDOW == 12
    assert generate_episode(3).window == 12
