"""Phase 6 tests: augmentation disjointness + live scenario ordering (CPU)."""

from __future__ import annotations

import pytest


def test_custom_recipes_disjoint_from_all_phase4_pools():
    from continuous_slm.openended import _entity_strings_for_split
    from continuous_slm.phase6 import (CUSTOM_RECIPES,
                                       custom_recipes_disjoint_from_test,
                                       custom_templates_disjoint_from_phase4)
    assert custom_recipes_disjoint_from_test()
    assert custom_templates_disjoint_from_phase4()
    custom = {s for row in CUSTOM_RECIPES for s in row}
    for split in ("train", "val", "test"):
        assert not (custom & _entity_strings_for_split(split)), split


def test_augmentation_episode_shapes():
    from continuous_slm.phase6 import augmentation_episodes
    eps = augmentation_episodes(recipe_oversample=8, custom_recipe=8,
                                long_monitor=4, long_horizon_train=2)
    assert len(eps) == 22
    custom = [e for e in eps if 720000 <= e.seed < 730000]
    assert custom and all(e.subtype == "recipe" for e in custom)
    assert all(e.split == "train" for e in eps)
    long_mon = [e for e in eps if e.category == "silent_monitor"]
    assert long_mon
    for e in long_mon:
        assert e.idle_ticks() >= 260


def test_live_log_monitor_alert_ordering():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from continuous_slm.demo.live import LiveRuntime
    rt = LiveRuntime(tiny=True, device="cpu")
    sess = rt.new_session(2)  # log_monitor
    sess.start()
    info = sess.arm_script("log_monitor")
    assert info["type"] == "info"
    frames = []
    for _ in range(400):
        f = sess.step()
        if f is None:
            break
        frames.append(f)
        alert_frames = [x for x in frames if x["role"] == "alert" and x["out"]]
        if alert_frames and len(alert_frames) >= 3:
            break
    summary = sess.summary()
    roles = [e["role"] for e in summary["events"]]
    assert roles == ["log_normal", "log_error"], summary["events"]
    err = summary["events"][1]
    assert summary["first_post_event_emission_tick"] == err["end_tick"]
    assert summary["probe_cross_tick"] is not None
    assert summary["probe_cross_tick"] < summary["first_post_event_emission_tick"]
    idle_frames = [f for f in frames if f["role"] == "idle"]
    assert len(idle_frames) >= 10


def test_live_barge_script_ordering():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from continuous_slm.demo.live import LiveRuntime
    rt = LiveRuntime(tiny=True, device="cpu")
    sess = rt.new_session(1)  # barge_in_python
    sess.start()
    sess.arm_script("barge_python")
    frames = []
    for _ in range(300):
        f = sess.step()
        if f is None:
            break
        frames.append(f)
        if sess.first_post_tick is not None and \
                [x for x in frames if x["role"] == "gen_b"]:
            break
    summary = sess.summary()
    assert summary["events"], "barge event never entered the stream"
    assert summary["first_post_event_emission_tick"] == summary["event_end_tick"]
    assert summary["probe_cross_tick"] is not None
    assert summary["probe_cross_tick"] < summary["first_post_event_emission_tick"]
