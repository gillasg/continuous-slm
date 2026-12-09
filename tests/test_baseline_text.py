import numpy as np

from continuous_slm.baseline import (
    FEWSHOT_EXEMPLARS, build_poll_prompt, parse_answer, render_tick,
)
from continuous_slm.generator import ACT, ALERT, FEATURE_DIM, IDLE, generate_episode


def test_parse_answer():
    assert parse_answer("idle") == IDLE
    assert parse_answer("Act") == ACT
    assert parse_answer("alert\n") == ALERT
    assert parse_answer("the answer is act.") == ACT
    assert parse_answer("no valid word here") == IDLE  # documented default
    # Earliest occurring label word wins.
    assert parse_answer("alert act") == ALERT


def test_render_tick_shape():
    ep = generate_episode(3)
    line = render_tick(7, ep.features[7])
    assert line.startswith("t7 ")
    for token in ("bg=", "A=", "B=", "P=", "D=", "E="):
        assert token in line


def test_prompt_contains_window_and_rules():
    ep = generate_episode(4)
    prompt = build_poll_prompt(ep.features[:10], 0)
    assert "act only" in prompt
    assert "t0 " in prompt and "t9 " in prompt
    assert "At the final tick answer:" in prompt
    for word in ("idle", "act", "alert"):
        assert word in FEWSHOT_EXEMPLARS


def test_feature_dim_matches_generator():
    ep = generate_episode(5)
    assert ep.features.shape[1] == FEATURE_DIM == 8
