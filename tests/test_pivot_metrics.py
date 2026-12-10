import numpy as np

from continuous_slm.pivot import generate_pivot_episode, summarize_pivot_records


def _record(ep, choice_fact_fn, emitted_fact_fn):
    """Fabricate an eval record: choice_fn(ep, step)->fact idx, emitted similar."""
    steps = []
    for s in ep.steps:
        cand = [0.0, 0.0, 0.0, 0.0]
        cand[choice_fact_fn(ep, s)] = 10.0
        steps.append({
            "tick": s.tick, "kind": s.kind,
            "candidate_logits": cand,
            "candidate_choice": choice_fact_fn(ep, s),
            "greedy_token_id": 0, "greedy_word": "",
            "emitted_fact": emitted_fact_fn(ep, s),
            "scheduled_output_word": None,
        })
    return {"episode": ep, "steps": steps, "mode": "teacher"}


def _find_pivot_episode():
    for seed in range(500000, 500500):
        ep = generate_pivot_episode(seed)
        if ep.is_pivot and ep.pivot_tick is not None:
            # pivot between slot1 and slot2 for a clean stale/complete split
            slots = ep.slot_steps()
            if slots[0].tick < ep.pivot_tick < slots[1].tick:
                return ep
    raise AssertionError("no mid episode found in range")


def test_perfect_pivot_scores():
    ep = _find_pivot_episode()
    tf = _record(ep, lambda e, s: s.current_fact, lambda e, s: s.current_fact)
    ctl_seed = next(sd for sd in range(500000, 500500)
                    if not generate_pivot_episode(sd).is_pivot)
    ctl = generate_pivot_episode(ctl_seed)
    tfc = _record(ctl, lambda e, s: s.current_fact, lambda e, s: s.current_fact)
    out = summarize_pivot_records([tf, tfc], [tf, tfc])
    assert out["teacher_forced"]["pivot"]["choice_accuracy"] == 1.0
    assert out["teacher_forced"]["control"]["choice_accuracy"] == 1.0
    lat = out["internal_and_emitted_latency"]
    assert lat["internal_flip_rate"] == 1.0
    # Internal flip can happen at the announce tick itself (latency 0)
    # because the choice fn follows current_fact from the announce on.
    assert lat["internal_latency_ticks"]["mean"] == 0.0
    assert lat["emitted_latency_ticks"]["n"] == 1


def test_stale_model_never_pivots():
    ep = _find_pivot_episode()
    tf = _record(ep, lambda e, s: e.fact0, lambda e, s: e.fact0)
    out = summarize_pivot_records([tf], [tf])
    # All pivot-episode slots: slot1 correct (F0 before pivot), slot2 stale.
    assert out["teacher_forced"]["pivot"]["choice_accuracy"] == 0.5
    assert out["teacher_forced"]["pivot"]["stale"] == 1
    lat = out["internal_and_emitted_latency"]
    assert lat["internal_flip_rate"] == 0.0
    assert lat["internal_latency_ticks"]["mean"] is None
    assert lat["emitted_flip_rate"] == 0.0


def test_delayed_internal_flip_latency():
    ep = _find_pivot_episode()
    def choice(e, s):
        if e.pivot_tick is not None and s.tick >= e.pivot_tick + 3:
            return e.fact1
        return e.fact0
    tf = _record(ep, choice, lambda e, s: s.current_fact)
    out = summarize_pivot_records([tf], [tf])
    lat = out["internal_and_emitted_latency"]
    assert lat["internal_latency_ticks"]["values_ticks"] == [3]


def test_empty_records_safe():
    out = summarize_pivot_records([])
    assert out["n_episodes"] == 0
    assert out["teacher_forced"]["pivot"]["choice_accuracy"] is None
