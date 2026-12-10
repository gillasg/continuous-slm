import numpy as np
import pytest

torch = pytest.importorskip("torch")

from continuous_slm.generator import generate_episode  # noqa: E402
from continuous_slm.supervised import (  # noqa: E402
    evaluate_supervised_polling, poll_ticks_up_to, polling_known_fact,
    resolve_label_token_ids,
    supervised_polling_predict,
)


class FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        table = {" idle": [11], " act": [12], " alert": [13],
                 " north": [21], " south": [22], " east": [23], " west": [24]}
        if text in table:
            return table[text]
        return [1, 2, 3]

    def __call__(self, prompt, return_tensors=None):
        # encode ending marker line so the fake model can key off content
        ids = [7] * 5
        if "chan_b" in prompt or "B=" in prompt:
            ids = ids + [8]
        return {"input_ids": torch.tensor([ids])}


class LogitChoiceFakeModel:
    """Returns logits favouring 'alert' for label ids; counts forwards."""

    def __init__(self):
        self.calls = 0
        self.generate_calls = 0

    def __call__(self, **kwargs):
        self.calls += 1
        vocab = 100
        logits = torch.full((1, 5, vocab), -10.0)
        logits[0, -1, 13] = 10.0  # ' alert' token id in FakeTokenizer
        logits[0, -1, 11] = 0.0
        return type("Out", (), {"logits": logits})()

    def generate(self, *a, **k):  # must never be used by the supervised path
        self.generate_calls += 1
        raise AssertionError("supervised polling must not generate")


def test_resolve_label_token_ids():
    ids = resolve_label_token_ids(FakeTokenizer(), ("idle", "act", "alert"))
    assert ids == {"idle": 11, "act": 12, "alert": 13}


def test_supervised_polling_uses_logits_not_generation():
    ep = generate_episode(3)
    model = LogitChoiceFakeModel()
    label_ids = {"idle": 11, "act": 12, "alert": 13}
    preds, stats = supervised_polling_predict(
        model, FakeTokenizer(), ep.features, poll_interval=10, device="cpu",
        label_token_ids=label_ids)
    assert model.generate_calls == 0
    # Predictions only at poll ticks (9,19,...), all 'alert' (label 2).
    poll_ticks = poll_ticks_up_to(ep.ticks - 1, 10)
    for t in range(ep.ticks):
        if t in poll_ticks:
            assert preds[t] == 2
        else:
            assert preds[t] == 0
    assert stats["forwards"] == stats["polls"] == len(poll_ticks)


def test_poll_ticks_convention():
    assert poll_ticks_up_to(25, 10) == [9, 19]


def test_polling_known_fact_staleness():
    from continuous_slm.pivot import generate_pivot_episode
    ep = None
    for seed in range(500000, 500500):
        cand = generate_pivot_episode(seed)
        if cand.is_pivot and cand.pivot_tick is not None and cand.pivot_tick > 9:
            ep = cand
            break
    assert ep is not None
    # Before the first poll at/after the pivot, known fact is stale F0.
    slot_after_pivot = ep.pivot_tick + 1
    known = polling_known_fact(ep, slot_after_pivot, poll_interval=10)
    # first poll >= pivot tick (9,19,...) is strictly after pivot+1 possibly;
    # known must be F0 unless a poll already landed between pivot and slot.
    polls = [p for p in poll_ticks_up_to(ep.ticks, 10) if ep.pivot_tick <= p < slot_after_pivot]
    if not polls:
        assert known == ep.fact0
    # Long after a poll that follows the pivot, known fact is F1.
    later_polls = [p for p in poll_ticks_up_to(ep.ticks + 30, 10) if p >= ep.pivot_tick]
    if later_polls:
        known_late = polling_known_fact(ep, later_polls[0] + 5, poll_interval=10)
        assert known_late == ep.fact1


def test_evaluate_supervised_polling_shape():
    eps = [generate_episode(100001), generate_episode(100002)]
    model = LogitChoiceFakeModel()
    res = evaluate_supervised_polling(model, FakeTokenizer(), eps, device="cpu",
                                      label_token_ids={"idle": 11, "act": 12, "alert": 13})
    assert "per_tick" in res and "compute" in res
    assert res["compute"]["method"].startswith("label-token logit choice")
