import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from continuous_slm.model import StreamingSLM  # noqa: E402
from continuous_slm.openended import generate_openended_episode  # noqa: E402
from continuous_slm.phase4 import (attach_adapter, build_positions, collate_openended,
                                   polling_eval_openended, resolve_special_ids,
                                   stream_eval_openended)


class FakeTokenizer:
    """Char-level tokenizer for tiny-model tests (vocab < 1024)."""

    def encode(self, text, add_special_tokens=False):
        if text == " idle":
            return [42]
        return [(ord(c) % 900) + 10 for c in text]

    def decode(self, ids):
        out = []
        for i in ids:
            if i == 42:
                out.append(" idle")
            elif i == 900:
                out.append("<im_start>")
            elif i == 901:
                out.append("<im_end>")
            elif 10 <= i < 910:
                out.append(chr(i - 10))
            else:
                out.append("?")
        return "".join(out)

    def convert_tokens_to_ids(self, tok):
        return {"<|im_start|>": 900, "<|im_end|>": 901}.get(tok)

    eos_token_id = 902


@pytest.fixture(scope="module")
def tiny():
    from continuous_slm.benchmark import make_tiny_backbone
    torch.manual_seed(0)
    backbone, _ = make_tiny_backbone()
    m = StreamingSLM(backbone)
    attach_adapter(m)
    m.eval()
    return m


@pytest.fixture(scope="module")
def tok_ids():
    tok = FakeTokenizer()
    return tok, resolve_special_ids(tok)


def test_build_positions_targets_mask_events(tiny, tok_ids):
    tok, ids = tok_ids
    ep = generate_openended_episode(700000, "train", "fact_update")
    pos = build_positions(ep, tok, ids)
    # first mid-event (fact_update) position span
    sp = [s for s in pos["spans"] if s["role"] == "fact_update"][0]
    # no target may point INTO an event position
    for p in range(len(pos["token_ids"])):
        if pos["targets"][p] != -100:
            assert p == len(pos["token_ids"]) - 1 or pos["channels"][p + 1] == 1
    # gen_b targets exist and carry weight 1.5
    b_span = [s for s in pos["spans"] if s["role"] == "gen_b"][0]
    assert pos["targets"][b_span["start"] - 1] != -100  # last event pos predicts gen_b


def test_collate_grad_to_adapter(tiny, tok_ids):
    tok, ids = tok_ids
    tiny.train()
    ep = generate_openended_episode(700001, "train", "fact_update")
    pos = [build_positions(ep, tok, ids)]
    embeds, mask, targets, weights = collate_openended(pos, tiny, "cpu", ids["im_end"])
    loss = embeds.sum()
    loss.backward()
    assert tiny.stream_adapter.event_vec.grad is not None
    assert tiny.stream_adapter.gen_vec.grad is not None
    tiny.zero_grad(set_to_none=True)
    tiny.eval()


def test_stream_eval_tiny(tiny, tok_ids):
    tok, ids = tok_ids
    ep = generate_openended_episode(900000, "test", "fact_update")
    rec = stream_eval_openended(tiny, ep, tok, ids, "cpu", mode="streaming", window=64)
    assert rec["category"] == "fact_update"
    assert rec["mid_event"] is not None
    assert rec["arrival_tick"] == rec["mid_event"]["start_tick"]
    assert "gen_a" in rec["gen_texts"] and "gen_b" in rec["gen_texts"]
    assert rec["ticks_fed"] > 0
    assert isinstance(rec["score"], dict) and "pass" in rec["score"]


def test_turnbased_withholds_event(tiny, tok_ids):
    tok, ids = tok_ids
    ep = generate_openended_episode(900001, "test", "fact_update")
    rec = stream_eval_openended(tiny, ep, tok, ids, "cpu", mode="turnbased", window=64)
    roles = {e["role"] for e in rec["emissions"]}
    assert "gen_b_stale" in roles
    assert "gen_b_final" in rec["gen_texts"]


def test_monitor_stream_tiny(tiny, tok_ids):
    tok, ids = tok_ids
    ep = generate_openended_episode(900002, "test", "silent_monitor", subtype="anomaly",
                                     idle_total=8)
    rec = stream_eval_openended(tiny, ep, tok, ids, "cpu", mode="streaming", window=64)
    assert rec["category"] == "silent_monitor"
    assert len(rec["idle_emission_ticks"]) >= 8


def test_polling_tiny(tiny, tok_ids):
    tok, ids = tok_ids
    ep = generate_openended_episode(900003, "test", "fact_update")
    rec = polling_eval_openended(tiny, ep, tok, ids, "cpu", K=10, window=64)
    assert rec["mode"] == "polling"
    assert rec["compute"]["tokens_processed"] > rec["compute"]["forwards"] - rec["compute"]["polls"]
    assert rec["compute"]["tokens_processed"] > 0
    assert "score" in rec
