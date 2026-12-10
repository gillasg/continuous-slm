import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from continuous_slm.model import StreamingSLM  # noqa: E402
from continuous_slm.phase2 import collate_pivot, stream_pivot_episode  # noqa: E402
from continuous_slm.pivot import generate_pivot_episode  # noqa: E402


@pytest.fixture(scope="module")
def tiny():
    from continuous_slm.benchmark import make_tiny_backbone
    torch.manual_seed(0)
    backbone, _ = make_tiny_backbone()
    m = StreamingSLM(backbone)
    m.eval()
    return m


def _word_ids():
    words = ["I", " will", " head", " and", " then", " confirm", " ready", ".",
             " north", " south", " east", " west"]
    return {w: 10 + i for i, w in enumerate(words)}


def test_token_embeds_and_lm_logits_fallback(tiny):
    ids = torch.tensor([[5, 6]])
    emb = tiny.token_embeds(ids)
    assert emb.shape == (1, 2, tiny.d_model)
    # Tiny trunk has no lm_head: tied-embedding fallback must produce logits.
    logits = tiny.lm_logits(emb)
    assert logits.shape == (1, 2, 1024)


def test_step_embeds_runs(tiny):
    cache = None
    x = torch.randn(8)
    hidden, cache = tiny.step_embeds(tiny.embed_ticks(x.unsqueeze(0).unsqueeze(0)), cache, 0)
    assert hidden.shape == (1, tiny.d_model)  # batched (B=1) input stays batched


def test_collate_pivot_shapes_and_gradpath(tiny):
    ep = generate_pivot_episode(300000)
    word_ids = _word_ids()
    tiny.train()
    embeds, mask, targets, weights = collate_pivot([ep], tiny, word_ids, "cpu")
    assert embeds.shape[0] == 1 and embeds.shape[1] == ep.ticks
    assert mask[0].sum().item() == ep.ticks
    # token-step targets present; fact slots weighted 5
    slot_targets = [ep.steps[t] for t in range(ep.ticks)
                    if ep.steps[t].kind == "token" and ep.steps[t].output_word_idx in (3, 7)]
    for s in slot_targets:
        assert weights[0, s.tick].item() == 5.0
    # Gradient must reach the projector through world rows.
    loss = embeds.sum()
    loss.backward()
    grad = tiny.projector.net[-1].weight.grad
    assert grad is not None and torch.isfinite(grad).all()
    tiny.zero_grad(set_to_none=True)


def test_stream_pivot_episode_tiny(tiny):
    ep = generate_pivot_episode(300001)
    word_ids = _word_ids()
    fact_ids = [word_ids[" " + d] for d in ("north", "south", "east", "west")]
    rec, hidden = stream_pivot_episode(tiny, ep, word_ids, fact_ids, tokenizer=None,
                                       mode="teacher", device="cpu")
    assert len(rec["steps"]) == ep.ticks
    assert hidden.shape == (ep.ticks, tiny.d_model)
    for s in rec["steps"]:
        assert len(s["candidate_logits"]) == 4
