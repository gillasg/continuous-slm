import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from continuous_slm.generator import FEATURE_DIM, generate_episode  # noqa: E402
from continuous_slm.model import (  # noqa: E402
    SensoryProjector, StreamingSLM, trim_cache,
)


@pytest.fixture(scope="module")
def tiny_stream():
    from continuous_slm.benchmark import make_tiny_backbone

    torch.manual_seed(0)
    backbone, _ = make_tiny_backbone()
    model = StreamingSLM(backbone)
    model.eval()
    return model


def test_projector_shape():
    proj = SensoryProjector(FEATURE_DIM, d_model=128)
    out = proj(torch.randn(3, 5, FEATURE_DIM))
    assert out.shape == (3, 5, 128)


def test_backbone_frozen_projector_trainable(tiny_stream):
    assert all(not p.requires_grad for p in tiny_stream.backbone_outer.parameters())
    assert any(p.requires_grad for p in tiny_stream.projector.parameters())
    assert tiny_stream.tick_embedding.requires_grad


def test_full_forward_logits_shape(tiny_stream):
    ep = generate_episode(5)
    x = torch.from_numpy(ep.features).unsqueeze(0)
    with torch.no_grad():
        logits = tiny_stream(x)
    assert logits.shape == (1, ep.ticks, 3)


def test_streaming_matches_full_forward(tiny_stream):
    # Tick-by-tick cached inference must agree with the full forward pass
    # when nothing is evicted (window covers the whole episode).
    ep = generate_episode(11)
    x = torch.from_numpy(ep.features).unsqueeze(0)
    with torch.no_grad():
        full = tiny_stream(x).argmax(dim=-1)[0]
    streamed = tiny_stream.predict_episode(ep.features, window=None)
    assert torch.equal(full, streamed)


def test_streaming_with_window_runs_and_bounds_cache(tiny_stream):
    ep = generate_episode(13)
    x = torch.from_numpy(ep.features)
    cache = None
    for t in range(ep.ticks):
        logits, cache = tiny_stream.step(x[t], cache, t, window=8)
        assert logits.shape == (3,)
        if t >= 8:
            seq = cache.get_seq_length()
            assert seq <= 8, f"cache seq len {seq} exceeds window at t={t}"


def test_trim_cache_noop_within_window(tiny_stream):
    ep = generate_episode(17)
    x = torch.from_numpy(ep.features)
    cache = None
    for t in range(6):
        _logits, cache = tiny_stream.step(x[t], cache, t, window=None)
    before = cache.get_seq_length()
    cache2 = trim_cache(cache, sink=4, window=64)
    assert cache2.get_seq_length() == before
    cache3 = trim_cache(cache, sink=4, window=5)
    assert cache3.get_seq_length() == 5


def test_predict_episode_shape_and_range(tiny_stream):
    ep = generate_episode(19)
    preds = tiny_stream.predict_episode(ep.features, window=16)
    assert preds.shape == (ep.ticks,)
    assert set(preds.tolist()).issubset({0, 1, 2})
