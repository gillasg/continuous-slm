import numpy as np
import pytest

torch = pytest.importorskip("torch")

from continuous_slm.monitor import (  # noqa: E402
    analyze_sae_activations, sae_compatibility_verdict,
    train_and_evaluate_probes,
)
from continuous_slm.pivot import generate_pivot_episode  # noqa: E402


def test_sae_verdict_compatible_dims():
    bb = {"hidden_size": 2048, "num_hidden_layers": 24, "vocab_size": 248320,
          "model_type": "qwen3_5_text"}
    sae = {"d_model": 2048, "d_sae": 32768, "k": 50, "num_layers": 24,
           "layers": list(range(24)), "base_model": "Qwen/Qwen3.5-2B-Base",
           "hook_point": "resid_post", "dtype": "float32"}
    v = sae_compatibility_verdict(bb, sae, "Qwen/SAE-Res-Qwen3.5-2B-Base-W32K",
                                  "Qwen/SAE-Res-Qwen3.5-2B-Base-W32K-L0_50",
                                  exact_id_exists=False)
    assert v["compatible"] is True
    assert v["exact_requested_id_exists"] is False
    assert any("does not exist" in n for n in v["notes"])


def test_sae_verdict_incompatible_dims():
    bb = {"hidden_size": 1024, "num_hidden_layers": 28}
    sae = {"d_model": 2048, "num_layers": 24}
    v = sae_compatibility_verdict(bb, sae, "x", "y", exact_id_exists=True)
    assert v["compatible"] is False
    assert "linear probes only" in v["verdict"]


def _bundle(ep, seed_offset=0):
    rng = np.random.default_rng(ep.seed + seed_offset)
    T = ep.ticks
    # Hidden encodes current_fact strongly in dims 0..3.
    H = rng.normal(0, 0.1, size=(T, 16)).astype(np.float32)
    for i, s in enumerate(ep.steps):
        H[i, s.current_fact] += 3.0
        H[i, 8] += 2.0 * float(s.pivot_happened)
    return {
        "episode": ep, "hidden": H,
        "current_fact": np.array([s.current_fact for s in ep.steps]),
        "original_fact": np.array([s.original_fact for s in ep.steps]),
        "pivot_happened": np.array([s.pivot_happened for s in ep.steps], dtype=bool),
        "kinds": [s.kind for s in ep.steps],
    }


def test_linear_probes_recover_fact():
    tr = [_bundle(generate_pivot_episode(300000 + i)) for i in range(40)]
    va = [_bundle(generate_pivot_episode(400000 + i)) for i in range(15)]
    te = [_bundle(generate_pivot_episode(500000 + i)) for i in range(15)]
    out = train_and_evaluate_probes(tr, va, te, device="cpu")
    assert out["test"]["current_fact"]["accuracy_all_steps"] > 0.9
    assert out["test"]["pivot_happened"]["accuracy_all_steps"] > 0.9
    assert out["test"]["pivot_happened_lead_time"] is not None


def test_sae_analysis_top_feature():
    records = []
    for seed in range(500000, 500020):
        ep = generate_pivot_episode(seed)
        if not ep.is_pivot:
            continue
        T, k = ep.ticks, 3
        idx = np.zeros((T, k), dtype=int)
        val = np.zeros((T, k), dtype=np.float32)
        for t, s in enumerate(ep.steps):
            idx[t, 0] = 42
            val[t, 0] = 5.0 if s.pivot_happened else 0.1
            idx[t, 1] = 7
            val[t, 1] = 0.2
        records.append({"episode": ep, "topk_idx": idx, "topk_val": val})
    assert records
    out = analyze_sae_activations(records)
    assert out["top_features_post_vs_pre"][0]["feature"] == 42
    assert out["top_features_post_vs_pre"][0]["auc_post_vs_pre"] > 0.99
    assert out["top_feature_lead_time"]["latency_from_announce_ticks"]["mean"] == 0.0
