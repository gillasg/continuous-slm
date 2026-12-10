"""Brain monitor for Phase 2: SAE compatibility/hooks + linear probes.

Two independent readouts of the residual stream during pivot episodes:

1. SAE check.  The brief named ``Qwen/SAE-Res-Qwen3.5-2B-Base-W32K``;
   that exact repo id does not exist on the Hub (401).  The real repos
   append the TopK: ``Qwen/SAE-Res-Qwen3.5-2B-Base-W32K-L0_50`` (k=50)
   and ``...-L0_100`` (k=100).  :func:`sae_compatibility_verdict` compares
   SAE config (d_model, layers, base model) against the backbone text
   config; the runtime hook then encodes one layer's residual stream
   with the TopK SAE on a subset of test pivot episodes and correlates
   feature activations with the ground-truth pivot timing.

2. Linear probes (fallback and comparison).  Logistic-regression probes
   are trained on residual-stream hidden states collected on *training*
   pivot episodes and evaluated on held-out val/test episodes.  Probe
   targets are generator ground-truth world-state variables:
   ``current_fact`` (latest announced destination, 4-way),
   ``pivot_happened`` (binary: tick >= pivot announce tick), and
   ``original_fact`` (F0, 4-way; after a pivot this is a pure memory
   readout).  Probe lead time is measured for ``pivot_happened``:
   first tick at/after the pivot announce whose probe probability
   exceeds 0.5, relative to the announce tick and to the emitted slot.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def sae_compatibility_verdict(backbone_text_config: dict, sae_config: dict,
                              requested_sae_id: str, actual_sae_id: str,
                              exact_id_exists: bool) -> dict:
    """Pure config comparison (no network, no weights) -> verdict dict."""
    d_model_match = int(backbone_text_config.get("hidden_size", -1)) == int(sae_config.get("d_model", -2))
    layers_match = int(backbone_text_config.get("num_hidden_layers", -1)) == int(sae_config.get("num_layers", -2))
    arch = str(backbone_text_config.get("_name_or_path", "")) or str(backbone_text_config.get("model_type", ""))
    notes = []
    if not exact_id_exists:
        notes.append(
            f"requested SAE id {requested_sae_id!r} does not exist on the Hub; "
            f"the published TopK repos append the k suffix (using {actual_sae_id!r})"
        )
    if not d_model_match:
        notes.append("d_model mismatch between backbone text config and SAE config")
    if not layers_match:
        notes.append("layer-count mismatch between backbone text config and SAE config")
    notes.append(
        "SAE base_model is Qwen/Qwen3.5-2B-Base: dimensionally compatible only with the "
        "-Base backbone (the instruct Qwen/Qwen3.5-2B shares the text config shapes but "
        "its residual stream is post-trained, so SAE features would be off-distribution)"
    )
    notes.append(
        "hook point resid_post maps to the trunk decoder-layer output at the same layer index"
    )
    notes.append(
        "caveat: SAEs were trained on natural-text residuals; Phase 2 sensory/world "
        "ticks and token ticks both enter the same residual stream, so SAE activations "
        "at world ticks are an off-distribution readout -- reported as such, with the "
        "linear probes as the in-distribution comparison"
    )
    compatible = bool(d_model_match and layers_match)
    return {
        "requested_sae_id": requested_sae_id,
        "actual_sae_id": actual_sae_id,
        "exact_requested_id_exists": bool(exact_id_exists),
        "backbone_text_config": {
            "hidden_size": backbone_text_config.get("hidden_size"),
            "num_hidden_layers": backbone_text_config.get("num_hidden_layers"),
            "vocab_size": backbone_text_config.get("vocab_size"),
            "model_type": backbone_text_config.get("model_type"),
            "architectures_note": arch,
        },
        "sae_config": {
            "d_model": sae_config.get("d_model"),
            "d_sae": sae_config.get("d_sae"),
            "k": sae_config.get("k"),
            "num_layers": sae_config.get("num_layers"),
            "layers": sae_config.get("layers"),
            "base_model": sae_config.get("base_model"),
            "hook_point": sae_config.get("hook_point"),
            "dtype": sae_config.get("dtype"),
        },
        "d_model_match": bool(d_model_match),
        "num_layers_match": bool(layers_match),
        "compatible": compatible,
        "verdict": ("compatible (dims/layers) with Qwen/Qwen3.5-2B-Base; local SAE hook run"
                    if compatible else
                    "INCOMPATIBLE dims/layers -- linear probes only"),
        "notes": notes,
    }


def sae_topk_acts(residual: torch.Tensor, w_enc: torch.Tensor, b_enc: torch.Tensor,
                  k: int = 50) -> tuple[torch.Tensor, torch.Tensor]:
    """TopK SAE activations: residual (..., d) -> (values, indices) (..., k)."""
    pre = residual.float() @ w_enc.float().T + b_enc.float()
    vals, idx = torch.topk(pre, k=k, dim=-1)
    return vals, idx


def _auc_per_feature(scores: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Vectorized Mann-Whitney AUC per column. scores (N,F), labels (N,) 0/1."""
    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return np.full(scores.shape[1], 0.5)
    order = np.argsort(scores, axis=0)
    ranks = np.empty_like(order, dtype=np.float64)
    # average ranks for ties are skipped (continuous activations: ties rare
    # except exact zeros from TopK sparsity -- zero columns get AUC via the
    # same rank formula with arbitrary tie order; features active in both
    # classes with many zeros are handled acceptably for ranking purposes,
    # and the report treats SAE correlations as exploratory).
    ar = np.arange(1, len(labels) + 1, dtype=np.float64)
    for j in range(scores.shape[1]):
        ranks[order[:, j], j] = ar
    rank_pos = ranks[labels == 1].sum(axis=0)
    auc = (rank_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return auc


def analyze_sae_activations(episode_records: list[dict]) -> dict:
    """Correlate SAE feature activations with ground-truth pivot timing.

    Each record: {episode (PivotEpisode), topk_idx (T,k) int, topk_val (T,k)
    float}.  Steps are labelled post-pivot (tick >= pivot_tick) vs
    pre-pivot within pivot episodes.  Reports the most discriminative
    features (AUC for post- vs pre-pivot), and for the top feature the
    first-crossing lead/latency relative to the announce tick and to the
    first fact-slot tick at/after the pivot.
    """
    dense_rows, labels = [], []
    max_idx = 0
    for rec in episode_records:
        max_idx = max(max_idx, int(rec["topk_idx"].max()) if rec["topk_idx"].size else 0)
    d_sae = max_idx + 1
    per_ep = []
    for rec in episode_records:
        ep = rec["episode"]
        T = rec["topk_idx"].shape[0]
        dense = np.zeros((T, d_sae), dtype=np.float32)
        rows = np.arange(T)[:, None]
        dense[rows, rec["topk_idx"]] = rec["topk_val"]
        per_ep.append(dense)
        if ep.is_pivot and ep.pivot_tick is not None:
            lab = np.array([1 if s.tick >= ep.pivot_tick else 0 for s in ep.steps], dtype=int)
            dense_rows.append(dense)
            labels.append(lab)
    if not dense_rows:
        return {"episodes": len(episode_records), "note": "no pivot episodes with SAE records"}
    X = np.concatenate(dense_rows)
    y = np.concatenate(labels)
    auc = _auc_per_feature(X, y)
    mean_pre = X[y == 0].mean(axis=0)
    mean_post = X[y == 1].mean(axis=0)
    order = np.argsort(-np.abs(auc - 0.5))
    top = []
    for f in order[:10]:
        top.append({
            "feature": int(f), "auc_post_vs_pre": float(auc[f]),
            "mean_pre": float(mean_pre[f]), "mean_post": float(mean_post[f]),
        })
    # Lead time for the top feature.
    f0 = int(order[0])
    threshold = 0.5 * (float(mean_pre[f0]) + float(mean_post[f0]))
    direction = 1.0 if mean_post[f0] >= mean_pre[f0] else -1.0
    lat_announce, lead_slot = [], []
    crossings = 0
    for rec, dense in zip(episode_records, per_ep):
        ep = rec["episode"]
        if not ep.is_pivot or ep.pivot_tick is None:
            continue
        vals = dense[:, f0] * direction
        thr = threshold * direction
        cross = None
        for s in ep.steps:
            if s.tick >= ep.pivot_tick and vals[s.tick] > thr:
                cross = s.tick
                break
        if cross is not None:
            crossings += 1
            lat_announce.append(int(cross - ep.pivot_tick))
            slot_ticks = [s.tick for s in ep.slot_steps() if s.tick >= ep.pivot_tick]
            if slot_ticks:
                lead_slot.append(int(slot_ticks[0] - cross))
    n_pivot = sum(1 for r in episode_records if r["episode"].is_pivot)
    return {
        "episodes": len(episode_records),
        "pivot_episodes": int(n_pivot),
        "steps_scored": int(X.shape[0]),
        "d_sae_observed_max_index_plus1": int(d_sae),
        "top_features_post_vs_pre": top,
        "top_feature_lead_time": {
            "feature": f0,
            "threshold": float(threshold),
            "direction_post_higher": bool(direction > 0),
            "crossing_rate": float(crossings / n_pivot) if n_pivot else None,
            "latency_from_announce_ticks": {
                "mean": float(np.mean(lat_announce)) if lat_announce else None,
                "median": float(np.median(lat_announce)) if lat_announce else None,
                "values": [int(v) for v in lat_announce],
            },
            "lead_before_first_post_pivot_slot_ticks": {
                "mean": float(np.mean(lead_slot)) if lead_slot else None,
                "median": float(np.median(lead_slot)) if lead_slot else None,
                "values": [int(v) for v in lead_slot],
            },
        },
        "note": ("AUC computed over pooled pre/post steps; TopK zero-ties make "
                 "small AUCs approximate. SAE trained on natural text; world-tick "
                 "activations are off-distribution (see compatibility verdict)."),
    }


# ---------------------------------------------------------------------------
# Linear probes on the residual stream
# ---------------------------------------------------------------------------

def _flatten_bundles(bundles: list[dict]):
    X, cur, piv, orig, kinds, ep_ids = [], [], [], [], [], []
    for bi, b in enumerate(bundles):
        X.append(b["hidden"])
        cur.extend(b["current_fact"].tolist())
        piv.extend(b["pivot_happened"].astype(int).tolist())
        orig.extend(b["original_fact"].tolist())
        kinds.extend(b["kinds"])
        ep_ids.extend([bi] * len(b["kinds"]))
    return (np.concatenate(X), np.array(cur), np.array(piv), np.array(orig),
            kinds, np.array(ep_ids))


def _train_logreg(Xtr, ytr, n_classes, device, epochs=300, lr=0.05, wd=1e-3, seed=0):
    torch.manual_seed(seed)
    mu = Xtr.mean(axis=0)
    sd = Xtr.std(axis=0)
    sd[sd == 0] = 1.0
    X = torch.tensor((Xtr - mu) / sd, dtype=torch.float32, device=device)
    y = torch.tensor(ytr, dtype=torch.long, device=device)
    lin = nn.Linear(X.shape[1], n_classes).to(device)
    opt = torch.optim.AdamW(lin.parameters(), lr=lr, weight_decay=wd)
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(lin(X), y)
        loss.backward()
        opt.step()
    lin.eval()
    return {"model": lin, "mu": mu, "sd": sd}


def _probe_predict(probe, X, device):
    lin, mu, sd = probe["model"], probe["mu"], probe["sd"]
    Xn = torch.tensor((X - mu) / sd, dtype=torch.float32, device=device)
    with torch.no_grad():
        probs = torch.softmax(lin(Xn), dim=-1).cpu().numpy()
    return probs


def train_and_evaluate_probes(train_bundles, val_bundles, test_bundles, device="cuda") -> dict:
    """Train 3 probes on train bundles; evaluate accuracy + lead time.

    Targets: current_fact (4-way), pivot_happened (binary),
    original_fact (4-way).  Evaluated overall and on token steps only
    (generation ticks -- the retained-memory readout).
    """
    Xtr, cur_tr, piv_tr, orig_tr, kinds_tr, _ = _flatten_bundles(train_bundles)
    targets = {
        "current_fact": (cur_tr, 4),
        "pivot_happened": (piv_tr, 2),
        "original_fact": (orig_tr, 4),
    }
    probes = {}
    for name, (ytr, ncls) in targets.items():
        if len(np.unique(ytr)) < ncls:
            probes[name] = None
        else:
            probes[name] = _train_logreg(Xtr, ytr, ncls, device)

    def evaluate(bundles, label):
        X, cur, piv, orig, kinds, _ = _flatten_bundles(bundles)
        token_mask = np.array([k == "token" for k in kinds])
        out = {"split": label, "steps": int(X.shape[0]), "token_steps": int(token_mask.sum())}
        truth = {"current_fact": cur, "pivot_happened": piv, "original_fact": orig}
        for name, probe in probes.items():
            if probe is None:
                out[name] = None
                continue
            probs = _probe_predict(probe, X, device)
            pred = probs.argmax(axis=1)
            y = truth[name]
            entry = {"accuracy_all_steps": float((pred == y).mean()) if len(y) else None}
            if token_mask.any():
                entry["accuracy_token_steps"] = float((pred[token_mask] == y[token_mask]).mean())
            out[name] = entry
        # pivot_happened lead time on this split (pivot episodes only).
        if probes.get("pivot_happened") is not None:
            probs_all = _probe_predict(probes["pivot_happened"], X, device)
            p_pivot = probs_all[:, 1]
            lat, lead_slot, pre_fp = [], [], 0
            idx = 0
            for b in bundles:
                T = b["hidden"].shape[0]
                seg = p_pivot[idx:idx + T]
                idx += T
                ep = b["episode"]
                if ep.is_pivot and ep.pivot_tick is not None:
                    if (seg[:ep.pivot_tick] > 0.5).any():
                        pre_fp += 1
                    cross = None
                    for t in range(ep.pivot_tick, T):
                        if seg[t] > 0.5:
                            cross = t
                            break
                    if cross is not None:
                        lat.append(int(cross - ep.pivot_tick))
                        slots = [s.tick for s in ep.slot_steps() if s.tick >= ep.pivot_tick]
                        if slots:
                            lead_slot.append(int(slots[0] - cross))
            n_piv = sum(1 for b in bundles if b["episode"].is_pivot)
            out["pivot_happened_lead_time"] = {
                "pivot_episodes": int(n_piv),
                "crossing_rate": float(len(lat) / n_piv) if n_piv else None,
                "pre_pivot_false_positive_episodes": int(pre_fp),
                "latency_from_announce_ticks": {
                    "mean": float(np.mean(lat)) if lat else None,
                    "median": float(np.median(lat)) if lat else None,
                    "values": [int(v) for v in lat],
                },
                "lead_before_first_post_pivot_slot_ticks": {
                    "mean": float(np.mean(lead_slot)) if lead_slot else None,
                    "median": float(np.median(lead_slot)) if lead_slot else None,
                    "values": [int(v) for v in lead_slot],
                },
            }
        return out

    return {
        "probe_targets": {
            "current_fact": "latest announced destination fact at each tick (4-way, generator ground truth)",
            "pivot_happened": "binary: tick >= pivot announce tick (False throughout control episodes)",
            "original_fact": "initial fact F0 at each tick (4-way; post-pivot this tests retained memory)",
        },
        "train_steps": int(Xtr.shape[0]),
        "val": evaluate(val_bundles, "val"),
        "test": evaluate(test_bundles, "test"),
        "note": "probes trained on train-split residuals only; standardization from train steps",
    }
