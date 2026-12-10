"""Phase 4 benchmark runner: true open-ended full-duplex English brain.

One foreground Colab L4 execution:
  1. HF verification of Qwen/Qwen3.5-2B (live, Apache-2.0).
  2. Rank-16 LoRA (Q/K/V/O + MLP) + Dual-Channel Stream Adapter training
     on disjoint train/val/test open-ended episodes (5 categories).
  3. Streaming full-duplex eval (KV cap 256 + O(1) recurrent state) on the
     held-out test set; turn-based (wait-until-done) and periodic-polling
     (re-prompt every K ticks) baselines on subsets, same adapted weights.
  4. Long-horizon bounded-state measurement (1000+ ticks) + uncapped ablation.
  5. Brain-monitor linear probes (interruption / distractor-vs-relevant /
     goal-shift) with lead ticks before the emitted pivot.
  6. metrics-phase4-openended.json + replay-phase4-openended.json exports.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch

from .model import StreamingSLM, load_backbone, apply_lora
from .openended import (BARGE_SUBTYPES, SPLIT_SEED_STARTS, generate_openended_episode,
                        split_disjointness_report, summarize_scores)
from .phase4 import (PRIMARY_WINDOW_TOKENS, attach_adapter, build_positions,
                     collect_tf_hidden, polling_eval_openended, resolve_special_ids,
                     stream_eval_openended, train_and_evaluate_probes4, train_openended)

BRIEF_MODEL_ID = "Qwen/Qwen3.5-2B"


def _round(obj, ndigits: int = 4):
    if isinstance(obj, float):
        return round(obj, ndigits)
    if isinstance(obj, dict):
        return {k: _round(v, ndigits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_round(v, ndigits) for v in obj]
    if isinstance(obj, (np.floating,)):
        return round(float(obj), ndigits)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    return obj


def _hf_get_json(url: str):
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            return {"status": int(r.status), "data": json.loads(r.read().decode("utf-8"))}
    except Exception as exc:  # noqa: BLE001
        return {"status": None, "error": f"{type(exc).__name__}: {exc}", "data": None}


def fetch_hf_verification(model_id: str) -> dict:
    info = _hf_get_json(f"https://huggingface.co/api/models/{model_id}")
    data = info.get("data") or {}
    cfg = _hf_get_json(f"https://huggingface.co/{model_id}/resolve/main/config.json")
    cfgd = cfg.get("data") or {}
    text_cfg = cfgd.get("text_config") or {}
    return {
        "requested_id": model_id,
        "exists": info["status"] == 200,
        "api_status": info["status"],
        "api_error": info.get("error"),
        "gated": data.get("gated"),
        "license_tags": [t for t in data.get("tags", []) if t.startswith("license")],
        "architectures": (data.get("config") or {}).get("architectures"),
        "config_json_status": cfg["status"],
        "text_config_summary": {
            "model_type": text_cfg.get("model_type"),
            "hidden_size": text_cfg.get("hidden_size"),
            "num_hidden_layers": text_cfg.get("num_hidden_layers"),
            "full_attention_interval": text_cfg.get("full_attention_interval"),
            "layer_types": text_cfg.get("layer_types"),
            "vocab_size": text_cfg.get("vocab_size"),
        },
    }


def cat_split(split: str, category: str, n: int) -> list:
    """Episodes from the split seed range; subtype cycles deterministically
    for balanced subtype counts (barge_in x3, silent_monitor x2)."""
    start = SPLIT_SEED_STARTS[split]
    cycle = None
    if category == "barge_in":
        cycle = list(BARGE_SUBTYPES)
    elif category == "silent_monitor":
        cycle = ["anomaly", "idle_only"]
    out = []
    for i in range(n):
        sub = cycle[i % len(cycle)] if cycle else None
        out.append(generate_openended_episode(start + i, split, category, subtype=sub))
    return out


def _agg(scores) -> dict:
    return summarize_scores(scores)


def _latency_stats(values) -> dict:
    vals = [v for v in values if v is not None]
    if not vals:
        return {"n": 0, "mean": None, "median": None, "max": None}
    return {"n": len(vals), "mean": float(np.mean(vals)),
            "median": float(np.median(vals)), "max": int(max(vals)),
            "values_ticks": [int(v) for v in vals]}


def save_demo_checkpoint(stream_model, probes: dict, out_dir, meta: dict) -> dict:
    """Persist what the live demo runtime needs: LoRA adapter, channel
    offsets and the interruption probe (the Phase-4 run kept these in the
    ephemeral Colab session, so the demo could only replay until now)."""
    from pathlib import Path
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    ad = stream_model.stream_adapter
    torch.save({"event_vec": ad.event_vec.detach().cpu(),
                "gen_vec": ad.gen_vec.detach().cpu()},
               str(root / "adapter_vecs.pt"))
    saved = {"adapter_vecs": True, "lora": False, "probe": False, "dir": str(root)}
    try:
        stream_model.backbone_outer.save_pretrained(str(root / "adapter"))
        saved["lora"] = True
    except Exception as exc:  # noqa: BLE001
        saved["lora_error"] = f"{type(exc).__name__}: {exc}"
    probe = probes.get("interruption_detected")
    if probe is not None:
        lin = probe["model"]
        torch.save({"weight": lin.weight.detach().cpu(),
                    "bias": lin.bias.detach().cpu(),
                    "mu": probe["mu"], "sd": probe["sd"]},
                   str(root / "probe_interruption.pt"))
        saved["probe"] = True
    (root / "ckpt-info.json").write_text(json.dumps(meta, indent=1))
    return saved


def _clean_record(rec: dict) -> dict:
    out = {k: v for k, v in rec.items()
           if k not in ("_hidden", "steps", "emissions", "per_tick_ms", "vram_mb_series")}
    return out


def run(args) -> dict:
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is unavailable")
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    started_all = time.perf_counter()

    print("verifying HF id ...", flush=True)
    verification = fetch_hf_verification(args.model_id)
    print(json.dumps({k: verification.get(k) for k in
                      ("requested_id", "exists", "gated", "license_tags", "architectures")}, indent=1), flush=True)
    if not verification["exists"]:
        raise RuntimeError(f"backbone id {args.model_id} not live on HF: {verification}")

    print("generating splits ...", flush=True)
    train_eps = {c: cat_split("train", c, args.train_per_cat)
                 for c in ("fact_update", "barge_in", "silent_monitor", "distractor")}
    val_eps = {c: cat_split("val", c, args.val_per_cat) for c in train_eps}
    test_eps = {
        "fact_update": cat_split("test", "fact_update", args.test_fact),
        "barge_in": cat_split("test", "barge_in", args.test_barge),
        "silent_monitor": cat_split("test", "silent_monitor", args.test_monitor),
        "distractor": cat_split("test", "distractor", args.test_distractor),
        "long_horizon": cat_split("test", "long_horizon", args.test_long),
    }
    disjoint = split_disjointness_report()
    assert all(not v for v in disjoint["entity_overlaps"].values()), disjoint["entity_overlaps"]
    assert all(not any(v.values()) for v in disjoint["phrasing_overlaps"].values())
    train_all = [e for c in train_eps.values() for e in c]
    val_all = [e for c in val_eps.values() for e in c]
    test_all = [e for c in test_eps.values() for e in c]
    print(f"train {len(train_all)} val {len(val_all)} test {len(test_all)}", flush=True)

    print(f"loading backbone {args.model_id} ...", flush=True)
    backbone, tokenizer = load_backbone(args.model_id, device=device, dtype=args.dtype)
    stream_model = StreamingSLM(backbone)
    apply_lora(stream_model, rank=16)
    adapter = attach_adapter(stream_model)
    # Phase 1 projector/head are unused in Phase 4: freeze explicitly.
    for group in (stream_model.projector, stream_model.head):
        for p in group.parameters():
            p.requires_grad_(False)
    stream_model.tick_embedding.requires_grad_(False)
    stream_model = stream_model.to(device)
    ids = resolve_special_ids(tokenizer)
    print(f"special ids: {ids}; eos={tokenizer.eos_token_id}", flush=True)
    n_backbone_params = int(sum(p.numel() for p in backbone.parameters()))
    print(f"backbone params={n_backbone_params} class={type(backbone).__name__}", flush=True)

    print("tokenising train/val ...", flush=True)
    train_pos = [build_positions(e, tokenizer, ids) for e in train_all]
    val_pos = [build_positions(e, tokenizer, ids) for e in val_all]
    lens = [len(p["token_ids"]) for p in train_pos]
    print(f"train positions len mean={np.mean(lens):.1f} max={max(lens)}", flush=True)

    print(f"training LoRA r16 + adapter (epochs={args.epochs}) ...", flush=True)
    train_info = train_openended(stream_model, train_pos, val_pos, device,
                                 epochs=args.epochs, lr=args.lr,
                                 batch_size=args.batch_size, seed=args.seed)
    stream_model.eval()
    print(f"trained: best_epoch={train_info['best_epoch']} val_tf={train_info['best_val_tf_loss']:.4f} "
          f"wall={train_info['wall_time_s']:.1f}s skipped={train_info['skipped_nonfinite_batches']}", flush=True)

    # ---- streaming test eval -------------------------------------------------
    print("streaming test eval ...", flush=True)
    t0 = time.perf_counter()
    streaming_records = []
    streaming_by_seed = {}
    for ep in test_all:
        is_long = ep.category == "long_horizon"
        rec = stream_eval_openended(stream_model, ep, tokenizer, ids, device,
                                     mode="streaming", want_hidden=True, measure=is_long)
        streaming_records.append(rec)
        streaming_by_seed[(ep.seed, ep.category)] = rec
        if len(streaming_records) % 20 == 0:
            print(f"  streaming {len(streaming_records)}/{len(test_all)} ({time.perf_counter()-t0:.0f}s) seed={ep.seed}", flush=True)
    streaming_s = time.perf_counter() - t0
    stream_scores_by_cat = _agg([r["score"] for r in streaming_records])
    print(f"streaming done {streaming_s:.1f}s: {json.dumps(stream_scores_by_cat)[:600]}", flush=True)

    # scheduled arrival ticks (streaming schedule) for baseline latency math
    sched_arrival = {(r["seed"], r["category"]): r["arrival_tick"] for r in streaming_records}

    # ---- turn-based baseline (subset) ---------------------------------------
    turn_records = []
    if not args.skip_turnbased:
        print("turn-based baseline ...", flush=True)
        subset = []
        for c, eps in test_eps.items():
            subset.extend(eps[:args.baseline_per_cat] if c != "long_horizon" else eps[:1])
        for ep in subset:
            rec = stream_eval_openended(stream_model, ep, tokenizer, ids, device,
                                        mode="turnbased", want_hidden=False, measure=False)
            # latency vs the scheduled (streaming) arrival tick
            sched = sched_arrival.get((ep.seed, ep.category))
            first_post = rec.get("first_post_event_emission_tick")
            rec["latency_vs_scheduled_arrival_ticks"] = (
                int(first_post - sched) if (sched is not None and first_post is not None) else None)
            rec["stale_tokens_emitted_while_withheld"] = int(
                sum(1 for e in rec["emissions"] if e["role"] == "gen_b_stale"))
            turn_records.append(rec)
        print(f"turnbased done: {json.dumps(_agg([r['score'] for r in turn_records]))[:500]}", flush=True)

    # ---- polling baseline (subset) -------------------------------------------
    poll_records = []
    if not args.skip_polling:
        print("polling baseline ...", flush=True)
        subset = []
        for c, eps in test_eps.items():
            subset.extend(eps[:args.polling_per_cat] if c != "long_horizon" else eps[:1])
        for ep in subset:
            K = args.poll_interval_long if ep.category == "long_horizon" else args.poll_interval
            rec = polling_eval_openended(stream_model, ep, tokenizer, ids, device, K=K)
            poll_records.append(rec)
        print(f"polling done: {json.dumps(_agg([r['score'] for r in poll_records]))[:500]}", flush=True)

    # ---- long-horizon analysis + uncapped ablation ----------------------------
    long_analysis = {}
    for ep in test_eps["long_horizon"]:
        rec = streaming_by_seed[(ep.seed, ep.category)]
        ms = rec.get("per_tick_ms") or []
        vram = rec.get("vram_mb_series") or []
        def _seg_stats(series, k=100):
            if len(series) < 2 * k:
                return {"n": len(series)}
            first = series[:k]; last = series[-k:]
            return {"n": len(series), "first100_mean": float(np.mean(first)),
                    "last100_mean": float(np.mean(last)),
                    "ratio_last_first": float(np.mean(last) / np.mean(first)) if np.mean(first) else None,
                    "first100_median": float(np.median(first)), "last100_median": float(np.median(last))}
        long_analysis[str(ep.seed)] = {
            "ticks_fed": rec["ticks_fed"], "score": rec["score"],
            "ms_per_tick": _seg_stats(ms),
            "vram_mb": _seg_stats(vram),
            "vram_first_mean_mb": float(np.mean(vram[:10])) if vram else None,
            "vram_last_mean_mb": float(np.mean(vram[-10:])) if vram else None,
            "window_tokens": PRIMARY_WINDOW_TOKENS,
            "queued_note": "bounded: full-attn KV capped at 256; linear layers O(1) recurrent state",
        }
    ablation = None
    if not args.skip_ablation and test_eps["long_horizon"]:
        print("uncapped long-horizon ablation ...", flush=True)
        ep0 = test_eps["long_horizon"][0]
        rec_u = stream_eval_openended(stream_model, ep0, tokenizer, ids, device,
                                      mode="streaming", window=None, want_hidden=False, measure=True)
        ms = rec_u.get("per_tick_ms") or []
        vram = rec_u.get("vram_mb_series") or []
        ablation = {"seed": ep0.seed, "ticks_fed": rec_u["ticks_fed"], "score": rec_u["score"],
                    "ms_first100_mean": float(np.mean(ms[:100])) if ms else None,
                    "ms_last100_mean": float(np.mean(ms[-100:])) if ms else None,
                    "vram_first_mb": float(np.mean(vram[:10])) if vram else None,
                    "vram_last_mb": float(np.mean(vram[-10:])) if vram else None,
                    "note": "same episode, window=None (unbounded full-attention KV)"}

    # ---- probes ---------------------------------------------------------------
    print("brain monitor probes ...", flush=True)
    probe_records_by_seed = {(r["seed"], r["category"]): _clean_record(r) for r in streaming_records}
    probe_train_eps = [e for c in train_eps.values() for e in c[:args.probe_train_per_cat]]
    probe_val_eps = [e for c in val_eps.values() for e in c[:args.probe_val_per_cat]]
    probe_test_eps = [e for cname, c in test_eps.items() if cname != "long_horizon"
                      for e in c[:args.probe_test_per_cat]]
    probe_train = collect_tf_hidden(stream_model, probe_train_eps, tokenizer, ids, device)
    probe_val = collect_tf_hidden(stream_model, probe_val_eps, tokenizer, ids, device)
    probe_test = collect_tf_hidden(stream_model, probe_test_eps, tokenizer, ids, device)
    probe_sink: dict = {}
    probes_result = train_and_evaluate_probes4(probe_train, probe_val, probe_test, device=device,
                                               streaming_records_by_seed=probe_records_by_seed,
                                               probe_sink=probe_sink)
    print(f"probe test: {json.dumps(probes_result['test'])[:800]}", flush=True)
    ckpt_info = None
    if getattr(args, "save_dir", None):
        ckpt_info = save_demo_checkpoint(
            stream_model, probe_sink, args.save_dir,
            {"model_id": args.model_id, "dtype": args.dtype,
             "window_tokens": PRIMARY_WINDOW_TOKENS,
             "trainable_params": int(train_info.get("trainable_param_count", 0)),
             "best_epoch": train_info.get("best_epoch"),
             "note": "saved for continuous_slm.demo live runtime"})
        print(f"demo checkpoint: {ckpt_info}", flush=True)

    # ---- summaries --------------------------------------------------------------
    def _mode_summary(records):
        by_cat: dict[str, list] = {}
        for r in records:
            by_cat.setdefault(r["category"], []).append(r)
        out = {}
        flops_per_token = 2.0 * n_backbone_params
        for c, recs in by_cat.items():
            toks = []
            for r in recs:
                comp = r.get("compute") or {}
                if r["mode"] == "polling":
                    toks.append(comp.get("tokens_processed", 0))
                else:
                    toks.append(comp.get("forwards", r.get("ticks_fed", 0)))
            out[c] = {
                "scores": _agg([r["score"] for r in recs]),
                "n": len(recs),
                "post_event_latency_ticks": _latency_stats(
                    [r.get("post_event_latency_ticks") for r in recs]),
                "latency_vs_scheduled_arrival_ticks": _latency_stats(
                    [r.get("latency_vs_scheduled_arrival_ticks",
                           r.get("knowledge_latency_ticks")) for r in recs]),
                "alert_latency_from_anomaly_end_ticks": _latency_stats(
                    [r.get("alert_latency_from_anomaly_end_ticks") for r in recs]),
                "false_alarms_total": int(sum(r.get("false_alarms", 0) for r in recs)),
                "stale_claims_total": int(sum(r["score"].get("stale_count", 0) for r in recs)),
                "tokens_processed_total": int(sum(toks)),
                "approx_flops_total": float(sum(toks) * flops_per_token),
                "wall_s_total": float(sum((r.get("compute") or {}).get("wall_s", 0.0) for r in recs)),
            }
        return out

    summaries = {
        "streaming": _mode_summary(streaming_records),
        "turnbased": _mode_summary(turn_records),
        "polling": _mode_summary(poll_records),
    }

    # ---- replay export ------------------------------------------------------------
    print("building replay ...", flush=True)
    replay = _build_replay(streaming_records, test_all, args.replay_per_cat)
    replay_path = Path(args.replay_out)
    replay_path.parent.mkdir(parents=True, exist_ok=True)
    replay_text = json.dumps(replay, separators=(",", ":"))
    replay_path.write_text(replay_text + "\n")
    replay_bytes = replay_path.stat().st_size
    print(f"replay {replay_bytes} bytes", flush=True)

    transcripts = []
    for rec in streaming_records:
        transcripts.append(_clean_record(rec))
    import transformers
    metrics = {
        "phase": "4",
        "benchmark": "true open-ended full-duplex English (event/barge-in stream interleaved with free generation) vs turn-based and polling baselines; Qwen3.5-2B instruct + rank-16 LoRA + dual-channel stream adapter, KV cap 256",
        "hf_verification": verification,
        "backbone": {
            "brief_model_id": BRIEF_MODEL_ID,
            "chosen_model_id": args.model_id,
            "dtype": args.dtype,
            "lora": {"rank": 16, "alpha": 32, "targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                     "note": "always-on per Phase 4 spec (Phase 2 rank-8 trigger rule superseded; see report caveats)"},
            "adapter": "DualChannelAdapter: learned event_vec/gen_vec added to token embeddings per position channel; frozen Phase-1 projector/head unused in Phase 4",
            "bounded_state": "sink(4)+rolling cap 256 tokens on the 6 full-attention layers' KV; 18 linear-attention layers carry fixed-size O(1) recurrent state (never trimmed)",
            "hybrid_state_note": "18/24 linear-attention + 6/24 full-attention (full_attention_interval=4)",
            "params_total_backbone": n_backbone_params,
            "special_token_ids": ids,
            "idle_convention": "silent ticks emit the single Qwen token ' idle' (id in special_token_ids.idle), rendered <idle> in transcripts; it is never shown to the user as text",
        },
        "environment": {
            "device": device,
            "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" and torch.cuda.is_available() else None,
            "torch": torch.__version__, "transformers": transformers.__version__,
        },
        "data": {
            "seed_starts": dict(SPLIT_SEED_STARTS),
            "counts": {"train_per_cat_1_4": len(train_all) // 4 if train_all else 0,
                       "train_total": len(train_all), "val_total": len(val_all),
                       "test": {c: len(v) for c, v in test_eps.items()}},
            "train_positions_len": {"mean": float(np.mean(lens)) if lens else None, "max": int(max(lens)) if lens else None},
            "disjointness": disjoint,
            "split_construction": ("seed ranges train[700000,..) val[800000,..) test[900000,..); "
                                   "entity pools + phrasing templates are disjoint literal lists per split "
                                   "(computed overlaps in disjointness); subtype cycles balance barge/monitor subtypes"),
        },
        "training": train_info,
        "results_by_mode": summaries,
        "streaming_scores_by_category": stream_scores_by_cat,
        "streaming_eval_wall_s": float(streaming_s),
        "long_horizon": long_analysis,
        "long_horizon_uncapped_ablation": ablation,
        "brain_monitor_probes": probes_result,
        "rubric": {
            "description": ("deterministic rule-based rubric (no LLM judge): lexical presence of the new fact/value in post-event text + "
                            "sentence-level stale-claim check (old value asserted without correction framing) + subtype checks "
                            "(code fence/print for Python, <=35 words & 1 sentence for one-liner, keyword/leak check for distractor, "
                            "alert value+entity for silent monitor). See openended.score_episode_text."),
            "correction_markers": "changed from/was/previously/instead/in place of/would have/replaces/now/not/no longer/...",
        },
        "baselines": {
            "turnbased": "same adapted weights; mid event withheld until the current generation segment ends (stale gen_b_stale emitted), then delivered; latency measured vs scheduled arrival tick",
            "polling": f"same adapted weights; transcript re-forwarded every K ticks (K={args.poll_interval}, long_horizon K={args.poll_interval_long}); tokens_processed counts re-forward positions + step feeds; FLOPs proxy = 2*params*tokens_processed",
            "subset_sizes": {"turnbased_per_cat": args.baseline_per_cat, "polling_per_cat": args.polling_per_cat},
        },
        "transcripts": transcripts,
        "turnbased_records": [_clean_record(r) for r in turn_records],
        "polling_records": [_clean_record(r) for r in poll_records],
        "demo_checkpoint": ckpt_info,
        "replay": {"path": str(replay_path), "bytes": int(replay_bytes),
                   "episodes": int(len(replay.get("episodes", [])))},
        "wall_time_s": float(time.perf_counter() - started_all),
    }
    return metrics


def _build_replay(streaming_records, test_all, per_cat: int) -> dict:
    by_seed = {(r["seed"], r["category"]): r for r in streaming_records}
    ep_by_seed = {(e.seed, e.category): e for e in test_all}
    chosen = []
    counts: dict[str, int] = {}
    for ep in test_all:
        c = ep.category
        if counts.get(c, 0) < per_cat:
            chosen.append(ep)
            counts[c] = counts.get(c, 0) + 1
    rows = []
    for ep in chosen:
        rec = by_seed.get((ep.seed, ep.category))
        if rec is None:
            continue
        hidden = rec.get("_hidden")
        is_long = ep.category == "long_horizon"
        steps = []
        # teacher event texts by role order for annotation
        ev_texts = {}
        for seg in ep.segments:
            if seg.kind == "event":
                ev_texts.setdefault(seg.role, []).append(seg.text)
        ev_counter: dict[str, int] = {}
        ev_by_span = {}
        for ev in rec["events"]:
            role = ev["role"]
            idx = ev_counter.get(role, 0)
            ev_counter[role] = idx + 1
            texts = ev_texts.get(role, [])
            ev_by_span[(ev["start_tick"], ev["end_tick"])] = {
                "role": role, "start_tick": ev["start_tick"], "end_tick": ev["end_tick"],
                "text": texts[idx] if idx < len(texts) else ""}
        for st in rec["steps"]:
            row = {"tick": int(st["tick"]),
                   "channel": "event" if st["channel"] == 0 else "gen",
                   "role": st["role"], "input_text": st["input_text"],
                   "emitted_text": st["emitted_text"]}
            if hidden is not None and (not is_long or st["tick"] % 10 == 0):
                h = hidden[st["tick"]]
                idxs = list(range(0, len(h), 64))
                row["hidden_subsample_stride64"] = [round(float(h[i]), 3) for i in idxs]
            steps.append(row)
        rows.append({
            "seed": int(ep.seed), "split": ep.split, "category": ep.category,
            "subtype": ep.subtype, "meta": {k: v for k, v in ep.meta.items() if k != "distractor_strs"},
            "distractor_strs": ep.meta.get("distractor_strs", []),
            "events": list(ev_by_span.values()),
            "gen_texts": rec["gen_texts"], "score": rec["score"],
            "false_alarm_ticks": rec["false_alarm_ticks"],
            "arrival_tick": rec["arrival_tick"],
            "first_post_event_emission_tick": rec["first_post_event_emission_tick"],
            "steps": steps,
        })
    return {
        "format": "continuous-slm phase4 replay v1",
        "tick_hz_simulated": 10,
        "backbone_note": ("per-tick: channel (event/gen), role, input token text, emitted (predicted-next) token text; "
                          "hidden_subsample_stride64 = final hidden dims [0,64,...] (long_horizon: every 10th tick); "
                          "events carry tick ranges + teacher event text"),
        "episodes": rows,
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-id", default=BRIEF_MODEL_ID)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", default="float16")
    p.add_argument("--train-per-cat", type=int, default=128)
    p.add_argument("--val-per-cat", type=int, default=32)
    p.add_argument("--test-fact", type=int, default=40)
    p.add_argument("--test-barge", type=int, default=48)
    p.add_argument("--test-monitor", type=int, default=40)
    p.add_argument("--test-distractor", type=int, default=40)
    p.add_argument("--test-long", type=int, default=2)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--baseline-per-cat", type=int, default=16)
    p.add_argument("--polling-per-cat", type=int, default=12)
    p.add_argument("--poll-interval", type=int, default=20)
    p.add_argument("--poll-interval-long", type=int, default=200)
    p.add_argument("--probe-train-per-cat", type=int, default=24)
    p.add_argument("--probe-val-per-cat", type=int, default=8)
    p.add_argument("--probe-test-per-cat", type=int, default=8)
    p.add_argument("--replay-per-cat", type=int, default=6)
    p.add_argument("--skip-turnbased", action="store_true")
    p.add_argument("--skip-polling", action="store_true")
    p.add_argument("--skip-ablation", action="store_true")
    p.add_argument("--out", default="reports/metrics-phase4-openended.json")
    p.add_argument("--replay-out", default="reports/replay-phase4-openended.json")
    p.add_argument("--save-dir", default=None,
                   help="persist LoRA adapter + channels + interruption probe for the demo")
    args = p.parse_args(argv)

    metrics = run(args)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(_round(metrics), indent=1) + "\n")
    print("=== PHASE4 SUMMARY ===", flush=True)
    print(json.dumps({
        "streaming_scores": metrics["streaming_scores_by_category"],
        "by_mode": {m: {c: v["scores"] for c, v in cats.items()} for m, cats in metrics["results_by_mode"].items()},
        "probe_test": metrics["brain_monitor_probes"]["test"],
        "long_horizon": metrics["long_horizon"],
        "wall_time_s": metrics["wall_time_s"],
        "replay_bytes": metrics["replay"]["bytes"],
    }, indent=1)[:6000], flush=True)
    print(f"wrote {out_path}", flush=True)
    print("BENCHMARK4_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
