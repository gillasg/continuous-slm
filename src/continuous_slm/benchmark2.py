"""Phase 2-3 benchmark runner: Qwen3.5-2B-Base full-duplex pivot benchmark.

Runs, on one foreground Colab L4 execution:
  1. HF id/config/license verification for the brief's backbone and SAE ids
     (documenting the actual ids used).
  2. Joint retraining of projector/head (+pivot LM steering) on the Phase 1
     sensory task and the new pivot task; rank-8 LoRA only under the
     pre-registered Phase 1 trigger (see phase2.train_joint).
  3. Phase 1 task re-evaluation (streaming, window sweep) + fair supervised
     logit-choice polling baseline (no free generation).
  4. Full-duplex pivot benchmark: TF logit-choice + free-greedy emission,
     pivot latency/accuracy, non-pivot controls; supervised polling pivot
     analogue with poll-quantized world knowledge.
  5. Brain monitor: SAE compatibility verdict + hooked SAE subset analysis
     (if compatible) and linear probes on residual-stream hidden states.
  6. Replay JSON export (<10 MB) and metrics-phase2.json.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch

from .benchmark import streaming_evaluate, time_streaming
from .generator import (TEST_SEED_START, TRAIN_SEED_START, VAL_SEED_START,
                        make_split, splits_are_disjoint)
from .metrics import summarize
from .model import StreamingSLM, load_backbone
from .monitor import analyze_sae_activations, sae_compatibility_verdict, train_and_evaluate_probes
from .phase2 import (PRIMARY_WINDOW_TOKENS, collect_hidden_bundle,
                     fact_token_id_list, run_sae_pivot_subset,
                     stream_pivot_episode, template_word_ids, train_joint)
from .pivot import (PIVOT_TEST_SEED_START, PIVOT_TRAIN_SEED_START,
                    PIVOT_VAL_SEED_START, make_pivot_split,
                    pivot_splits_are_disjoint, summarize_pivot_records)
from .supervised import (evaluate_pivot_supervised_polling,
                         evaluate_supervised_polling, resolve_label_token_ids)

BRIEF_MODEL_ID = "Qwen/Qwen3.5-2B"
ACTUAL_MODEL_ID = "Qwen/Qwen3.5-2B-Base"
BRIEF_SAE_ID = "Qwen/SAE-Res-Qwen3.5-2B-Base-W32K"
ACTUAL_SAE_ID = "Qwen/SAE-Res-Qwen3.5-2B-Base-W32K-L0_50"


def _round(obj, ndigits: int = 4):
    if isinstance(obj, float):
        return round(obj, ndigits)
    if isinstance(obj, dict):
        return {k: _round(v, ndigits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_round(v, ndigits) for v in obj]
    return obj


def _hf_get_json(url: str):
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            return {"status": int(r.status), "data": json.loads(r.read().decode("utf-8"))}
    except Exception as exc:  # noqa: BLE001 - recorded, not fatal
        return {"status": None, "error": f"{type(exc).__name__}: {exc}", "data": None}


def fetch_hf_verification() -> dict:
    """Verify brief vs actual HF ids for backbone and SAE (network)."""
    out = {}
    for label, mid in [("brief_backbone", BRIEF_MODEL_ID), ("actual_backbone", ACTUAL_MODEL_ID),
                       ("brief_sae", BRIEF_SAE_ID), ("actual_sae", ACTUAL_SAE_ID)]:
        info = _hf_get_json(f"https://huggingface.co/api/models/{mid}")
        data = info.get("data") or {}
        cfg = _hf_get_json(f"https://huggingface.co/{mid}/resolve/main/config.json")
        out[label] = {
            "requested_id": mid,
            "exists": info["status"] == 200,
            "api_status": info["status"],
            "api_error": info.get("error"),
            "gated": data.get("gated"),
            "license_tags": [t for t in data.get("tags", []) if t.startswith("license")],
            "architectures": (data.get("config") or {}).get("architectures"),
            "config_json_status": cfg["status"],
            "config_json": cfg.get("data"),
        }
    return out


def _backbone_text_config_dict(model) -> dict:
    cfg = getattr(model, "config", None)
    if cfg is None:
        return {}
    d = cfg.to_dict() if hasattr(cfg, "to_dict") else {}
    return d


def build_stream_model(model_id, device, dtype, errors: list):
    try:
        backbone, tokenizer = load_backbone(model_id, device=device, dtype=dtype)
    except Exception as exc:
        errors.append(f"{model_id}: {type(exc).__name__}: {exc}")
        raise
    model = StreamingSLM(backbone)
    model.to(device)
    return model, tokenizer


def _outer_backbone_frozen(stream_model):
    """Outer backbone with any LoRA adapter disabled (fair baseline)."""
    outer = stream_model.backbone_outer
    if hasattr(outer, "disable_adapter"):
        try:
            outer.disable_adapter()
            return outer, True
        except Exception:
            pass
    return outer, False


def _enable_adapter(stream_model, disabled: bool):
    if disabled:
        outer = stream_model.backbone_outer
        if hasattr(outer, "enable_adapter"):
            try:
                outer.enable_adapter()
            except Exception:
                pass


def run(args) -> dict:
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is unavailable")
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    started_all = time.perf_counter()

    print("verifying HF ids/configs/licenses ...", flush=True)
    verification = fetch_hf_verification()
    print(json.dumps({k: {"exists": v["exists"], "id": v["requested_id"],
                          "license": v["license_tags"]} for k, v in verification.items()}, indent=1), flush=True)

    print("generating Phase 1 splits ...", flush=True)
    train_eps = make_split(args.train_episodes, TRAIN_SEED_START)
    val_eps = make_split(args.val_episodes, VAL_SEED_START)
    test_eps = make_split(args.test_episodes, TEST_SEED_START)
    assert splits_are_disjoint(args.train_episodes, args.val_episodes, args.test_episodes)
    print("generating pivot splits ...", flush=True)
    pivot_train = make_pivot_split(args.pivot_train_episodes, PIVOT_TRAIN_SEED_START)
    pivot_val = make_pivot_split(args.pivot_val_episodes, PIVOT_VAL_SEED_START)
    pivot_test = make_pivot_split(args.pivot_test_episodes, PIVOT_TEST_SEED_START)
    assert pivot_splits_are_disjoint(args.pivot_train_episodes, args.pivot_val_episodes,
                                     args.pivot_test_episodes)
    pivot_test_stats = {
        "episodes": len(pivot_test),
        "pivot": int(sum(1 for e in pivot_test if e.is_pivot)),
        "control": int(sum(1 for e in pivot_test if not e.is_pivot)),
        "ticks_total": int(sum(e.ticks for e in pivot_test)),
    }
    print(f"pivot test: {pivot_test_stats}", flush=True)

    load_errors: list[str] = []
    print(f"loading backbone {args.model_id} ...", flush=True)
    stream_model, tokenizer = build_stream_model(args.model_id, device, args.dtype, load_errors)
    text_cfg = _backbone_text_config_dict(getattr(stream_model, "_inner", None) or stream_model.backbone_outer)
    if not text_cfg:
        text_cfg = _backbone_text_config_dict(stream_model.backbone_outer)
    print(f"backbone loaded: hidden={text_cfg.get('hidden_size')} layers={text_cfg.get('num_hidden_layers')} "
          f"vocab={text_cfg.get('vocab_size')} type={type(stream_model.backbone_outer).__name__}", flush=True)

    word_ids = template_word_ids(tokenizer)
    fact_ids = fact_token_id_list(word_ids)
    print(f"fact token ids: {dict(zip(['north','south','east','west'], fact_ids))}", flush=True)

    print(f"training joint head-only arm (epochs={args.epochs}) ...", flush=True)
    train_info = train_joint(
        stream_model, train_eps, val_eps, pivot_train, pivot_val, word_ids, fact_ids,
        device, epochs=args.epochs, lr=args.lr, batch_size=args.batch_size, seed=args.seed)
    arms = {"head_only": {"train": train_info}}
    chosen = stream_model
    chosen_info = train_info

    if train_info["lora_triggered"] and not args.skip_lora:
        print("pre-registered LoRA trigger FIRED (val macro-F1 < 0.85); training rank-8 LoRA arm ...", flush=True)
        try:
            from .model import apply_rank8_lora
            lora_model, _tok = build_stream_model(args.model_id, device, args.dtype, load_errors)
            apply_rank8_lora(lora_model, rank=8)
            lora_info = train_joint(
                lora_model, train_eps, val_eps, pivot_train, pivot_val, word_ids, fact_ids,
                device, epochs=args.epochs, lr=args.lr, batch_size=args.batch_size, seed=args.seed)
            lora_model.eval()
            arms["lora_rank8"] = {"train": lora_info, "triggered": True}
            if lora_info["best_combined_score"] > train_info["best_combined_score"]:
                chosen, chosen_info = lora_model, lora_info
                arms["selected_arm"] = "lora_rank8"
            else:
                arms["selected_arm"] = "head_only"
        except Exception as exc:  # noqa: BLE001 - head-only result must survive
            arms["lora_rank8"] = {"triggered": True, "error": f"{type(exc).__name__}: {exc}"}
            arms["selected_arm"] = "head_only"
            print(f"LoRA arm failed ({exc!r}); keeping head-only arm", flush=True)
    else:
        arms["selected_arm"] = "head_only"
        arms["lora_rank8"] = {
            "triggered": False,
            "reason": (f"restored head-only val macro-F1 {train_info['final_val_p1_macro_f1']:.4f} "
                       f">= {train_info['lora_trigger_val_macro_f1']} (pre-registered rule)"
                       if not args.skip_lora else "--skip-lora passed"),
        }
    chosen.eval()
    print(f"selected arm: {arms['selected_arm']}", flush=True)

    # ---- Phase 1 task on the new backbone ---------------------------------
    print("Phase 1 task: streaming eval on test episodes ...", flush=True)
    t0 = time.perf_counter()
    stream_result = streaming_evaluate(chosen, test_eps, window=PRIMARY_WINDOW_TOKENS)
    stream_eval_s = time.perf_counter() - t0
    print(f"streaming macro-F1={stream_result['per_tick']['macro_f1']:.4f} acc={stream_result['per_tick']['accuracy']:.4f} ({stream_eval_s:.1f}s)", flush=True)

    sweep_eps = test_eps[:args.window_sweep_episodes]
    window_sweep = {}
    for w in (8, 16, 64):
        res = streaming_evaluate(chosen, sweep_eps, window=w)
        window_sweep[str(w)] = {
            "episodes": len(sweep_eps),
            "accuracy": res["per_tick"]["accuracy"],
            "macro_f1": res["per_tick"]["macro_f1"],
            "per_class_f1": res["per_tick"]["per_class_f1"],
            "false_alarm_rate": res["per_tick"]["false_alarm_rate"],
            "act_event_recall": res["per_event"]["act_event_recall"],
            "alert_event_recall": res["per_event"]["alert_event_recall"],
        }
        print(f"window sweep {w}: macro-F1={res['per_tick']['macro_f1']:.4f}", flush=True)
    timing_eps = test_eps[:max(1, args.timing_episodes)]
    stream_timing = time_streaming(chosen, timing_eps, device, window=PRIMARY_WINDOW_TOKENS)

    supervised_p1 = None
    if not args.skip_polling:
        print("supervised logit-choice polling (Phase 1 task) ...", flush=True)
        label_ids = resolve_label_token_ids(tokenizer, ("idle", "act", "alert"))
        outer, adapter_disabled = _outer_backbone_frozen(chosen)
        supervised_p1 = evaluate_supervised_polling(
            outer, tokenizer, test_eps[:args.baseline_episodes], device=device,
            poll_interval=args.poll_interval, label_token_ids=label_ids)
        _enable_adapter(chosen, adapter_disabled)
        print(f"supervised polling macro-F1={supervised_p1['per_tick']['macro_f1']:.4f} (Phase 1 subset)", flush=True)

    # ---- Pivot benchmark ----------------------------------------------------
    print("pivot benchmark: teacher-forced streaming pass ...", flush=True)
    t0 = time.perf_counter()
    tf_records, tf_hidden = [], []
    for ep in pivot_test:
        rec, hid = stream_pivot_episode(chosen, ep, word_ids, fact_ids, tokenizer=tokenizer,
                                        mode="teacher", device=device)
        tf_records.append(rec)
        tf_hidden.append(hid)
    tf_elapsed = time.perf_counter() - t0
    print(f"TF pass done {tf_elapsed:.1f}s", flush=True)

    print("pivot benchmark: free-greedy streaming pass ...", flush=True)
    t0 = time.perf_counter()
    free_records = []
    for ep in pivot_test:
        rec, _ = stream_pivot_episode(chosen, ep, word_ids, fact_ids, tokenizer=tokenizer,
                                      mode="free", device=device)
        free_records.append(rec)
    free_elapsed = time.perf_counter() - t0
    pivot_summary = summarize_pivot_records(tf_records, free_records)
    pivot_summary["compute"] = {
        "episodes": len(pivot_test),
        "ticks_total": int(sum(e.ticks for e in pivot_test)),
        "teacher_forced_elapsed_s": float(tf_elapsed),
        "free_greedy_elapsed_s": float(free_elapsed),
        "streaming_steps_per_s_tf": float(sum(e.ticks for e in pivot_test) / tf_elapsed) if tf_elapsed else 0.0,
        "note": "1 forward per tick; word tokens emitted at token ticks, world state injected at world ticks in the same step stream",
    }
    print(json.dumps({k: pivot_summary[k] for k in ("teacher_forced", "free_greedy", "internal_and_emitted_latency") if k in pivot_summary}, indent=1)[:3000], flush=True)

    pivot_polling = None
    if not args.skip_polling:
        print("supervised polling pivot analogue ...", flush=True)
        outer, adapter_disabled = _outer_backbone_frozen(chosen)
        pivot_polling = evaluate_pivot_supervised_polling(
            outer, tokenizer, pivot_test, device=device, poll_interval=args.poll_interval)
        _enable_adapter(chosen, adapter_disabled)
        print(f"pivot polling: {pivot_polling['per_group']}", flush=True)

    # ---- Brain monitor: linear probes --------------------------------------
    print("brain monitor: collecting residual bundles for probes ...", flush=True)
    probe_train = [collect_hidden_bundle(chosen, ep, word_ids, device)
                   for ep in pivot_train[:args.probe_train_episodes]]
    probe_val = [collect_hidden_bundle(chosen, ep, word_ids, device)
                 for ep in pivot_val[:args.probe_val_episodes]]
    probe_test = [collect_hidden_bundle(chosen, ep, word_ids, device)
                  for ep in pivot_test[:args.probe_test_episodes]]
    probes_result = train_and_evaluate_probes(probe_train, probe_val, probe_test, device=device)
    print(f"probe test current_fact acc={probes_result['test']['current_fact']}", flush=True)

    # ---- Brain monitor: SAE --------------------------------------------------
    sae_cfg_json = (verification.get("actual_sae", {}).get("config_json") or {})
    sae_verdict = sae_compatibility_verdict(
        text_cfg, sae_cfg_json, BRIEF_SAE_ID, ACTUAL_SAE_ID,
        exact_id_exists=bool(verification.get("brief_sae", {}).get("exists")))
    sae_result = {"verdict": sae_verdict, "hook_run": False}
    sae_records_by_seed: dict[int, dict] = {}
    if sae_verdict["compatible"] and not args.skip_sae:
        try:
            from huggingface_hub import hf_hub_download
            print(f"downloading SAE layer {args.sae_layer} from {ACTUAL_SAE_ID} ...", flush=True)
            path = hf_hub_download(ACTUAL_SAE_ID, f"layer{args.sae_layer}.sae.pt")
            sae_tensors = torch.load(path, map_location="cpu")
            # torch.load may return dict directly
            if not isinstance(sae_tensors, dict):
                raise RuntimeError(f"unexpected SAE payload type {type(sae_tensors)}")
            sae_tensors["k"] = int(sae_cfg_json.get("k", 50))
            subset = []
            for ep in pivot_test:
                if ep.is_pivot:
                    subset.append(ep)
                if len(subset) >= args.sae_episodes:
                    break
            # include a few controls if available and subset short
            if len(subset) < 4:
                subset = list(pivot_test[:args.sae_episodes])
            print(f"SAE hook pass on {len(subset)} pivot episodes (layer {args.sae_layer}) ...", flush=True)
            sae_records = run_sae_pivot_subset(
                chosen, subset, word_ids, fact_ids, sae_tensors,
                layer_idx=args.sae_layer, tokenizer=tokenizer, device=device)
            sae_analysis = analyze_sae_activations(sae_records)
            for r in sae_records:
                sae_records_by_seed[r["episode"].seed] = r
            sae_result = {
                "verdict": sae_verdict,
                "hook_run": True,
                "layer": int(args.sae_layer),
                "sae_files": f"layer{args.sae_layer}.sae.pt from {ACTUAL_SAE_ID}",
                "analysis": sae_analysis,
            }
            print(f"SAE top feature: {sae_analysis.get('top_features_post_vs_pre', [])[:1]}", flush=True)
        except Exception as exc:  # noqa: BLE001 - probes remain the fallback readout
            sae_result = {"verdict": sae_verdict, "hook_run": False,
                          "hook_error": f"{type(exc).__name__}: {exc}"}
            print(f"SAE hook failed ({exc!r}); linear probes are the readout", flush=True)
    else:
        sae_result["reason"] = ("SAE incompatible by config (see verdict)" if not sae_verdict["compatible"]
                                else "--skip-sae passed")

    # ---- Replay export -------------------------------------------------------
    print("building replay export ...", flush=True)
    replay = _build_replay(chosen, pivot_test[:args.replay_episodes], tf_records, tf_hidden,
                           sae_records_by_seed, test_eps[:4], tokenizer)
    replay_path = Path(args.replay_out)
    replay_path.parent.mkdir(parents=True, exist_ok=True)
    replay_text = json.dumps(replay, separators=(",", ":"))
    replay_path.write_text(replay_text + "\n")
    replay_bytes = replay_path.stat().st_size
    print(f"replay written: {replay_bytes} bytes -> {replay_path}", flush=True)
    if replay_bytes >= 10 * 1024 * 1024:
        print("WARNING: replay exceeds 10MB budget", flush=True)

    import transformers
    metrics = {
        "phase": "2-3",
        "benchmark": "full-duplex mid-sentence pivot (streaming world ticks while generating) vs supervised polling; backbone upgraded to Qwen3.5-2B-Base",
        "hf_verification": verification,
        "backbone": {
            "brief_model_id": BRIEF_MODEL_ID,
            "requested_model_id": args.model_id,
            "chosen_model_id": args.model_id,
            "brief_id_note": ("Qwen/Qwen3.5-2B exists but is the instruct "
                              "Qwen3_5ForConditionalGeneration release; the -Base "
                              "checkpoint with identical text config is the base model "
                              "of both the brief id and the SAE, so -Base is used and "
                              "recorded as the actual id."),
            "load_errors": load_errors,
            "dtype": args.dtype,
            "frozen": True,
            "text_config": {k: text_cfg.get(k) for k in
                            ("hidden_size", "num_hidden_layers", "num_attention_heads",
                             "num_key_value_heads", "intermediate_size", "vocab_size",
                             "head_dim", "model_type", "layer_types")},
            "hybrid_state_note": ("18/24 layers linear-attention (fixed-size recurrent/conv "
                                  "state), 6/24 full-attention (rolling KV cap applies); "
                                  "bounded-state claim is cap-on-full-attention + fixed recurrent state"),
            "word_token_ids": word_ids,
            "fact_token_ids": fact_ids,
        },
        "environment": {
            "device": device,
            "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" and torch.cuda.is_available() else None,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        },
        "data": {
            "phase1_seed_starts": {"train": TRAIN_SEED_START, "val": VAL_SEED_START, "test": TEST_SEED_START},
            "phase1_counts": {"train": len(train_eps), "val": len(val_eps), "test": len(test_eps)},
            "pivot_seed_starts": {"train": PIVOT_TRAIN_SEED_START, "val": PIVOT_VAL_SEED_START, "test": PIVOT_TEST_SEED_START},
            "pivot_counts": {"train": len(pivot_train), "val": len(pivot_val), "test": len(pivot_test)},
            "pivot_test_stats": pivot_test_stats,
        },
        "arms": arms,
        "selected_arm": arms["selected_arm"],
        "phase1_task_new_backbone": {
            "streaming_test": stream_result,
            "streaming_eval_elapsed_s": float(stream_eval_s),
            "window_sweep": window_sweep,
            "stream_compute": stream_timing,
            "primary_window_tokens": PRIMARY_WINDOW_TOKENS,
        },
        "supervised_polling_phase1_task": supervised_p1,
        "pivot_benchmark": pivot_summary,
        "pivot_supervised_polling": pivot_polling,
        "brain_monitor": {
            "sae": sae_result,
            "linear_probes": probes_result,
        },
        "replay": {
            "path": str(replay_path),
            "bytes": int(replay_bytes),
            "episodes": int(len(replay.get("pivot_episodes", []))),
            "note": "10Hz world stream (features/kind) + outputs (candidate logits, greedy) + subsampled internal features (hidden stride-64 sample; SAE top-10 where hooked)",
        },
        "wall_time_s": float(time.perf_counter() - started_all),
    }
    return metrics


def _build_replay(stream_model, pivot_eps, tf_records, tf_hidden, sae_by_seed,
                  phase1_eps, tokenizer) -> dict:
    rec_by_seed = {r["episode"].seed: r for r in tf_records}
    hid_by_seed = {}
    for ep, hid in zip([r["episode"] for r in tf_records], tf_hidden):
        hid_by_seed[ep.seed] = hid
    pivot_rows = []
    stride_idx = list(range(0, 2048, 64))  # 32-dim subsample at any d_model<=2048-safe grid
    for ep in pivot_eps:
        rec = rec_by_seed.get(ep.seed)
        if rec is None:
            continue
        hid = hid_by_seed.get(ep.seed)
        sae_rec = sae_by_seed.get(ep.seed)
        steps = []
        for sstep, srec in zip(ep.steps, rec["steps"]):
            row = {
                "tick": int(sstep.tick),
                "kind": sstep.kind,
                "features": [round(float(v), 4) for v in sstep.features.tolist()],
                "current_fact": int(sstep.current_fact),
                "original_fact": int(sstep.original_fact),
                "pivot_happened": bool(sstep.pivot_happened),
                "input_word": sstep.input_word,
                "candidate_fact_logits": [round(float(c), 3) for c in srec["candidate_logits"]],
                "candidate_choice": int(srec["candidate_choice"]),
                "greedy_word": srec["greedy_word"],
                "head_logits": [round(float(c), 3) for c in srec["head_logits"]],
            }
            if hid is not None:
                idxs = [i for i in stride_idx if i < hid.shape[1]]
                row["hidden_subsample_stride64"] = [round(float(hid[sstep.tick, i]), 3) for i in idxs]
            if sae_rec is not None:
                top_idx = sae_rec["topk_idx"][sstep.tick][:10]
                top_val = sae_rec["topk_val"][sstep.tick][:10]
                row["sae_top10"] = [[int(i), round(float(v), 3)] for i, v in zip(top_idx, top_val)]
            steps.append(row)
        pivot_rows.append({
            "seed": int(ep.seed), "is_pivot": bool(ep.is_pivot),
            "fact0": int(ep.fact0), "fact1": (int(ep.fact1) if ep.fact1 is not None else None),
            "pivot_tick": ep.pivot_tick,
            "events": ep.events,
            "steps": steps,
        })
    # Phase 1 replay sample: streaming head logits per tick for a few episodes.
    phase1_rows = []
    with torch.no_grad():
        for ep in phase1_eps:
            cache = None
            rows = []
            x = torch.as_tensor(ep.features, dtype=torch.float32)
            for t in range(ep.ticks):
                logits, cache = stream_model.step(x[t].to(stream_model.tick_embedding.device),
                                                  cache, t, window=PRIMARY_WINDOW_TOKENS)
                rows.append({
                    "tick": int(t),
                    "features": [round(float(v), 4) for v in ep.features[t].tolist()],
                    "label": int(ep.labels[t]),
                    "pred": int(torch.argmax(logits, dim=-1).item()),
                    "head_logits": [round(float(v), 3) for v in logits.detach().float().cpu().tolist()],
                })
            phase1_rows.append({"seed": int(ep.seed), "steps": rows})
    return {
        "format": "continuous-slm phase2 replay v1",
        "tick_hz_simulated": 10,
        "backbone_note": "hidden_subsample_stride64 = final hidden dims [0,64,128,...] rounded to 3dp",
        "pivot_episodes": pivot_rows,
        "phase1_episodes": phase1_rows,
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-id", default=ACTUAL_MODEL_ID)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", default="float16")
    p.add_argument("--train-episodes", type=int, default=512)
    p.add_argument("--val-episodes", type=int, default=64)
    p.add_argument("--test-episodes", type=int, default=64)
    p.add_argument("--pivot-train-episodes", type=int, default=512)
    p.add_argument("--pivot-val-episodes", type=int, default=64)
    p.add_argument("--pivot-test-episodes", type=int, default=96)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--baseline-episodes", type=int, default=24)
    p.add_argument("--poll-interval", type=int, default=10)
    p.add_argument("--window-sweep-episodes", type=int, default=16)
    p.add_argument("--timing-episodes", type=int, default=16)
    p.add_argument("--probe-train-episodes", type=int, default=128)
    p.add_argument("--probe-val-episodes", type=int, default=32)
    p.add_argument("--probe-test-episodes", type=int, default=48)
    p.add_argument("--sae-layer", type=int, default=12)
    p.add_argument("--sae-episodes", type=int, default=24)
    p.add_argument("--replay-episodes", type=int, default=32)
    p.add_argument("--skip-polling", action="store_true")
    p.add_argument("--skip-sae", action="store_true")
    p.add_argument("--skip-lora", action="store_true")
    p.add_argument("--out", default="reports/metrics-phase2.json")
    p.add_argument("--replay-out", default="reports/replay-phase2.json")
    args = p.parse_args(argv)

    metrics = run(args)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(_round(metrics), indent=1) + "\n")
    print("=== PHASE2 SUMMARY ===", flush=True)
    print(json.dumps({
        "selected_arm": metrics["selected_arm"],
        "lora_triggered": metrics["arms"].get("lora_rank8", {}).get("triggered"),
        "p1_stream_macro_f1": metrics["phase1_task_new_backbone"]["streaming_test"]["per_tick"]["macro_f1"],
        "p1_supervised_polling_macro_f1": (metrics["supervised_polling_phase1_task"] or {}).get("per_tick", {}).get("macro_f1") if metrics["supervised_polling_phase1_task"] else None,
        "pivot_tf": metrics["pivot_benchmark"]["teacher_forced"],
        "pivot_latency": metrics["pivot_benchmark"]["internal_and_emitted_latency"],
        "probe_test_current_fact": metrics["brain_monitor"]["linear_probes"]["test"]["current_fact"],
        "sae_hook_run": metrics["brain_monitor"]["sae"].get("hook_run"),
        "replay_bytes": metrics["replay"]["bytes"],
        "wall_time_s": metrics["wall_time_s"],
    }, indent=1), flush=True)
    print(f"wrote {out_path}", flush=True)
    print("BENCHMARK2_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
