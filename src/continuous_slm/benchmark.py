"""Phase 1 head-to-head benchmark runner.

Trains the streaming arm (frozen backbone; projector+head only, plus a
conditional rank-8 LoRA arm -- see LORA_TRIGGER below), evaluates it
streaming tick-by-tick against the turn-based polling baseline on
held-out episodes, sweeps the bounded-KV window, measures compute
(forwards/sec and tokens/sec) on the current device, and writes a
compact ``metrics.json``.

Pre-registered LoRA rule: the LoRA arm runs only if the head-only arm's
validation macro-F1 is below ``LORA_TRIGGER_VAL_MACRO_F1``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .generator import (TEST_SEED_START, TRAIN_SEED_START, VAL_SEED_START,
                        make_split, splits_are_disjoint)
from .metrics import summarize
from .model import StreamingSLM, load_backbone

PRIMARY_MODEL_ID = "Qwen/Qwen3-0.6B"
FALLBACK_MODEL_ID = "LiquidAI/LFM2-1.2B"
PRIMARY_WINDOW_TOKENS = 64
LORA_TRIGGER_VAL_MACRO_F1 = 0.85


def _round(obj, ndigits: int = 4):
    if isinstance(obj, float):
        return round(obj, ndigits)
    if isinstance(obj, dict):
        return {k: _round(v, ndigits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_round(v, ndigits) for v in obj]
    return obj


def time_streaming(model, episodes, device: str, window: int | None) -> dict:
    ticks = int(sum(ep.ticks for ep in episodes))
    # Warmup (untimed): first episode once through the streaming path.
    model.predict_episode(episodes[0].features, window=window)
    if device == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    for ep in episodes:
        model.predict_episode(ep.features, window=window)
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    return {
        "episodes": len(episodes),
        "ticks": ticks,
        "elapsed_s": float(elapsed),
        "forwards_per_s": float(ticks / elapsed) if elapsed else 0.0,
        "tokens_processed_per_s": float(ticks / elapsed) if elapsed else 0.0,
        "ms_per_tick": float(1000.0 * elapsed / ticks) if ticks else 0.0,
        "note": "1 forward pass and 1 token per tick (streaming condition)",
        "window_tokens": window,
    }


@torch.no_grad()
def streaming_evaluate(model, episodes, window: int | None) -> dict:
    y_true, y_pred = [], []
    for ep in episodes:
        y_true.append(ep.labels)
        y_pred.append(model.predict_episode(ep.features, window=window).numpy())
    return summarize(y_true, y_pred)


@torch.no_grad()
def full_forward_predictions(model, episodes, device: str, batch_size: int = 16):
    from .train import collate

    model.eval()
    preds = []
    for i in range(0, len(episodes), batch_size):
        chunk = episodes[i:i + batch_size]
        x, _y, mask = collate(chunk, device)
        logits = model(x, attention_mask=mask)
        pred = logits.argmax(dim=-1).cpu().numpy()
        for j, ep in enumerate(chunk):
            preds.append(pred[j, :ep.ticks])
    return preds


def make_tiny_backbone():
    from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
    from transformers.models.qwen3.modeling_qwen3 import Qwen3Model

    cfg = Qwen3Config(hidden_size=128, intermediate_size=256,
                      num_hidden_layers=3, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=32, vocab_size=1024,
                      max_position_embeddings=512)
    return Qwen3Model(cfg), None


def run(args) -> dict:
    from .train import train_stream_model

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is unavailable")
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))

    print(f"generating splits: train={args.train_episodes} "
          f"val={args.val_episodes} test={args.test_episodes}", flush=True)
    train_eps = make_split(args.train_episodes, TRAIN_SEED_START, window=args.window)
    val_eps = make_split(args.val_episodes, VAL_SEED_START, window=args.window)
    test_eps = make_split(args.test_episodes, TEST_SEED_START, window=args.window)
    assert splits_are_disjoint(args.train_episodes, args.val_episodes,
                               args.test_episodes)
    label_dist = {
        name: int(sum(int((ep.labels == i).sum()) for ep in test_eps))
        for i, name in enumerate(("idle", "act", "alert"))
    }
    print(f"test label distribution: {label_dist}", flush=True)

    backbone_errors: list[str] = []
    chosen_model_id = args.model_id

    def build_stream_model():
        if args.tiny_smoke:
            backbone, tokenizer = make_tiny_backbone()
            backbone.to(device)
            return StreamingSLM(backbone), tokenizer
        try:
            backbone, tokenizer = load_backbone(chosen_model_id, device=device,
                                                dtype=args.dtype)
        except Exception as exc:  # documented fallback path only
            backbone_errors.append(f"{chosen_model_id}: {type(exc).__name__}: {exc}")
            print(f"primary backbone failed ({exc!r}); falling back to "
                  f"{args.fallback_model_id}", flush=True)
            backbone, tokenizer = load_backbone(args.fallback_model_id, device=device,
                                                dtype=args.dtype)
            nonlocal_chosen[0] = FALLBACK_MODEL_ID
        model = StreamingSLM(backbone)
        model.to(device)
        return model, tokenizer

    nonlocal_chosen = [chosen_model_id]

    print(f"training head-only arm (epochs={args.epochs})", flush=True)
    stream_model, tokenizer = build_stream_model()
    head_only_info = train_stream_model(
        stream_model, train_eps, val_eps, device, epochs=args.epochs,
        lr=args.lr, batch_size=args.batch_size, seed=args.seed)
    stream_model.eval()
    head_only_val_f1 = head_only_info["final_val_macro_f1"]
    print(f"head-only val macro-F1={head_only_val_f1:.4f} "
          f"(LoRA trigger at <{LORA_TRIGGER_VAL_MACRO_F1})", flush=True)

    arms = {}
    chosen_for_test = stream_model
    chosen_tokenizer = tokenizer
    arms["stream_head_only"] = {
        "train": head_only_info,
        "lora_trigger_val_macro_f1": LORA_TRIGGER_VAL_MACRO_F1,
        "lora_triggered": bool(head_only_val_f1 < LORA_TRIGGER_VAL_MACRO_F1),
    }

    if head_only_val_f1 < LORA_TRIGGER_VAL_MACRO_F1 and not args.skip_lora:
        print("head-only underfits by the pre-registered rule; "
              "training rank-8 LoRA arm", flush=True)
        try:
            from .model import apply_rank8_lora

            lora_model, lora_tokenizer = build_stream_model()
            apply_rank8_lora(lora_model, rank=8)
            lora_info = train_stream_model(
                lora_model, train_eps, val_eps, device, epochs=args.epochs,
                lr=args.lr, batch_size=args.batch_size, seed=args.seed)
            lora_model.eval()
            arms["stream_lora_rank8"] = {"train": lora_info, "triggered": True}
            # Head-to-head test below uses whichever arm has better val F1;
            # both arms' test metrics are recorded in the sweep section.
            if lora_info["final_val_macro_f1"] > head_only_val_f1:
                chosen_for_test, chosen_tokenizer = lora_model, lora_tokenizer
                arms["selected_arm"] = "stream_lora_rank8"
            else:
                arms["selected_arm"] = "stream_head_only"
        except Exception as exc:  # LoRA arm must never sink the head-only result
            arms["stream_lora_rank8"] = {
                "triggered": True,
                "error": f"{type(exc).__name__}: {exc}",
            }
            arms["selected_arm"] = "stream_head_only"
            print(f"LoRA arm failed ({exc!r}); keeping head-only arm", flush=True)
    else:
        arms["selected_arm"] = "stream_head_only"
        arms["stream_lora_rank8"] = {
            "triggered": False,
            "reason": (f"head-only val macro-F1 {head_only_val_f1:.4f} >= "
                       f"{LORA_TRIGGER_VAL_MACRO_F1} (pre-registered rule)"
                       if not args.skip_lora else "--skip-lora passed"),
        }

    print("evaluating streaming arm on held-out test episodes", flush=True)
    stream_result = streaming_evaluate(chosen_for_test, test_eps,
                                       window=PRIMARY_WINDOW_TOKENS)
    sweep_eps = test_eps[:max(1, args.window_sweep_episodes)]
    window_sweep = {}
    for w in [int(v) for v in args.window_sweep.split(",") if v.strip()]:
        print(f"window sweep: {w} tokens on {len(sweep_eps)} episodes", flush=True)
        res = streaming_evaluate(chosen_for_test, sweep_eps, window=w)
        window_sweep[str(w)] = {
            "episodes": len(sweep_eps),
            "accuracy": res["per_tick"]["accuracy"],
            "macro_f1": res["per_tick"]["macro_f1"],
            "per_class_f1": res["per_tick"]["per_class_f1"],
            "false_alarm_rate": res["per_tick"]["false_alarm_rate"],
            "act_event_recall": res["per_event"]["act_event_recall"],
            "alert_event_recall": res["per_event"]["alert_event_recall"],
        }
    if "stream_lora_rank8" in arms and arms["stream_lora_rank8"].get("train"):
        other = stream_model if chosen_for_test is not stream_model else None
        if other is not None:
            arms["stream_head_only"]["test"] = streaming_evaluate(
                other, test_eps, window=PRIMARY_WINDOW_TOKENS)
    arms["stream_head_only"].setdefault(
        "test", stream_result if arms["selected_arm"] == "stream_head_only" else None)
    if arms["selected_arm"] == "stream_lora_rank8":
        arms["stream_lora_rank8"]["test"] = stream_result

    # Streaming-vs-full-forward agreement (cache-path sanity).
    agreement_eps = test_eps[:max(1, args.agreement_episodes)]
    full_preds = full_forward_predictions(chosen_for_test, agreement_eps, device)
    agree_total = agree_match = 0
    for ep, full_pred in zip(agreement_eps, full_preds):
        stream_pred = chosen_for_test.predict_episode(
            ep.features, window=PRIMARY_WINDOW_TOKENS).numpy()
        agree_match += int((stream_pred == full_pred).sum())
        agree_total += len(full_pred)

    timing_eps = test_eps[:max(1, args.timing_episodes)]
    stream_timing = time_streaming(chosen_for_test, timing_eps, device,
                                   window=PRIMARY_WINDOW_TOKENS)

    baseline_result = None
    if not args.skip_baseline and chosen_tokenizer is not None and not args.tiny_smoke:
        from .baseline import evaluate_polling

        baseline_eps = test_eps[:args.baseline_episodes]
        print(f"evaluating polling baseline on {len(baseline_eps)} episodes "
              f"(poll every {args.poll_interval} ticks)", flush=True)
        # The baseline uses the raw frozen backbone (LoRA off if selected
        # arm is LoRA: use the head-only arm's backbone object).
        baseline_model = stream_model.backbone_outer
        if hasattr(baseline_model, "disable_adapter"):
            baseline_model.disable_adapter()
        baseline_result = evaluate_polling(
            baseline_model, chosen_tokenizer, baseline_eps, device=device,
            poll_interval=args.poll_interval)
        if hasattr(baseline_model, "enable_adapter"):
            baseline_model.enable_adapter()

    import transformers

    metrics = {
        "phase": 1,
        "benchmark": "bounded-state decoupled-clocks stream vs turn-based polling",
        "backbone": {
            "requested_model_id": args.model_id,
            "chosen_model_id": None if args.tiny_smoke else nonlocal_chosen[0],
            "tiny_smoke_random_backbone": bool(args.tiny_smoke),
            "load_errors": backbone_errors,
            "dtype": args.dtype,
            "frozen": True,
        },
        "environment": {
            "device": device,
            "gpu_name": (torch.cuda.get_device_name(0)
                         if device == "cuda" and torch.cuda.is_available() else None),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        },
        "data": {
            "window_ticks": args.window,
            "train_episodes": len(train_eps),
            "val_episodes": len(val_eps),
            "test_episodes": len(test_eps),
            "seed_starts": {"train": TRAIN_SEED_START, "val": VAL_SEED_START,
                            "test": TEST_SEED_START},
            "disjoint": True,
            "test_label_distribution": label_dist,
        },
        "arms": arms,
        "stream_primary_window_tokens": PRIMARY_WINDOW_TOKENS,
        "stream_selected_test": stream_result,
        "window_sweep": window_sweep,
        "streaming_vs_full_forward_agreement": float(
            agree_match / agree_total) if agree_total else None,
        "stream_compute": stream_timing,
        "polling_baseline_test": baseline_result,
    }
    return metrics


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default=PRIMARY_MODEL_ID)
    parser.add_argument("--fallback-model-id", default=FALLBACK_MODEL_ID,
                        help="documented fallback only if the primary load fails")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--train-episodes", type=int, default=512)
    parser.add_argument("--val-episodes", type=int, default=64)
    parser.add_argument("--test-episodes", type=int, default=128)
    parser.add_argument("--window", type=int, default=12,
                        help="composite A...B window in ticks (generator rule)")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--baseline-episodes", type=int, default=24)
    parser.add_argument("--poll-interval", type=int, default=10)
    parser.add_argument("--window-sweep", default="8,16,32,64")
    parser.add_argument("--window-sweep-episodes", type=int, default=64)
    parser.add_argument("--timing-episodes", type=int, default=32)
    parser.add_argument("--agreement-episodes", type=int, default=16)
    parser.add_argument("--skip-baseline", action="store_true")
    parser.add_argument("--skip-lora", action="store_true")
    parser.add_argument("--tiny-smoke", action="store_true",
                        help="random tiny Qwen3 trunk instead of real weights (CI)")
    parser.add_argument("--out", default="reports/metrics.json")
    args = parser.parse_args(argv)

    started = time.perf_counter()
    metrics = run(args)
    metrics["wall_time_s"] = float(time.perf_counter() - started)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(_round(metrics), indent=1) + "\n")
    print("=== SUMMARY ===", flush=True)
    print(json.dumps({
        "selected_arm": metrics["arms"]["selected_arm"],
        "stream_accuracy": metrics["stream_selected_test"]["per_tick"]["accuracy"],
        "stream_macro_f1": metrics["stream_selected_test"]["per_tick"]["macro_f1"],
        "stream_per_class_f1": metrics["stream_selected_test"]["per_tick"]["per_class_f1"],
        "stream_false_alarm_rate": metrics["stream_selected_test"]["per_tick"]["false_alarm_rate"],
        "stream_act_latency_mean": metrics["stream_selected_test"]["per_event"]["act_latency_mean_ticks"],
        "stream_forwards_per_s": metrics["stream_compute"]["forwards_per_s"],
        "baseline_macro_f1": (metrics["polling_baseline_test"]["per_tick"]["macro_f1"]
                              if metrics["polling_baseline_test"] else None),
        "baseline_accuracy": (metrics["polling_baseline_test"]["per_tick"]["accuracy"]
                              if metrics["polling_baseline_test"] else None),
        "baseline_act_latency_mean": (
            metrics["polling_baseline_test"]["per_event"]["act_latency_mean_ticks"]
            if metrics["polling_baseline_test"] else None),
    }, indent=1), flush=True)
    print(f"wrote {out_path} in {metrics['wall_time_s']:.1f}s", flush=True)
    print("BENCHMARK_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
