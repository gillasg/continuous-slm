"""Phase 6 runner: retrain Phase 4 with saved weights, recipe + silence fixes.

Changes from Phase 4 (benchmark4):
  * backbone Qwen/Qwen3.5-2B-Base (per brief; Phase 4 used the instruct
    checkpoint, same text trunk/config);
  * training set augmented (phase6.py): forced-recipe oversample, custom
    substitution episodes disjoint from every Phase 4 pool, long-idle
    silent-monitor episodes (260-700 ticks) and long-horizon training
    episodes (600 idle ticks);
  * length-grouped batches to bound padding from long episodes;
  * checkpoint selection across training seeds by held-out *validation
    generation* rubric (recipe slice weighted first), because Phase 4
    training was bistable across identical-spec runs.  Test episodes are
    evaluated once, after selection, with the retained weights;
  * the checkpoint is persisted (LoRA adapter, channel vectors,
    interruption probe) with a sha256 manifest.

Outputs: reports/metrics-phase6-live-brain.json and the checkpoint dir
(--save-dir, gitignored; see ckpt-info.json / sha256sums.json inside it).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from .benchmark4 import cat_split, save_demo_checkpoint
from .model import StreamingSLM, apply_lora, load_backbone
from .openended import generate_openended_episode, summarize_scores
from .phase4 import (PRIMARY_WINDOW_TOKENS, attach_adapter, build_positions,
                     collect_tf_hidden, resolve_special_ids,
                     stream_eval_openended, train_and_evaluate_probes4,
                     train_openended)
from .phase6 import augmentation_counts, augmentation_episodes

MODEL_ID = "Qwen/Qwen3.5-2B-Base"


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


def sha256_manifest(root: Path) -> dict:
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.name != "sha256sums.json":
            h = hashlib.sha256()
            with p.open("rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            out[str(p.relative_to(root))] = {"sha256": h.hexdigest(),
                                             "bytes": p.stat().st_size}
    return out


def build_stream_model(model_id, device, dtype):
    backbone, tokenizer = load_backbone(model_id, device=device, dtype=dtype)
    stream_model = StreamingSLM(backbone)
    apply_lora(stream_model, rank=16)
    attach_adapter(stream_model)
    for group in (stream_model.projector, stream_model.head):
        for p in group.parameters():
            p.requires_grad_(False)
    stream_model.tick_embedding.requires_grad_(False)
    return stream_model.to(device), tokenizer


def _clean(rec, drop_hidden=True):
    keys = ("_hidden", "steps", "emissions", "per_tick_ms", "vram_mb_series")
    return {k: v for k, v in rec.items() if not (drop_hidden and k in keys)}


def streaming_eval_many(stream_model, eps, tokenizer, ids, device, tag=""):
    recs = []
    t0 = time.perf_counter()
    for ep in eps:
        rec = stream_eval_openended(stream_model, ep, tokenizer, ids, device,
                                    mode="streaming", want_hidden=False,
                                    measure=False)
        recs.append(rec)
        if len(recs) % 10 == 0:
            print(f"  {tag} {len(recs)}/{len(eps)} "
                  f"({time.perf_counter()-t0:.0f}s) seed={ep.seed}", flush=True)
    return recs


def val_generation_scores(stream_model, tokenizer, ids, device):
    """Held-out validation generation rubric (selection metric)."""
    recipe_eps = [generate_openended_episode(800_000 + i, "val", "fact_update",
                                             subtype="recipe") for i in range(16)]
    fact_eps = cat_split("val", "fact_update", 16)
    monitor_eps = cat_split("val", "silent_monitor", 8)
    recs = {}
    recs["recipe"] = streaming_eval_many(stream_model, recipe_eps, tokenizer,
                                         ids, device, tag="val recipe")
    recs["fact"] = streaming_eval_many(stream_model, fact_eps, tokenizer,
                                       ids, device, tag="val fact")
    recs["monitor"] = streaming_eval_many(stream_model, monitor_eps, tokenizer,
                                          ids, device, tag="val monitor")
    summ = {k: summarize_scores([r["score"] for r in v]) for k, v in recs.items()}
    recipe_pass = sum(int(r["score"]["pass"]) for r in recs["recipe"])
    fact_pass = sum(int(r["score"]["pass"]) for r in recs["fact"])
    monitor_pass = sum(int(r["score"]["pass"]) for r in recs["monitor"])
    return {"summary": summ, "recipe_pass": recipe_pass, "recipe_n": len(recipe_eps),
            "fact_pass": fact_pass, "fact_n": len(fact_eps),
            "monitor_pass": monitor_pass, "monitor_n": len(monitor_eps),
            "composite": 2.0 * (recipe_pass / max(len(recipe_eps), 1))
            + (fact_pass / max(len(fact_eps), 1))
            + (monitor_pass / max(len(monitor_eps), 1))}


def phase4_reference(root: Path) -> dict:
    """Before-numbers from the Phase 4 metrics export (same test split)."""
    path = root / "reports" / "metrics-phase4-openended.json"
    if not path.exists():
        return {"note": "phase4 metrics not found in tarball"}
    m = json.loads(path.read_text())
    scores = m.get("streaming_scores_by_category", {})
    long_recs = [t for t in m.get("transcripts", [])
                 if t.get("category") == "long_horizon"]
    return {
        "recipe": scores.get("fact_update/recipe"),
        "fact_update_total": sum(v["pass"] for k, v in scores.items()
                                 if k.startswith("fact_update")),
        "long_horizon_false_alarms": [t.get("false_alarms") for t in long_recs],
        "long_horizon_ticks_fed": [t.get("ticks_fed") for t in long_recs],
        "note": "Phase 4 weights were not persisted; before-numbers are the "
                "recorded Phase 4 test results on the same split.",
    }


def run(args) -> dict:
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is unavailable")
    started_all = time.perf_counter()
    root = Path(__file__).resolve().parents[2]
    print(f"model={args.model_id} device={device} seeds={args.seeds}", flush=True)

    train_eps = {c: cat_split("train", c, args.train_per_cat)
                 for c in ("fact_update", "barge_in", "silent_monitor", "distractor")}
    val_eps = {c: cat_split("val", c, args.val_per_cat) for c in train_eps}
    aug_eps = augmentation_episodes(
        recipe_oversample=args.recipe_oversample,
        custom_recipe=args.custom_recipe,
        long_monitor=args.long_monitor,
        long_horizon_train=args.long_horizon_train)
    train_all = [e for c in train_eps.values() for e in c] + aug_eps
    val_all = [e for c in val_eps.values() for e in c]
    print(f"train base+aug={len(train_all)} (aug={len(aug_eps)}) val={len(val_all)}",
          flush=True)

    # Tokenise once for the first attempt; rebuild per attempt is cheap
    # relative to training, and keeps tokenizer handling simple.
    attempts = []
    best = None  # (composite, seed, stream_model, tokenizer, ids, train_info, val_gen)
    for seed in args.seeds:
        print(f"=== attempt seed={seed} ===", flush=True)
        stream_model, tokenizer = build_stream_model(args.model_id, device, args.dtype)
        ids = resolve_special_ids(tokenizer)
        train_pos = [build_positions(e, tokenizer, ids) for e in train_all]
        val_pos = [build_positions(e, tokenizer, ids) for e in val_all]
        train_info = train_openended(stream_model, train_pos, val_pos, device,
                                     epochs=args.epochs, lr=args.lr,
                                     batch_size=args.batch_size, seed=seed,
                                     length_grouped=True)
        stream_model.eval()
        print(f"attempt {seed}: best_epoch={train_info['best_epoch']} "
              f"val_tf={train_info['best_val_tf_loss']:.4f} "
              f"wall={train_info['wall_time_s']:.1f}s", flush=True)
        val_gen = val_generation_scores(stream_model, tokenizer, ids, device)
        print(f"attempt {seed} val-gen: {json.dumps(val_gen['summary'])[:800]} "
              f"composite={val_gen['composite']:.3f}", flush=True)
        attempts.append({"seed": seed, "train_info": train_info, "val_gen": val_gen})
        if best is None or val_gen["composite"] > best[0]:
            if best is not None:
                del best[2]
                gc.collect()
                if device == "cuda":
                    torch.cuda.empty_cache()
            best = (val_gen["composite"], seed, stream_model, tokenizer, ids,
                    train_info, val_gen)
        else:
            del stream_model
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
        if val_gen["recipe_pass"] >= args.val_recipe_stop and seed == args.seeds[0]:
            # First attempt already clears the recipe bar on validation;
            # still record it as selected and stop spending CU.
            print("val recipe bar cleared on first attempt; stopping seed loop",
                  flush=True)
            break
        del train_pos, val_pos

    _, best_seed, stream_model, tokenizer, ids, train_info, val_gen = best
    print(f"selected seed={best_seed} composite={best[0]:.3f}", flush=True)

    # ---- held-out test eval (same test split as Phase 4) -------------------
    test_eps = {
        "fact_update": cat_split("test", "fact_update", args.test_fact),
        "barge_in": cat_split("test", "barge_in", args.test_barge),
        "silent_monitor": cat_split("test", "silent_monitor", args.test_monitor),
        "distractor": cat_split("test", "distractor", args.test_distractor),
        "long_horizon": cat_split("test", "long_horizon", args.test_long),
    }
    test_records = {}
    for cat, eps in test_eps.items():
        print(f"test streaming {cat} n={len(eps)} ...", flush=True)
        test_records[cat] = streaming_eval_many(stream_model, eps, tokenizer,
                                                ids, device, tag=f"test {cat}")

    fact_recs = test_records["fact_update"]
    recipe_recs = [r for r in fact_recs if r["subtype"] == "recipe"]
    recipe_after = {"n": len(recipe_recs),
                    "pass": int(sum(int(r["score"]["pass"]) for r in recipe_recs))}
    print(f"recipe test slice: {recipe_after}", flush=True)

    # ---- long-silence measurement at >=2x the Phase 4 trained horizon ----
    silence_eps = [
        generate_openended_episode(930_000, "test", "silent_monitor",
                                   subtype="idle_only", idle_total=args.silence_ticks),
        generate_openended_episode(930_001, "test", "silent_monitor",
                                   subtype="anomaly", idle_total=args.silence_ticks),
    ]
    silence_records = []
    for ep in silence_eps:
        print(f"silence probe subtype={ep.subtype} idle={args.silence_ticks} ...",
              flush=True)
        silence_records.append(stream_eval_openended(
            stream_model, ep, tokenizer, ids, device, mode="streaming",
            want_hidden=False, measure=False))
    silence_summary = []
    for ep, rec in zip(silence_eps, silence_records):
        idle_ems = [e for e in rec["emissions"] if e["role"] == "idle"]
        silence_summary.append({
            "seed": ep.seed, "subtype": ep.subtype,
            "planned_idle_ticks": int(args.silence_ticks),
            "idle_emissions": len(idle_ems),
            "false_alarms": int(rec["false_alarms"]),
            "false_alarm_rate": float(rec["false_alarms"] / max(len(idle_ems), 1)),
            "alert_latency_from_anomaly_end_ticks":
                rec.get("alert_latency_from_anomaly_end_ticks"),
            "pass": bool(rec["score"]["pass"]),
            "ticks_fed": int(rec["ticks_fed"]),
        })
        print(f"silence {ep.subtype}: false_alarms={rec['false_alarms']}/"
              f"{len(idle_ems)} pass={rec['score']['pass']}", flush=True)

    long_recs = test_records["long_horizon"]
    long_summary = [{"seed": r["seed"], "ticks_fed": r["ticks_fed"],
                     "false_alarms": int(r["false_alarms"]),
                     "pass": bool(r["score"]["pass"])} for r in long_recs]

    # ---- probes + checkpoint ------------------------------------------------
    probe_sink: dict = {}
    probes_result = None
    if not args.skip_probes:
        print("brain monitor probes ...", flush=True)
        probe_train_eps = [e for c in train_eps.values() for e in c[:24]]
        probe_val_eps = [e for c in val_eps.values() for e in c[:8]]
        probe_test_eps = [e for cname, c in test_eps.items()
                          if cname != "long_horizon" for e in c[:8]]
        probe_train = collect_tf_hidden(stream_model, probe_train_eps, tokenizer,
                                        ids, device)
        probe_val = collect_tf_hidden(stream_model, probe_val_eps, tokenizer,
                                      ids, device)
        probe_test = collect_tf_hidden(stream_model, probe_test_eps, tokenizer,
                                       ids, device)
        by_seed = {(r["seed"], r["category"]): _clean(r)
                   for cat_recs in test_records.values() for r in cat_recs}
        probes_result = train_and_evaluate_probes4(
            probe_train, probe_val, probe_test, device=device,
            streaming_records_by_seed=by_seed, probe_sink=probe_sink)
        print(f"probe test: {json.dumps(probes_result['test'])[:800]}", flush=True)

    ckpt_info = None
    manifest = None
    if args.save_dir:
        root_out = Path(args.save_dir)
        ckpt_info = save_demo_checkpoint(
            stream_model, probe_sink, root_out,
            {"model_id": args.model_id, "dtype": args.dtype,
             "window_tokens": PRIMARY_WINDOW_TOKENS,
             "trainable_params": int(train_info.get("trainable_param_count", 0)),
             "best_seed": int(best_seed),
             "best_epoch": train_info.get("best_epoch"),
             "phase": "6",
             "note": "saved for continuous_slm.demo live runtime (Phase 6)"})
        manifest = sha256_manifest(root_out)
        (root_out / "sha256sums.json").write_text(
            json.dumps(manifest, indent=1, sort_keys=True) + "\n")
        manifest = sha256_manifest(root_out)
        print(f"checkpoint saved: {ckpt_info}", flush=True)
        for rel, meta in manifest.items():
            print(f"  sha256 {meta['sha256']}  {meta['bytes']:>10}  {rel}", flush=True)

    test_scores = {cat: summarize_scores([r["score"] for r in recs])
                   for cat, recs in test_records.items()}
    metrics = {
        "phase": "6",
        "benchmark": ("Phase 6 retrain: Qwen3.5-2B-Base + rank-16 LoRA + "
                      "dual-channel stream adapter; recipe oversample + custom "
                      "substitutions + long-idle training; seed selection by "
                      "validation generation rubric; weights persisted."),
        "model_id": args.model_id,
        "device": device,
        "gpu_name": (torch.cuda.get_device_name(0)
                     if device == "cuda" and torch.cuda.is_available() else None),
        "torch": torch.__version__,
        "selected_seed": int(best_seed),
        "attempts": [_round(a) for a in attempts],
        "training_selected": train_info,
        "val_generation_selected": val_gen,
        "augmentation": augmentation_counts(),
        "augmentation_args": {"recipe_oversample": args.recipe_oversample,
                              "custom_recipe": args.custom_recipe,
                              "long_monitor": args.long_monitor,
                              "long_horizon_train": args.long_horizon_train},
        "before_phase4": phase4_reference(root),
        "test_scores": test_scores,
        "recipe_test_slice_after": recipe_after,
        "recipe_test_transcripts": [_clean(r) for r in recipe_recs],
        "long_horizon_test": long_summary,
        "silence_probe": silence_summary,
        "silence_ticks": int(args.silence_ticks),
        "brain_monitor_probes": probes_result,
        "demo_checkpoint": ckpt_info,
        "checkpoint_sha256": manifest,
        "wall_time_s": float(time.perf_counter() - started_all),
    }
    return metrics


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-id", default=MODEL_ID)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", default="float16")
    p.add_argument("--train-per-cat", type=int, default=160)
    p.add_argument("--val-per-cat", type=int, default=32)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--seeds", default="0,1",
                   help="comma-separated training seeds; selection by val generation")
    p.add_argument("--val-recipe-stop", type=int, default=13,
                   help="stop after first seed when val recipe pass >= this (of 16)")
    p.add_argument("--recipe-oversample", type=int, default=96)
    p.add_argument("--custom-recipe", type=int, default=64)
    p.add_argument("--long-monitor", type=int, default=24)
    p.add_argument("--long-horizon-train", type=int, default=6)
    p.add_argument("--test-fact", type=int, default=40)
    p.add_argument("--test-barge", type=int, default=24)
    p.add_argument("--test-monitor", type=int, default=20)
    p.add_argument("--test-distractor", type=int, default=12)
    p.add_argument("--test-long", type=int, default=1)
    p.add_argument("--silence-ticks", type=int, default=2100)
    p.add_argument("--skip-probes", action="store_true")
    p.add_argument("--save-dir", default=None)
    p.add_argument("--out", default="reports/metrics-phase6-live-brain.json")
    args = p.parse_args(argv)
    args.seeds = [int(s) for s in str(args.seeds).split(",") if s.strip() != ""]

    metrics = run(args)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(_round(metrics), indent=1) + "\n")
    print("=== PHASE6 SUMMARY ===", flush=True)
    print(json.dumps({
        "selected_seed": metrics["selected_seed"],
        "recipe_after": metrics["recipe_test_slice_after"],
        "before_phase4": metrics["before_phase4"],
        "test_scores": metrics["test_scores"],
        "silence_probe": metrics["silence_probe"],
        "long_horizon_test": metrics["long_horizon_test"],
        "checkpoint": metrics["demo_checkpoint"],
        "wall_time_s": metrics["wall_time_s"],
    }, indent=1)[:8000], flush=True)
    print(f"wrote {out_path}", flush=True)
    print("BENCHMARK6_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
