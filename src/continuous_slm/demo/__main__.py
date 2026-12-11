"""CLI entrypoint: ``python -m continuous_slm.demo``.

Replay mode needs only fastapi/uvicorn (no torch):
    python -m continuous_slm.demo --port 8770

Live mode needs torch + a Phase-6 checkpoint:
    python -m continuous_slm.demo --live --ckpt checkpoints/phase6 \
        --model-id Qwen/Qwen3.5-2B-Base --device cpu --dtype float32 --port 8770

``--tiny`` runs the live path on the random-weight CPU test trunk (QA only).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[3]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="continuous-slm Phase 5 live demo")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--replay", default=str(HERE / "reports/replay-phase4-openended.json"))
    ap.add_argument("--metrics", default=str(HERE / "reports/metrics-phase4-openended.json"))
    ap.add_argument("--live", action="store_true", help="run the real model")
    ap.add_argument("--tiny", action="store_true", help="live path on the CPU test trunk")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--model-id", default="Qwen/Qwen3.5-2B-Base")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--print-catalog", action="store_true")
    args = ap.parse_args(argv)

    from .server import create_app
    from .timeline import ReplayRuntime

    if args.live or args.tiny:
        from .live import LiveRuntime
        runtime = LiveRuntime(model_id=args.model_id, ckpt=args.ckpt,
                              tiny=args.tiny, device=args.device, dtype=args.dtype)
    else:
        runtime = ReplayRuntime(args.replay, args.metrics)

    if args.print_catalog:
        import json
        print(json.dumps({"mode": runtime.mode,
                          "probe_source": runtime.probe_source,
                          "catalog": runtime.catalog()}, indent=1))
        return 0

    import uvicorn
    app = create_app(runtime, replay_path=args.replay, metrics_path=args.metrics)
    print(f"continuous-slm demo [{runtime.mode}] on http://{args.host}:{args.port}"
          f"  probe={runtime.probe_source}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning",
                ws_ping_interval=20, ws_ping_timeout=20)
    return 0


if __name__ == "__main__":
    sys.exit(main())
