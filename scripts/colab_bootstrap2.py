"""Executed inside the Colab VM via ``colab-acct <acct> exec -f`` (Phase 2-3).

Assumes the repo tarball was uploaded to ``/content/continuous-slm.tgz``.
Unpacks it, installs transformers/peft as needed, verifies the L4, and runs
the Phase 2 benchmark (Qwen3.5-2B-Base joint training + pivot benchmark +
supervised polling + brain monitor + replay export).  Results land in
``/content/continuous-slm/reports/metrics-phase2.json`` and
``reports/replay-phase2.json`` for download.  Also runnable locally.
"""

from __future__ import annotations

import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path("/content/continuous-slm")


def _pip(*pkgs: str) -> None:
    print(f"pip install {' '.join(pkgs)}", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)


def main() -> int:
    if Path("/content/continuous-slm.tgz").exists() and not (ROOT / "pyproject.toml").exists():
        print("unpacking repo tarball", flush=True)
        ROOT.mkdir(parents=True, exist_ok=True)
        with tarfile.open("/content/continuous-slm.tgz") as tar:
            # Tarball has a top-level continuous-slm/ directory; extract
            # into /content so it lands at ROOT (not nested inside ROOT).
            tar.extractall("/content")
    sys.path.insert(0, str(ROOT / "src"))

    try:
        import transformers

        major_minor = tuple(int(x) for x in transformers.__version__.split(".")[:2])
        if major_minor < (4, 57):
            raise ImportError(f"transformers {transformers.__version__} too old for Qwen3.5")
    except Exception as exc:
        print(f"installing transformers/peft ({exc})", flush=True)
        _pip("transformers>=4.57", "peft>=0.11")
    try:
        import peft  # noqa: F401
    except Exception:
        _pip("peft>=0.11")

    import torch

    print(f"torch={torch.__version__} cuda={torch.cuda.is_available()} "
          f"gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}",
          flush=True)

    from continuous_slm.benchmark2 import main as benchmark2_main

    return benchmark2_main([
        "--device", "cuda",
        "--dtype", "float16",
        "--model-id", "Qwen/Qwen3.5-2B-Base",
        "--train-episodes", "512",
        "--val-episodes", "64",
        "--test-episodes", "64",
        "--pivot-train-episodes", "512",
        "--pivot-val-episodes", "64",
        "--pivot-test-episodes", "96",
        "--epochs", "10",
        "--baseline-episodes", "24",
        "--poll-interval", "10",
        "--out", str(ROOT / "reports" / "metrics-phase2.json"),
        "--replay-out", str(ROOT / "reports" / "replay-phase2.json"),
    ])


if __name__ == "__main__":
    raise SystemExit(main())
