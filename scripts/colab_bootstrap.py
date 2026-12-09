"""Executed inside the Colab VM via ``colab-acct <acct> exec -f``.

Assumes the repo tarball was uploaded to ``/content/continuous-slm.tgz``.
Unpacks it, installs dependencies (transformers/peft as needed), runs the
Phase 1 benchmark with real Qwen3-0.6B weights, and prints a compact
summary. Results land in ``/content/continuous-slm/reports/metrics.json``
for download. This file is also runnable locally as a normal script.
"""

from __future__ import annotations

import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path("/content/continuous-slm")


def _pip(*pkgs: str) -> None:
    print(f"pip install {' '.join(pkgs)}", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs],
                   check=True)


def main() -> int:
    if Path("/content/continuous-slm.tgz").exists() and not (ROOT / "pyproject.toml").exists():
        print("unpacking repo tarball", flush=True)
        ROOT.mkdir(parents=True, exist_ok=True)
        with tarfile.open("/content/continuous-slm.tgz") as tar:
            tar.extractall(ROOT)
    sys.path.insert(0, str(ROOT / "src"))

    try:
        import transformers

        major_minor = tuple(int(x) for x in transformers.__version__.split(".")[:2])
        if major_minor < (4, 51):
            raise ImportError(f"transformers {transformers.__version__} too old for Qwen3")
    except Exception as exc:
        print(f"installing transformers/peft ({exc})", flush=True)
        _pip("transformers>=4.51", "peft>=0.11")
    try:
        import peft  # noqa: F401
    except Exception:
        _pip("peft>=0.11")

    import torch

    print(f"torch={torch.__version__} cuda={torch.cuda.is_available()} "
          f"gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}",
          flush=True)

    from continuous_slm.benchmark import main as benchmark_main

    return benchmark_main([
        "--device", "cuda",
        "--dtype", "float16",
        "--train-episodes", "512",
        "--val-episodes", "64",
        "--test-episodes", "128",
        "--epochs", "15",
        "--baseline-episodes", "24",
        "--poll-interval", "10",
        "--out", str(ROOT / "reports" / "metrics.json"),
    ])


if __name__ == "__main__":
    raise SystemExit(main())
