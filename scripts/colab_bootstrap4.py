"""Executed inside the Colab VM via SSH (Phase 4).

Assumes the repo tarball was uploaded to ``/content/continuous-slm.tgz``.
Unpacks it, installs transformers/peft as needed, verifies the L4, and runs
the Phase 4 open-ended full-duplex benchmark.  Counts/epochs are controlled
by env vars so a short smoke run can precede the full run without code
changes:

  P4_TRAIN_PER_CAT (128)  P4_VAL_PER_CAT (32)  P4_EPOCHS (3)
  P4_TEST_FACT (40) P4_TEST_BARGE (48) P4_TEST_MONITOR (40)
  P4_TEST_DISTRACTOR (40) P4_TEST_LONG (2)
  P4_BASELINE_PER_CAT (16) P4_POLLING_PER_CAT (12)
  P4_OUT_PREFIX (reports/metrics-phase4-openended[.json])
"""

from __future__ import annotations

import os
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path("/content/continuous-slm")


def _pip(*pkgs: str) -> None:
    print(f"pip install {' '.join(pkgs)}", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def main() -> int:
    if Path("/content/continuous-slm.tgz").exists() and not (ROOT / "pyproject.toml").exists():
        print("unpacking repo tarball", flush=True)
        ROOT.mkdir(parents=True, exist_ok=True)
        with tarfile.open("/content/continuous-slm.tgz") as tar:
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
          f"gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}", flush=True)
    print(f"HF_TOKEN present: {bool(os.environ.get('HF_TOKEN') or os.environ.get('HUGGING_FACE_HUB_TOKEN'))}", flush=True)

    from continuous_slm.benchmark4 import main as benchmark4_main

    out_prefix = _env("P4_OUT_PREFIX", str(ROOT / "reports" / "metrics-phase4-openended"))
    return benchmark4_main([
        "--device", "cuda",
        "--dtype", "float16",
        "--model-id", "Qwen/Qwen3.5-2B",
        "--train-per-cat", _env("P4_TRAIN_PER_CAT", "128"),
        "--val-per-cat", _env("P4_VAL_PER_CAT", "32"),
        "--test-fact", _env("P4_TEST_FACT", "40"),
        "--test-barge", _env("P4_TEST_BARGE", "48"),
        "--test-monitor", _env("P4_TEST_MONITOR", "40"),
        "--test-distractor", _env("P4_TEST_DISTRACTOR", "40"),
        "--test-long", _env("P4_TEST_LONG", "2"),
        "--epochs", _env("P4_EPOCHS", "3"),
        "--baseline-per-cat", _env("P4_BASELINE_PER_CAT", "16"),
        "--polling-per-cat", _env("P4_POLLING_PER_CAT", "12"),
        "--out", out_prefix + ".json",
        "--replay-out", _env("P4_REPLAY_OUT", str(ROOT / "reports" / "replay-phase4-openended.json")),
    ])


if __name__ == "__main__":
    raise SystemExit(main())
