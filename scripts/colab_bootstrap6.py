"""Executed inside the Colab VM via SSH (Phase 6).

Assumes the repo tarball was uploaded to ``/content/continuous-slm.tgz``.
Env knobs:
  P6_MODEL_ID (Qwen/Qwen3.5-2B-Base)  P6_SEEDS (0,1)  P6_EPOCHS (2)
  P6_TRAIN_PER_CAT (160)              P6_SILENCE_TICKS (2100)
  P6_SAVE_DIR (/content/ckpt-phase6)
Writes reports/metrics-phase6-live-brain.json and tars the checkpoint to
/content/ckpt-phase6.tgz for download.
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
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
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
          f"gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}",
          flush=True)

    from continuous_slm.benchmark6 import main as benchmark6_main

    save_dir = _env("P6_SAVE_DIR", "/content/ckpt-phase6")
    rc = benchmark6_main([
        "--device", "cuda", "--dtype", "float16",
        "--model-id", _env("P6_MODEL_ID", "Qwen/Qwen3.5-2B-Base"),
        "--train-per-cat", _env("P6_TRAIN_PER_CAT", "160"),
        "--epochs", _env("P6_EPOCHS", "2"),
        "--seeds", _env("P6_SEEDS", "0,1"),
        "--silence-ticks", _env("P6_SILENCE_TICKS", "2100"),
        "--save-dir", save_dir,
        "--out", str(ROOT / "reports" / "metrics-phase6-live-brain.json"),
    ])
    if rc == 0 and Path(save_dir).exists():
        out_tgz = Path("/content/ckpt-phase6.tgz")
        with tarfile.open(out_tgz, "w:gz") as tar:
            tar.add(save_dir, arcname="ckpt-phase6")
        print(f"checkpoint tarball: {out_tgz} ({out_tgz.stat().st_size} bytes)",
              flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
