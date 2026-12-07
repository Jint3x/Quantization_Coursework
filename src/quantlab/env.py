"""Capture a snapshot of the execution environment for reproducibility."""
from __future__ import annotations

import json
import os
import platform
import sys
from pathlib import Path

from .runlog import sh, utcnow

# Environment variables that are useful and contain no secrets.
SAFE_ENV_PREFIXES = ("KAGGLE_KERNEL", "KAGGLE_DOCKER", "KAGGLE_CONTAINER", "KAGGLE_URL_BASE",
                     "CUDA_VERSION", "NVIDIA_", "PYTHON_VERSION", "LD_LIBRARY_PATH")


def snapshot(out_dir: Path, repo_dir: Path | None = None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmds = {
        "pip_freeze.txt": f"{sys.executable} -m pip freeze",
        "nvidia_smi.txt": "nvidia-smi; nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv",
        "nvcc.txt": "nvcc --version || ls /usr/local/cuda*/bin/nvcc",
        "lscpu.txt": "lscpu",
        "memory.txt": "free -m",
        "disk.txt": "df -h",
        "os_release.txt": "cat /etc/os-release; uname -a",
    }
    for fname, cmd in cmds.items():
        try:
            (out_dir / fname).write_text(sh(cmd, check=False, log_file=out_dir / "_commands.log"))
        except Exception as e:  # noqa: BLE001
            (out_dir / fname).write_text(f"error: {e!r}\n")
    info = {
        "captured_utc": utcnow(),
        "python": sys.version,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "env": {k: v for k, v in os.environ.items() if k.startswith(SAFE_ENV_PREFIXES)},
    }
    if repo_dir is not None:
        info["git_commit"] = sh("git rev-parse HEAD", cwd=repo_dir, check=False).strip()
    try:
        import torch  # noqa: PLC0415

        info["torch"] = torch.__version__
        info["torch_cuda"] = torch.version.cuda
        info["cuda_available"] = torch.cuda.is_available()
        info["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception as e:  # noqa: BLE001
        info["torch_error"] = repr(e)
    (out_dir / "environment.json").write_text(json.dumps(info, indent=2))
    return {"git_commit": info.get("git_commit"), "gpus": info.get("gpus"), "torch": info.get("torch")}
