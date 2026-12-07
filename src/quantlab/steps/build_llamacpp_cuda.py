"""Step 4b entry point: build llama.cpp with CUDA (sm_75) in a free Kaggle CPU session.

Why: compiling in a GPU session took > 33 min for 52 % of the build (pilot attempt 10)
and wastes GPU quota. The CUDA 13.0 toolkit comes from PyPI (nvcc 13.0.88 = the Kaggle
GPU image's nvcc); the binaries link libcudart/libcublas 13 dynamically, which the GPU image
provides in /usr/local/cuda/lib64.

Output (kernel output = /kaggle/working):
  small/  -> copied into the GitHub repo (logs, status, BUILD_INFO)
  cache/llama.cpp-cuda.tar.gz  -> mounted by later GPU notebooks via kernel_sources.
  A tar keeps the executable bit, which plain kernel output files lose (attempt 10).
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

from .. import env
from ..config import load_config
from ..runlog import Runner, setup_logging, sh

log = logging.getLogger("quantlab")
TK_VENV = Path("/tmp/cudatk")
SRC = Path("/tmp/llama.cpp-src")


def toolkit_root() -> Path:
    py = f"python{sys.version_info.major}.{sys.version_info.minor}"
    return TK_VENV / "lib" / py / "site-packages" / "nvidia" / "cu13"


def install_toolkit(cfg: dict, logs: Path) -> dict:
    pkgs = cfg["prep"]["llama_cpp"]["cuda_cpu_build"]["toolkit_pip"]
    t = time.time()
    sh(f"{sys.executable} -m pip install -q uv==0.13.13", log_file=logs / "toolkit.log")
    sh(f"{sys.executable} -m uv venv -q {TK_VENV} --python {sys.executable}", log_file=logs / "toolkit.log")
    sh(f"{sys.executable} -m uv pip install --python {TK_VENV}/bin/python " + " ".join(f'"{p}"' for p in pkgs),
       log_file=logs / "toolkit.log")
    root = toolkit_root()
    # nvcc.profile expects <root>/targets/x86_64-linux/{include,lib}; CMake wants unversioned .so names
    (root / "targets").mkdir(exist_ok=True)
    for link, target in [(root / "targets" / "x86_64-linux", root), (root / "lib64", Path("lib"))]:
        if not link.exists():
            link.symlink_to(target)
    for lib in ("libcudart", "libcublas", "libcublasLt"):
        so = root / "lib" / f"{lib}.so"
        if not so.exists():
            so.symlink_to(f"{lib}.so.13")
    ver = sh(f"{root}/bin/nvcc --version").strip().splitlines()[-1]
    return {"root": str(root), "nvcc": ver, "packages": pkgs, "seconds": round(time.time() - t, 1)}


def clone(cfg: dict, logs: Path) -> dict:
    lc = cfg["prep"]["llama_cpp"]
    sh(f"rm -rf {SRC} && git clone -q --depth 1 --branch {lc['tag']} {lc['repo']} {SRC}", log_file=logs / "clone.log")
    head = sh(f"git -C {SRC} rev-parse HEAD").strip()
    if head != lc["commit"]:
        raise RuntimeError(f"llama.cpp commit {head} != {lc['commit']}")
    return {"commit": head}


def build(cfg: dict, logs: Path) -> dict:
    lc = cfg["prep"]["llama_cpp"]
    root = toolkit_root()
    flags = (lc["common_flags"] + lc["cuda_flags"] + lc["cuda_cpu_build"]["extra_flags"]
             + [f"-DCMAKE_CUDA_COMPILER={root}/bin/nvcc", f"-DCUDAToolkit_ROOT={root}"])
    envp = f"PATH={root}/bin:$PATH"
    t = time.time()
    sh(f"{envp} cmake -B build-cuda {' '.join(flags)}", cwd=SRC, log_file=logs / "cmake_configure.log")
    t_cfg = time.time() - t
    jobs = os.cpu_count() or 4
    # stream the long compile into its own log
    with open(logs / "cmake_build.log", "w") as f:
        p = subprocess.run(f"{envp} cmake --build build-cuda --config Release -j {jobs} --target "
                           + " ".join(lc["targets"]), shell=True, cwd=SRC, stdout=f, stderr=subprocess.STDOUT)
    if p.returncode:
        raise RuntimeError(f"build failed (exit {p.returncode}); see logs/cmake_build.log")
    return {"flags": flags, "jobs": jobs, "configure_s": round(t_cfg, 1), "build_s": round(time.time() - t - t_cfg, 1)}


def package(cfg: dict, cache: Path, small: Path) -> dict:
    lc = cfg["prep"]["llama_cpp"]
    bindir = SRC / "build-cuda" / "bin"
    info = {"commit": lc["commit"], "tag": lc["tag"], "binaries": {}}
    for t in lc["targets"]:
        b = bindir / t
        if not b.exists():
            raise RuntimeError(f"missing binary {t}")
        info["binaries"][t] = {"bytes": b.stat().st_size, "sha256": hashlib.sha256(b.read_bytes()).hexdigest()}
    info["ldd_llama_bench"] = sh(f"ldd {bindir / 'llama-bench'}", check=False).strip()
    cache.mkdir(parents=True, exist_ok=True)
    tar = cache / "llama.cpp-cuda.tar.gz"
    with tarfile.open(tar, "w:gz") as tf:
        for t in lc["targets"]:
            tf.add(bindir / t, arcname=f"bin/{t}")
    info["tar"] = {"path": "cache/llama.cpp-cuda.tar.gz", "bytes": tar.stat().st_size,
                   "sha256": hashlib.sha256(tar.read_bytes()).hexdigest()}
    (small / "BUILD_INFO.json").write_text(json.dumps(info, indent=2))
    return {"binaries": list(info["binaries"]), "tar_bytes": info["tar"]["bytes"]}


def main(out_root: Path, repo_dir: Path) -> None:
    small, cache = out_root / "small", out_root / "cache"
    logs = small / "logs"
    for d in (logs, cache):
        d.mkdir(parents=True, exist_ok=True)
    setup_logging(small)
    cfg = load_config()
    r = Runner(small, "04b_llamacpp_cuda", fail_fast=True)
    r.task("environment", env.snapshot, small / "env", repo_dir)
    r.task("toolkit", install_toolkit, cfg, logs)
    r.task("clone", clone, cfg, logs)
    r.task("build", build, cfg, logs)
    r.task("package", package, cfg, cache, small)
    r.finish()
    log.info("done: %s", r.status.get("overall"))
