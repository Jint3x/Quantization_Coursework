"""Building blocks shared by the Kaggle GPU sessions from Step 5 on.

Taken from `quantlab.steps.pilot_gpu` (which stays unchanged as the record of what the pilot
ran) and generalised: the fail-fast command runner with its watchdog, GPU clean-up, locating the
Step 3 / Step 4b caches, making the llama.cpp tools runnable, copying the BF16 weights to local
disk, and the uv virtual environments.

Every fact these functions rely on is in docs/verified_facts.md (pilot attempts 2-16).
"""
from __future__ import annotations

import glob
import hashlib
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from .config import load_config
from .runlog import Runner, sh

log = logging.getLogger("quantlab")

UV_VERSION = "0.13.13"
UV = f"{sys.executable} -m uv"
LMEVAL_COMMIT = "ad8737ae7fad24cf64e50fc7fc31397bff586b9e"   # D25 (contains lm-eval PR #4012)
LMEVAL_PKG = f"lm-eval @ git+https://github.com/EleutherAI/lm-evaluation-harness@{LMEVAL_COMMIT}"
# Eval venv: driver 580 on Kaggle -> the CUDA 13.0 variant of the pilot (verified_facts §3). The
# vLLM GGUF plugin is dropped (unusable, D22); lm-eval is pinned to a commit instead of 0.4.13 (D25).
VENVS = {
    "eval": {"pkgs": ["vllm==0.34.0", LMEVAL_PKG, "pyyaml"], "torch_backend": "cu130", "min_driver": 580},
    "quant": {"pkgs": ["llmcompressor==0.15.0", "pyyaml"], "torch_backend": "cu129", "min_driver": 525},
}
VENV_PY = {name: f"/tmp/venv-{name}/bin/python" for name in ("eval", "quant", "convert")}

# Log lines that mean a job is already broken: stop it at once instead of waiting.
FATAL_PATTERNS = ["torch.OutOfMemoryError", "CUDA out of memory", "EngineDeadError",
                  "No finite loss", "Segmentation fault", "NCCL error", "QL_FATAL",
                  "cudaErrorMemoryAllocation", "failed to allocate"]
BF16_DIR = "granite-4.2-8b-bf16"
LOCAL_BF16 = Path("/tmp/granite-4.2-8b-bf16")
LLAMA_SRC = Path("/tmp/llama.cpp-src")


class Ctx:
    """Paths and state shared by the tasks of one session."""

    def __init__(self, out_root: Path, repo: Path):
        self.small = out_root / "small"          # fetched into the repo afterwards
        self.cache_out = out_root / "cache"      # big artifacts (model files), not fetched
        self.repo = repo
        self.logs = self.small / "logs"
        self.cfg = load_config(repo / "config" / "experiment.yaml")
        self.bf16: Path | None = None            # original weights (mounted, then local copy)
        self.llama_src: Path | None = None
        self.llama_cpu_bin: Path | None = None
        self.llama_cuda_tar: Path | None = None
        self.llama_cuda_bin: Path | None = None
        self.envvars = dict(os.environ, PYTHONPATH=str(repo / "src"), HF_HOME="/tmp/hf",
                            TOKENIZERS_PARALLELISM="false", VLLM_WORKER_MULTIPROC_METHOD="spawn",
                            PYTHONUNBUFFERED="1")
        for d in (self.small, self.cache_out, self.logs):
            d.mkdir(parents=True, exist_ok=True)


def run_logged(ctx: Ctx, name: str, cmd: str, timeout: int | None = None, cwd: str = "/tmp",
               milestones: list[tuple[str, int]] | None = None) -> dict:
    """Run a command, stream its output into small/logs/<name>.log, raise on failure.

    Lines with QL_STAGE / QL_FATAL (progress markers of our job scripts) are echoed to the
    console, i.e. the Kaggle log, so progress can be followed live.

    Fail-fast watchdog: the whole process group is killed as soon as
      * the hard `timeout` (s) passes,
      * a milestone marker (e.g. "QL_STAGE loaded") has not appeared within its deadline
        (s from start),
      * a line from FATAL_PATTERNS appears in the log."""
    logf = ctx.logs / f"{name}.log"
    t = time.time()
    with open(logf, "a") as f:
        f.write(f"$ {cmd}\n")
        f.flush()
        start_pos = logf.stat().st_size
        # own process group, so a kill stops every child (vLLM workers survived a plain
        # subprocess.run timeout in pilot attempt 2 and kept 8.5 GB of GPU memory)
        p = subprocess.Popen(cmd, shell=True, cwd=cwd, env=ctx.envvars, stdout=f, stderr=subprocess.STDOUT,
                             start_new_session=True)
        reason = None
        pos = start_pos
        partial = ""
        while p.poll() is None:
            time.sleep(5)
            el = time.time() - t
            with open(logf, errors="replace") as r:
                r.seek(pos)
                new = r.read()
                pos = r.tell()
            # echo progress markers to the console (the Kaggle log), job output stays in the file
            lines = (partial + new).split("\n")
            partial = lines.pop()
            for line in lines:
                if "QL_STAGE" in line or "QL_FATAL" in line:
                    log.info("[%s] %s", name, line.strip()[:500])
            hit = next((pat for pat in FATAL_PATTERNS if pat in new), None)
            if hit:
                reason = f"fatal log pattern {hit!r}"
            elif timeout and el > timeout:
                reason = f"timeout {timeout}s"
            else:
                late = [m for m, dl in (milestones or []) if el > dl and not _reached(ctx, name, m)]
                if late:
                    reason = f"milestone {late[0]!r} not reached in time ({dict(milestones)[late[0]]}s)"
            if reason:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
                f.write(f"\n[killed after {el:.0f}s: {reason}]\n")
                f.flush()
                break
    took = round(time.time() - t, 1)
    free_gpus()
    if reason:
        raise RuntimeError(f"{name} stopped early after {took}s: {reason}\n" + _tail(logf, 2500))
    if p.returncode != 0:
        raise RuntimeError(f"{name} failed (exit {p.returncode}) after {took}s:\n{_tail(logf, 3000)}")
    return {"seconds": took}


def _reached(ctx: Ctx, name: str, marker: str) -> bool:
    """Has the marker appeared in the log? (grep, so long logs are not read into memory)"""
    return subprocess.run(["grep", "-qF", marker, str(ctx.logs / f"{name}.log")]).returncode == 0


def _tail(path: Path, n: int) -> str:
    with open(path, "rb") as f:
        f.seek(0, 2)
        f.seek(max(0, f.tell() - n))
        return f.read().decode(errors="replace")


def free_gpus() -> list[str]:
    """Kill any process still holding GPU memory (leftover workers) and wait until it is gone."""
    q = "nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits"

    def pids() -> list[str]:
        return [l for l in sh(q, check=False).strip().splitlines() if l.strip()[:1].isdigit()]

    left = pids()
    for l in left:
        try:
            os.kill(int(l.split(",")[0]), signal.SIGKILL)
        except (ValueError, ProcessLookupError, PermissionError):
            pass
    for _ in range(30):
        if not pids():
            break
        time.sleep(1)
    if left:
        log.warning("killed leftover GPU processes: %s", left)
    return left


def sha256_file(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def files_manifest(root: Path, with_sha: bool = True) -> dict:
    """Size (and SHA-256) of every file under `root`: the record of a produced artifact."""
    files = []
    for p in sorted(x for x in root.rglob("*") if x.is_file()):
        rec = {"file": str(p.relative_to(root)), "bytes": p.stat().st_size}
        if with_sha:
            rec["sha256"] = sha256_file(p)
        files.append(rec)
    return {"root": str(root), "total_bytes": sum(f["bytes"] for f in files), "files": files}


# ------------------------------------------------------------------ inputs
def locate_cache(ctx: Ctx, need_llama: bool) -> dict:
    """Find the Step 3 cache (BF16 weights, llama.cpp CPU tools + Python source) and, if
    needed, the Step 4b CUDA tar under /kaggle/input."""
    hits = glob.glob(f"/kaggle/input/**/{BF16_DIR}/config.json", recursive=True)
    if not hits:
        raise RuntimeError("BF16 cache not mounted; /kaggle/input: " + str(os.listdir("/kaggle/input")))
    ctx.bf16 = Path(hits[0]).parent
    res = {"bf16": str(ctx.bf16), "bf16_files": sorted(os.listdir(ctx.bf16))}
    if need_llama:
        root = ctx.bf16.parent
        ctx.llama_cpu_bin = root / "llama.cpp" / "cpu" / "bin"
        tars = glob.glob("/kaggle/input/**/llama.cpp-cuda.tar.gz", recursive=True)
        if not tars:
            raise RuntimeError("llama.cpp CUDA tar (Step 4b output) not mounted")
        ctx.llama_cuda_tar = Path(tars[0])
        res.update(llama_cpu_bin=str(ctx.llama_cpu_bin), llama_cuda_tar=str(ctx.llama_cuda_tar),
                   llama_cuda_tar_sha256=sha256_file(ctx.llama_cuda_tar))
        want = pinned_cuda_tar_sha256(ctx.repo)
        if res["llama_cuda_tar_sha256"] != want:
            raise RuntimeError(f"CUDA tar sha256 {res['llama_cuda_tar_sha256']} != pinned {want}")
    return res


def pinned_cuda_tar_sha256(repo: Path) -> str:
    import yaml  # noqa: PLC0415

    v = yaml.safe_load((repo / "config" / "versions.yaml").read_text())
    return v["llama_cpp"]["cuda_build"]["archive_sha256"]


def prepare_llama_bins(ctx: Ctx) -> dict:
    """Make the llama.cpp tools runnable: CPU tools (Step 3) copied + chmod (mounted kernel
    output has no exec bit), CUDA tools (Step 4b) extracted from their tar. Fails at once if a
    shared library is missing, a binary does not start or CUDA sees no device."""
    cpu = Path("/tmp/llama-cpu/bin")
    shutil.rmtree(cpu, ignore_errors=True)
    shutil.copytree(ctx.llama_cpu_bin, cpu)
    for f in cpu.iterdir():
        f.chmod(0o755)
    ctx.llama_cpu_bin = cpu
    sh(f"rm -rf /tmp/llama-cuda && mkdir -p /tmp/llama-cuda && tar -xzf '{ctx.llama_cuda_tar}' -C /tmp/llama-cuda")
    ctx.llama_cuda_bin = Path("/tmp/llama-cuda/bin")
    res = {"cpu_tools": sorted(f.name for f in cpu.iterdir()),
           "cuda_tools": sorted(f.name for f in ctx.llama_cuda_bin.iterdir())}

    def ldd() -> str:
        return subprocess.run(["ldd", str(ctx.llama_cuda_bin / "llama-server")], capture_output=True,
                              text=True, env=ctx.envvars).stdout

    out_ldd = ldd()
    if "not found" in out_ldd:
        extra = [d for d in sorted(glob.glob("/usr/local/cuda*/lib64")) + sorted(
            glob.glob("/usr/local/cuda*/targets/x86_64-linux/lib")) if os.path.isdir(d)]
        ctx.envvars["LD_LIBRARY_PATH"] = ":".join(extra + [ctx.envvars.get("LD_LIBRARY_PATH", "")]).rstrip(":")
        res["ld_library_path_added"] = extra
        out_ldd = ldd()
    res["ldd_llama_server"] = out_ldd.strip()
    if "not found" in out_ldd:
        raise RuntimeError("llama-server (CUDA) has missing libraries:\n" + out_ldd)
    for name, b, arg in [("cpu_quantize_help", cpu / "llama-quantize", "--help"),
                         ("cuda_devices", ctx.llama_cuda_bin / "llama-server", "--list-devices")]:
        out = subprocess.run(f"{b} {arg}", shell=True, capture_output=True, text=True, timeout=120,
                             env=ctx.envvars)
        res[name] = (out.stdout + out.stderr)[-800:]
        if out.returncode not in (0, 1) or "Permission denied" in res[name]:
            raise RuntimeError(f"{b.name} {arg} failed (exit {out.returncode}): {res[name]}")
    if "CUDA" not in res["cuda_devices"]:
        raise RuntimeError("llama.cpp CUDA build sees no CUDA device: " + res["cuda_devices"])
    return res


def clone_llama_src(ctx: Ctx) -> dict:
    """Full llama.cpp source at the pinned commit (convert_hf_to_gguf.py imports `conversion/`,
    which the Step 3 cache lacks)."""
    lc = ctx.cfg["prep"]["llama_cpp"]
    run_logged(ctx, "clone_llama_src", f"rm -rf {LLAMA_SRC} && git clone -q --depth 1 --branch {lc['tag']} "
                                       f"{lc['repo']} {LLAMA_SRC}")
    head = sh(f"git -C {LLAMA_SRC} rev-parse HEAD").strip()
    if head != lc["commit"]:
        raise RuntimeError(f"llama.cpp commit mismatch: {head} != {lc['commit']}")
    ctx.llama_src = LLAMA_SRC
    return {"commit": head}


def copy_bf16_local(ctx: Ctx) -> dict:
    """Copy the BF16 weights from the read-only GCS FUSE mount to local disk (lazy mmap reads
    from the mount are very slow, pilot 2; the copy takes 100-125 s)."""
    du = shutil.disk_usage("/tmp")
    need = sum(f.stat().st_size for f in ctx.bf16.iterdir() if f.is_file())
    res = {"tmp_free_gb_before": round(du.free / 1e9, 1), "tmp_total_gb": round(du.total / 1e9, 1), "bytes": need}
    if du.free < need + 60e9:
        raise RuntimeError(f"not enough local disk: {du.free / 1e9:.0f} GB free")
    t = time.time()
    try:
        run_logged(ctx, "copy_bf16_local", f"rm -rf {LOCAL_BF16} && cp -r '{ctx.bf16}' {LOCAL_BF16}", timeout=1200)
    except Exception:
        shutil.rmtree(LOCAL_BF16, ignore_errors=True)
        raise
    s = time.time() - t
    ctx.bf16 = LOCAL_BF16
    res.update(seconds=round(s, 1), mb_per_s=round(need / 2**20 / s, 1),
               tmp_free_gb_after=round(shutil.disk_usage("/tmp").free / 1e9, 1))
    return res


def write_wikitext_txt(ctx: Ctx, path: Path = Path("/tmp/wiki.test.raw")) -> dict:
    """WikiText-2 test as one text file (for llama-perplexity), joined as in config (D16)."""
    from .hfdata import read_rows  # noqa: PLC0415

    p = ctx.cfg["evaluation"]["perplexity"]
    rows = read_rows(p["dataset"], p["revision"], p["file"])
    text = p["join"].join(r["text"] for r in rows)
    path.write_text(text)
    return {"chars": len(text), "path": str(path)}


# ------------------------------------------------------------------ environments
def driver_major() -> int:
    out = sh("nvidia-smi --query-gpu=driver_version --format=csv,noheader", check=False).strip().splitlines()
    return int(out[0].split(".")[0]) if out and out[0][:1].isdigit() else 0


def install_uv(ctx: Ctx) -> dict:
    return run_logged(ctx, "install_uv", f"{sys.executable} -m pip install -q uv=={UV_VERSION}")


def make_venv(ctx: Ctx, name: str) -> dict:
    spec = VENVS[name]
    drv = driver_major()
    if drv < spec["min_driver"]:
        raise RuntimeError(f"NVIDIA driver {drv} < {spec['min_driver']} needed by venv-{name}")
    py = VENV_PY[name]
    r1 = run_logged(ctx, f"venv_{name}", f"{UV} venv -q /tmp/venv-{name} --python {sys.executable}")
    quoted = " ".join(f'"{p}"' for p in spec["pkgs"])
    r2 = run_logged(ctx, f"venv_{name}", f"{UV} pip install --python {py} --torch-backend {spec['torch_backend']} "
                                         f"{quoted}", timeout=1200)
    freeze = _freeze(ctx, name)
    chk = subprocess.run([py, "-c", "import torch;print(torch.__version__, torch.version.cuda, "
                          "torch.cuda.is_available(), torch.cuda.device_count())"],
                         capture_output=True, text=True)
    return {"driver_major": drv, "create_s": r1["seconds"], "install_s": r2["seconds"],
            "torch_check": (chk.stdout + chk.stderr).strip()[-300:], "packages": len(freeze.splitlines()),
            **spec}


def venv_convert(ctx: Ctx) -> dict:
    req = ctx.llama_src / "requirements" / "requirements-convert_hf_to_gguf.txt"
    r1 = run_logged(ctx, "venv_convert", f"{UV} venv -q /tmp/venv-convert --python {sys.executable}")
    r2 = run_logged(ctx, "venv_convert", f"{UV} pip install --python {VENV_PY['convert']} "
                                         f"--index-strategy unsafe-best-match -r {req}", cwd=str(req.parent),
                    timeout=900)
    _freeze(ctx, "convert")
    return {"create_s": r1["seconds"], "install_s": r2["seconds"]}


def _freeze(ctx: Ctx, name: str) -> str:
    freeze = subprocess.run(f"{UV} pip freeze --python {VENV_PY[name]}", shell=True, capture_output=True,
                            text=True).stdout
    (ctx.small / "env").mkdir(parents=True, exist_ok=True)
    (ctx.small / "env" / f"venv_{name}_freeze.txt").write_text(freeze)
    return freeze


def check_venv_order(task_order: list[str], venv_of_task: dict[str, str]) -> dict[str, str]:
    """For the dry runs: a task must not run before the venv whose interpreter it uses
    (pilot attempt 14 failed on exactly this). Returns {task: problem}."""
    builder = {VENV_PY["convert"]: "venv_convert", VENV_PY["quant"]: "venv_quant", VENV_PY["eval"]: "venv_eval"}
    bad = {}
    for task, py in venv_of_task.items():
        if task not in task_order:
            bad[task] = "never ran"
        elif builder[py] not in task_order or task_order.index(builder[py]) > task_order.index(task):
            bad[task] = f"runs before {builder[py]}"
    return bad


def write_session_info(ctx: Ctx, step: str, extra: dict) -> None:
    (ctx.small / "experiment.yaml").write_text((ctx.repo / "config" / "experiment.yaml").read_text())
    (ctx.small / f"{step}_versions.json").write_text(json.dumps(
        {"uv": UV_VERSION, "venvs": VENVS, "lm_eval_commit": LMEVAL_COMMIT, **extra}, indent=2))


def finish(ctx: Ctx, r: Runner, t_start: float) -> None:
    free_gpus()
    r.status["elapsed_s"] = round(time.time() - t_start)
    r._save()
