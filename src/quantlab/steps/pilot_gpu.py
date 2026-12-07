"""Step 4 entry point: pilot on Kaggle T4x2.

Checks every tool on the real hardware and measures timings, so the final plan and
GPU budget can be fixed. Tasks run in order of importance; GPU tasks are skipped
once the internal deadline is reached so the session ends before Kaggle's timeout.

Attempt 3 changes (after runs/2026-12-07_04_pilot_gpu_2): BF16 weights copied to local disk
before loading, probes run in their own process group (killed on timeout, leftover GPU
processes cleaned), full llama.cpp source cloned (convert needs `conversion/`), libcuda passed
to CMake, AWQ loss computed in FP32 (quantlab.awq_patches), FP16 activation range logged.

Environments (built with uv, all pinned):
  /tmp/venv-eval    vLLM + vllm-gguf-plugin 0.0.5 + lm-eval 0.4.13; variant chosen by driver:
                    driver >= 580 -> vLLM 0.34.0 (CUDA 13.0 build, torch 2.14.0+cu130)
                    otherwise     -> vLLM 0.32.0+cu129 (GitHub release wheel, torch 2.13.0+cu129)
                    (vLLM 0.33+ ships CUDA 13.0 builds only; torch 2.14 has no cu129 wheels)
  /tmp/venv-quant   llm-compressor 0.15.0                              (torch 2.13.0+cu129)
  /tmp/venv-convert llama.cpp's convert_hf_to_gguf.py requirements     (torch CPU)
"""
from __future__ import annotations

import glob
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from .. import env
from ..config import load_config
from ..runlog import Runner, setup_logging, sh

log = logging.getLogger("quantlab")
T_START = time.time()
DEADLINE_S = 52 * 60
VLLM_CU129_WHEEL = ("https://github.com/vllm-project/vllm/releases/download/v0.32.0/"
                    "vllm-0.32.0+cu129-cp38-abi3-manylinux_2_28_x86_64.whl")
EVAL_VARIANTS = {
    "cu130": {"min_driver": 580, "torch_backend": "cu130",
              "pkgs": ["vllm==0.34.0", "vllm-gguf-plugin==0.0.5", "lm-eval==0.4.13", "pyyaml"]},
    "cu129": {"min_driver": 525, "torch_backend": "cu129",
              "pkgs": [f"vllm @ {VLLM_CU129_WHEEL}", "vllm-gguf-plugin==0.0.5", "lm-eval==0.4.13", "pyyaml"]},
}
VERSIONS = {
    "uv": "0.13.13",
    "eval_variants": EVAL_VARIANTS,
    "quant": ["llmcompressor==0.15.0", "pyyaml"],
}
TORCH_BACKEND = "cu129"  # quant venv
UV = f"{sys.executable} -m uv"
SMALL_MODEL = ("ibm-granite/granite-4.2-3b", "4e9c275e232f10211ec88644d106a1f6a1b60e06")


class Ctx:
    """Paths and state shared by the tasks."""

    def __init__(self, out_root: Path, repo: Path):
        self.small = out_root / "small"
        self.cache_out = out_root / "cache"
        self.repo = repo
        self.logs = self.small / "logs"
        self.probes = self.small / "probes"
        self.cfg = load_config()
        self.bf16 = None
        self.llama_src = None
        self.llama_cpu_bin = None
        self.build_proc = None
        self.eval_variant = "cu129"
        self.envvars = dict(os.environ, PYTHONPATH=str(repo / "src"), HF_HOME="/tmp/hf",
                            TOKENIZERS_PARALLELISM="false", VLLM_WORKER_MULTIPROC_METHOD="spawn",
                            PYTHONUNBUFFERED="1")


def elapsed() -> float:
    return time.time() - T_START


# Log lines that mean a probe is already broken: stop it at once instead of waiting.
FATAL_PATTERNS = ["torch.OutOfMemoryError", "CUDA out of memory", "EngineDeadError",
                  "No finite loss", "Segmentation fault", "NCCL error", "QL_FATAL"]


def run_logged(ctx: Ctx, name: str, cmd: str, timeout: int | None = None, cwd: str = "/tmp",
               milestones: list[tuple[str, int]] | None = None) -> dict:
    """Run a command, stream output into logs/<name>.log, raise on failure.

    Early exit (fail-fast): the process group is killed as soon as
      * the hard `timeout` (s) passes,
      * a milestone marker (e.g. "QL_STAGE loaded") has not appeared in the log within its
        deadline (s from start) - catches slow/hung loading like attempt 2,
      * a line from FATAL_PATTERNS appears in the log."""
    ctx.logs.mkdir(parents=True, exist_ok=True)
    logf = ctx.logs / f"{name}.log"
    t = time.time()
    with open(logf, "a") as f:
        f.write(f"$ {cmd}\n")
        f.flush()
        start_pos = logf.stat().st_size
        # own process group, so a kill stops every child (vLLM workers survived a plain
        # subprocess.run timeout in attempt 2 and kept 8.5 GB of GPU memory)
        p = subprocess.Popen(cmd, shell=True, cwd=cwd, env=ctx.envvars, stdout=f, stderr=subprocess.STDOUT,
                             start_new_session=True)
        reason = None
        while p.poll() is None:
            time.sleep(5)
            el = time.time() - t
            with open(logf, errors="replace") as r:
                r.seek(start_pos)
                text = r.read()
            hit = next((pat for pat in FATAL_PATTERNS if pat in text), None)
            if hit:
                reason = f"fatal log pattern {hit!r}"
            elif timeout and el > timeout:
                reason = f"timeout {timeout}s"
            else:
                late = [m for m, dl in (milestones or []) if el > dl and m not in text]
                if late:
                    reason = f"milestone {late[0]!r} not reached in time ({dict(milestones)[late[0]]}s)"
            if reason:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
                f.write(f"\n[killed after {el:.0f}s: {reason}]\n")
                f.flush()
                break
    took = round(time.time() - t, 1)
    free_gpus(ctx)
    if reason:
        raise RuntimeError(f"{name} stopped early after {took}s: {reason}\n" + logf.read_text()[-2500:])
    if p.returncode != 0:
        tail = logf.read_text()[-3000:]
        raise RuntimeError(f"{name} failed (exit {p.returncode}) after {took}s:\n{tail}")
    return {"seconds": took}


def free_gpus(ctx: Ctx) -> list[str]:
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


# ------------------------------------------------------------------ tasks
def locate_cache(ctx: Ctx) -> dict:
    hits = glob.glob("/kaggle/input/**/granite-4.2-8b-bf16/config.json", recursive=True)
    if not hits:
        raise RuntimeError("BF16 cache not mounted; /kaggle/input: " + str(os.listdir("/kaggle/input")))
    ctx.bf16 = Path(hits[0]).parent
    root = ctx.bf16.parent
    ctx.llama_src = root / "llama.cpp" / "src"
    ctx.llama_cpu_bin = root / "llama.cpp" / "cpu" / "bin"
    return {"bf16": str(ctx.bf16), "llama_src": str(ctx.llama_src), "llama_cpu_bin": str(ctx.llama_cpu_bin),
            "bf16_files": sorted(os.listdir(ctx.bf16))}


def mount_read_speed(ctx: Ctx) -> dict:
    f = ctx.bf16 / "model-00001-of-00004.safetensors"
    t = time.time()
    sh(f"cat '{f}' > /dev/null")
    s = time.time() - t
    return {"file": f.name, "bytes": f.stat().st_size, "seconds": round(s, 1),
            "mb_per_s": round(f.stat().st_size / 2**20 / s, 1)}


LLAMA_SRC = Path("/tmp/llama.cpp-src")


def clone_llama_src(ctx: Ctx) -> dict:
    """Full llama.cpp source at the pinned commit (the Step 3 cache lacks the `conversion/`
    package that convert_hf_to_gguf.py imports since v1.x)."""
    lc = ctx.cfg["prep"]["llama_cpp"]
    run_logged(ctx, "clone_llama_src", f"rm -rf {LLAMA_SRC} && git clone -q --depth 1 --branch {lc['tag']} "
                                       f"{lc['repo']} {LLAMA_SRC}")
    head = sh(f"git -C {LLAMA_SRC} rev-parse HEAD").strip()
    if head != lc["commit"]:
        raise RuntimeError(f"llama.cpp commit mismatch: {head} != {lc['commit']}")
    ctx.llama_src = LLAMA_SRC
    return {"commit": head}


def find_libcuda() -> str | None:
    """FindCUDAToolkit does not find CUDA::cuda_driver in the Kaggle image. The driver library
    is mounted in /usr/local/nvidia/lib64 (on LD_LIBRARY_PATH, not in the ldconfig cache)."""
    dirs = [d for d in os.environ.get("LD_LIBRARY_PATH", "").split(":") if d]
    dirs += ["/usr/local/nvidia/lib64", "/usr/lib/x86_64-linux-gnu", "/usr/lib64"]
    dirs += sorted(glob.glob("/usr/local/cuda*/lib64/stubs")) + sorted(
        glob.glob("/usr/local/cuda*/targets/x86_64-linux/lib/stubs"))
    for d in dirs:
        for name in ("libcuda.so", "libcuda.so.1"):
            if os.path.exists(os.path.join(d, name)):
                return os.path.join(d, name)
    ld = sh("ldconfig -p | grep -E 'libcuda\\.so(\\.1)? ' || true", check=False)
    hits = [l.split("=>")[-1].strip() for l in ld.splitlines() if "=>" in l]
    return hits[0] if hits else None


def copy_bf16_local(ctx: Ctx) -> dict:
    """Copy the BF16 weights from the read-only GCS FUSE mount to local disk.

    Attempt 2: vLLM's lazy (mmap) safetensors reads from the mount took ~727 s per 5 GB
    shard with two TP ranks, while a sequential `cat` reads ~240 MB/s."""
    du = shutil.disk_usage("/tmp")
    need = sum(f.stat().st_size for f in ctx.bf16.iterdir() if f.is_file())
    res = {"tmp_free_gb_before": round(du.free / 1e9, 1), "tmp_total_gb": round(du.total / 1e9, 1),
           "bytes": need}
    if du.free < need + 25e9:
        res["skipped"] = "not enough local disk; vLLM will read from the mount (eager strategy)"
        return res
    dest = Path("/tmp/granite-4.2-8b-bf16")
    t = time.time()
    try:
        run_logged(ctx, "copy_bf16_local", f"rm -rf {dest} && cp -r '{ctx.bf16}' {dest}")
    except Exception:
        shutil.rmtree(dest, ignore_errors=True)   # a partial copy must not fill the disk
        raise
    s = time.time() - t
    ctx.bf16 = dest
    res.update(seconds=round(s, 1), mb_per_s=round(need / 2**20 / s, 1),
               tmp_free_gb_after=round(shutil.disk_usage("/tmp").free / 1e9, 1))
    return res


def start_cuda_build(ctx: Ctx) -> dict:
    nvcc = shutil.which("nvcc") or next(iter(sorted(glob.glob("/usr/local/cuda*/bin/nvcc"))), None)
    if not nvcc:
        return {"nvcc": None, "note": "no nvcc in GPU image; CUDA build not possible here"}
    lc = ctx.cfg["prep"]["llama_cpp"]
    libcuda = find_libcuda()
    extra = [f"-DCMAKE_CUDA_COMPILER={nvcc}"] + ([f"-DCUDA_cuda_driver_LIBRARY={libcuda}"] if libcuda else [])
    flags = " ".join(lc["common_flags"] + lc["cuda_flags"] + extra)
    if not libcuda:
        raise RuntimeError("libcuda not found (searched LD_LIBRARY_PATH, /usr/local/nvidia/lib64, ...)")
    # configure synchronously (~30 s) so a CMake problem stops the run in the first minute;
    # only the long compile runs in the background
    run_logged(ctx, "llama_cpp_cuda_configure", f"cmake -B build-cuda {flags}", cwd=str(LLAMA_SRC))
    script = f"set -e; cd {LLAMA_SRC}; cmake --build build-cuda --config Release -j 3 --target {' '.join(lc['targets'])}"
    ctx.logs.mkdir(parents=True, exist_ok=True)
    fh = open(ctx.logs / "llama_cpp_cuda_build.log", "w")
    ctx.build_proc = subprocess.Popen(["bash", "-c", script], stdout=fh, stderr=subprocess.STDOUT,
                                      start_new_session=True)
    ctx.build_t0 = time.time()
    return {"nvcc": nvcc, "nvcc_version": sh(f"{nvcc} --version", check=False).strip().splitlines()[-1],
            "libcuda": libcuda, "flags": flags}


def finish_cuda_build(ctx: Ctx, wait_s: int) -> dict:
    if ctx.build_proc is None:
        return {"skipped": "no build started"}
    try:
        ctx.build_proc.wait(timeout=max(wait_s, 1))
    except subprocess.TimeoutExpired:
        return {"state": "still running", "seconds_so_far": round(time.time() - ctx.build_t0)}
    if ctx.build_proc.returncode != 0:
        raise RuntimeError("CUDA build failed; see logs/llama_cpp_cuda_build.log")
    dest = ctx.cache_out / "llama.cpp-cuda" / "bin"
    dest.mkdir(parents=True, exist_ok=True)
    built = []
    for t in ctx.cfg["prep"]["llama_cpp"]["targets"]:
        src = LLAMA_SRC / "build-cuda" / "bin" / t
        if src.exists():
            shutil.copy2(src, dest / t)
            built.append(t)
    ldd = sh(f"ldd {dest / 'llama-bench'} | grep -E 'cuda|cublas' || true", check=False)
    info = {"seconds": round(time.time() - ctx.build_t0), "binaries": built, "ldd_cuda": ldd.strip()}
    (dest.parent / "BUILD_INFO.json").write_text(json.dumps(info, indent=2))
    return info


def driver_major() -> int:
    out = sh("nvidia-smi --query-gpu=driver_version --format=csv,noheader", check=False).strip().splitlines()
    return int(out[0].split(".")[0]) if out and out[0][:1].isdigit() else 0


def choose_eval_variant(ctx: Ctx) -> dict:
    drv = driver_major()
    ctx.eval_variant = "cu130" if drv >= EVAL_VARIANTS["cu130"]["min_driver"] else "cu129"
    return {"driver_major": drv, "chosen": ctx.eval_variant, **EVAL_VARIANTS[ctx.eval_variant]}


def install_uv(ctx: Ctx) -> dict:
    return run_logged(ctx, "install_uv", f"{sys.executable} -m pip install -q uv=={VERSIONS['uv']}")


def make_venv(ctx: Ctx, name: str, pkgs: list[str], torch_backend: str | None) -> dict:
    py = f"/tmp/venv-{name}/bin/python"
    r1 = run_logged(ctx, f"venv_{name}", f"{UV} venv -q /tmp/venv-{name} --python {sys.executable}")
    tb = f"--torch-backend {torch_backend}" if torch_backend else ""
    quoted = " ".join(f'"{p}"' for p in pkgs)
    r2 = run_logged(ctx, f"venv_{name}", f"{UV} pip install --python {py} {tb} {quoted}")
    freeze = subprocess.run(f"{UV} pip freeze --python {py}", shell=True, capture_output=True, text=True).stdout
    (ctx.small / "env").mkdir(parents=True, exist_ok=True)
    (ctx.small / "env" / f"venv_{name}_freeze.txt").write_text(freeze)
    chk = subprocess.run([py, "-c", "import torch;print(torch.__version__, torch.version.cuda, "
                          "torch.cuda.is_available(), torch.cuda.device_count())"],
                         capture_output=True, text=True)
    return {"create_s": r1["seconds"], "install_s": r2["seconds"], "torch_check": (chk.stdout + chk.stderr).strip()[-300:],
            "packages": len(freeze.splitlines())}


def venv_convert(ctx: Ctx) -> dict:
    req = ctx.llama_src / "requirements" / "requirements-convert_hf_to_gguf.txt"
    r1 = run_logged(ctx, "venv_convert", f"{UV} venv -q /tmp/venv-convert --python {sys.executable}")
    r2 = run_logged(ctx, "venv_convert", f"{UV} pip install --python /tmp/venv-convert/bin/python "
                                         f"--index-strategy unsafe-best-match -r {req}", cwd=str(req.parent))
    freeze = subprocess.run(f"{UV} pip freeze --python /tmp/venv-convert/bin/python", shell=True,
                            capture_output=True, text=True).stdout
    (ctx.small / "env" / "venv_convert_freeze.txt").write_text(freeze)
    return {"create_s": r1["seconds"], "install_s": r2["seconds"]}


def download_small_model(ctx: Ctx) -> dict:
    repo, rev = SMALL_MODEL
    code = (f"import time,json;from huggingface_hub import snapshot_download;t=time.time();"
            f"p=snapshot_download('{repo}',revision='{rev}',local_dir='/tmp/granite-4.2-3b',max_workers=8);"
            f"import os;b=sum(os.path.getsize(os.path.join(d,f)) for d,_,fs in os.walk(p) for f in fs);"
            f"print(json.dumps({{'bytes':b,'s':round(time.time()-t,1)}}))")
    out = subprocess.run(["/tmp/venv-quant/bin/python", "-c", code], capture_output=True, text=True,
                         env=ctx.envvars)
    if out.returncode:
        raise RuntimeError(out.stderr[-2000:])
    d = json.loads(out.stdout.strip().splitlines()[-1])
    d["mb_per_s"] = round(d["bytes"] / 2**20 / d["s"], 1)
    return d


def probe(ctx: Ctx, venv: str, module: str, args: str, name: str, timeout: int,
          milestones: list[tuple[str, int]] | None = None) -> dict:
    check_build(ctx)
    return run_logged(ctx, name, f"/tmp/venv-{venv}/bin/python -m quantlab.probes.{module} {args}",
                      timeout=timeout, milestones=milestones)


def check_build(ctx: Ctx) -> None:
    """Fail fast if the background llama.cpp CUDA build has already failed."""
    if ctx.build_proc is not None and ctx.build_proc.poll() not in (None, 0):
        raise RuntimeError("llama.cpp CUDA build failed (exit %s); see logs/llama_cpp_cuda_build.log"
                           % ctx.build_proc.returncode)


def write_wikitext_txt(ctx: Ctx) -> dict:
    from ..hfdata import read_rows  # noqa: PLC0415

    p = ctx.cfg["evaluation"]["perplexity"]
    rows = read_rows(p["dataset"], p["revision"], p["file"])
    text = p["join"].join(r["text"] for r in rows)
    Path("/tmp/wiki.test.raw").write_text(text)
    return {"chars": len(text)}


def gguf_small(ctx: Ctx) -> dict:
    conv = (f"PYTHONPATH={ctx.llama_src / 'gguf-py'} /tmp/venv-convert/bin/python "
            f"{ctx.llama_src / 'convert_hf_to_gguf.py'} /tmp/granite-4.2-3b --outtype f16 --outfile /tmp/g3b-f16.gguf")
    r1 = run_logged(ctx, "gguf_small", conv)
    r2 = run_logged(ctx, "gguf_small", f"{ctx.llama_cpu_bin / 'llama-quantize'} /tmp/g3b-f16.gguf "
                                       f"/tmp/g3b-q4km.gguf Q4_K_M {os.cpu_count()}")
    return {"convert_s": r1["seconds"], "quantize_s": r2["seconds"],
            "f16_bytes": Path("/tmp/g3b-f16.gguf").stat().st_size,
            "q4km_bytes": Path("/tmp/g3b-q4km.gguf").stat().st_size}


def llama_cuda_tests(ctx: Ctx) -> dict:
    b = ctx.cache_out / "llama.cpp-cuda" / "bin"
    if not (b / "llama-bench").exists():
        return {"skipped": "CUDA build not available"}
    res = {}
    out = subprocess.run(f"CUDA_VISIBLE_DEVICES=0 {b}/llama-bench -m /tmp/g3b-q4km.gguf -m /tmp/g3b-f16.gguf "
                         f"-ngl 99 -p 512 -n 128 -r 3 -o json", shell=True, capture_output=True, text=True)
    (ctx.probes / "llama_bench_3b.json").write_text(out.stdout)
    (ctx.logs / "llama_bench_3b.log").write_text(out.stderr)
    res["llama_bench_ok"] = out.returncode == 0
    try:
        res["llama_bench"] = [{"model": r.get("model_type"), "n_prompt": r.get("n_prompt"), "n_gen": r.get("n_gen"),
                               "avg_ts": r.get("avg_ts")} for r in json.loads(out.stdout)]
    except Exception:  # noqa: BLE001
        res["llama_bench_raw_tail"] = out.stdout[-500:]
    t = time.time()
    out = subprocess.run(f"CUDA_VISIBLE_DEVICES=0 {b}/llama-perplexity -m /tmp/g3b-q4km.gguf -f /tmp/wiki.test.raw "
                         f"-c 2048 --chunks 4 -ngl 99", shell=True, capture_output=True, text=True)
    (ctx.logs / "llama_perplexity_3b.log").write_text(out.stdout + out.stderr)
    res["llama_perplexity_ok"] = out.returncode == 0
    res["llama_perplexity_s"] = round(time.time() - t, 1)
    res["llama_perplexity_tail"] = (out.stdout + out.stderr)[-600:]
    return res


def skip_confirmed(r: Runner, name: str) -> None:
    r.status["tasks"][name] = {"state": "confirmed", "reason": "skipped, already confirmed: " + CONFIRMED[name]}
    r._save()
    log.info("=== task %s: skipped (confirmed earlier)", name)


def guarded(r: Runner, name: str, fn, *args, min_left_s: int = 0, **kw):
    left = DEADLINE_S - elapsed()
    if left < min_left_s:
        r.status["tasks"][name] = {"state": "skipped", "reason": f"deadline: {round(left)}s left, need {min_left_s}"}
        r._save()
        log.warning("skip %s (deadline)", name)
        return None
    return r.task(name, fn, *args, **kw)


# ------------------------------------------------------------------ main
def main(out_root: Path, repo_dir: Path) -> None:
    ctx = Ctx(out_root, repo_dir)
    for d in (ctx.small, ctx.cache_out, ctx.probes):
        d.mkdir(parents=True, exist_ok=True)
    setup_logging(ctx.small)
    (ctx.small / "experiment.yaml").write_text((repo_dir / "config" / "experiment.yaml").read_text())
    (ctx.small / "pilot_versions.json").write_text(json.dumps(
        {"versions": VERSIONS, "torch_backend": TORCH_BACKEND, "small_model": SMALL_MODEL}, indent=2))
    r = Runner(ctx.small, "04_pilot_gpu", fail_fast=True)
    try:
        _run_tasks(ctx, r)
    finally:
        if ctx.build_proc is not None and ctx.build_proc.poll() is None:
            os.killpg(ctx.build_proc.pid, signal.SIGKILL)
            r.status["note_cuda_build"] = "killed at end of pilot (unfinished)"
        free_gpus(ctx)
        r.status["elapsed_s"] = round(elapsed())
        r._save()
    r.finish()
    log.info("pilot done in %.0fs: %s", elapsed(), r.status.get("overall"))


# Checks already confirmed in an earlier attempt that produce nothing later tasks need:
# skipped on reruns (recorded as "confirmed"). Tasks that create inputs (venvs, model copies,
# files) always run.
CONFIRMED = {
    "mount_read_speed": "runs/2026-12-07_04_pilot_gpu_2: 5.34 GB in 21.2 s = 240 MB/s",
}

LOADED = "QL_STAGE loaded"   # printed by every probe right after its model is loaded


def _run_tasks(ctx: Ctx, r: Runner) -> None:
    P = str(ctx.probes)

    r.task("environment", env.snapshot, ctx.small / "env", ctx.repo)
    r.task("locate_cache", locate_cache, ctx, required=True)
    r.task("clone_llama_src", clone_llama_src, ctx, required=True)
    r.task("cuda_build_start", start_cuda_build, ctx)
    r.task("install_uv", install_uv, ctx, required=True)
    r.task("eval_variant", choose_eval_variant, ctx)
    ev = EVAL_VARIANTS[ctx.eval_variant]
    r.task("venv_eval", make_venv, ctx, "eval", ev["pkgs"], ev["torch_backend"])
    r.task("venv_quant", make_venv, ctx, "quant", VERSIONS["quant"], TORCH_BACKEND)
    r.task("venv_convert", venv_convert, ctx)
    skip_confirmed(r, "mount_read_speed")
    r.task("download_small_model", download_small_model, ctx)
    r.task("copy_bf16_local", copy_bf16_local, ctx)

    eager = " --load-strategy eager" if str(ctx.bf16).startswith("/kaggle/input") else ""
    guarded(r, "vllm_bf16", probe, ctx, "eval", "vllm_probe",
            f"--model {ctx.bf16} --out {P} --name bf16 --tp 2 --lm-eval{eager}", "vllm_bf16", 1500,
            milestones=[(LOADED, 720), ("QL_STAGE speed_done", 1000)], min_left_s=900)
    guarded(r, "hf_ppl_bf16", probe, ctx, "quant", "hf_ppl_probe",
            f"--model {ctx.bf16} --out {P} --name bf16 --windows 4", "hf_ppl_bf16", 900,
            milestones=[(LOADED, 300)], min_left_s=420)
    guarded(r, "awq_3b", probe, ctx, "quant", "awq_probe",
            f"--model /tmp/granite-4.2-3b --save /tmp/awq3b --out {P} --n 32 --seq-len 512", "awq_3b", 1200,
            milestones=[(LOADED, 180)], min_left_s=480)
    r.task("wikitext_txt", write_wikitext_txt, ctx)
    r.task("gguf_small", gguf_small, ctx)
    if (Path("/tmp/awq3b") / "config.json").exists():
        guarded(r, "vllm_awq3b", probe, ctx, "eval", "vllm_probe",
                f"--model /tmp/awq3b --out {P} --name awq3b --tp 1", "vllm_awq3b", 600,
                milestones=[(LOADED, 420)], min_left_s=300)
    r.task("cuda_build_check", check_build, ctx)
    r.task("cuda_build_finish", finish_cuda_build, ctx, int(max(60, DEADLINE_S - elapsed() - 360)))
    guarded(r, "llama_cuda_tests", llama_cuda_tests, ctx, min_left_s=150)
    if Path("/tmp/g3b-q4km.gguf").exists():
        guarded(r, "vllm_gguf3b", probe, ctx, "eval", "vllm_probe",
                f"--model /tmp/g3b-q4km.gguf --tokenizer /tmp/granite-4.2-3b --hf-config /tmp/granite-4.2-3b "
                f"--out {P} --name gguf3b --tp 1", "vllm_gguf3b", 500,
                milestones=[(LOADED, 420)], min_left_s=240)
