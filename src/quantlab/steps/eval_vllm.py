"""Step 6b (Kaggle T4x2): the three benchmarks of the AWQ W4A16 and the BF16 original in vLLM.

Approved by the owner on 2026-12-08. Same items, prompts and lm-eval call as the Q4_K_M
(`quantlab.bench`, lm-eval @ ad8737ae, D25); vLLM 0.34 in the eval venv, FP16 compute on the T4
(no BF16 on sm75), greedy, max_model_len 4096, seeds 1234. No speed or power measurements (D27).

Tasks (fail_fast=False: setup tasks are required; each benchmark is its own process, so a failure
of one still leaves the others' results):
  setup        environment, cache (BF16 weights of Step 3), the AWQ model of Step 5a (copied to
               local disk; size + SHA-256 of every file checked against config/versions.yaml), uv,
               eval venv
  awq_*        AWQ W4A16 (compressed-tensors, Marlin kernels), tensor parallel 1 (fits one T4)
  copy_bf16_local   BF16 weights to local disk (slow lazy reads from the mount, pilot 2)
  bf16_*       BF16 checkpoint loaded as FP16, tensor parallel 2 (16.3 GB of weights)
Each benchmark: MMLU 1140 (5-shot), HellaSwag 1000 (0-shot), GSM8K 250 (8-shot CoT, chat template,
thinking off, greedy, <= 500 tokens; per-item finish_reason -> truncation rate).

Outputs: /kaggle/working/small/vllm/ (results, logged samples, summaries, VRAM traces).
"""
from __future__ import annotations

import glob
import json
import logging
import shutil
import time
from pathlib import Path

from .. import env
from .. import kaggle_tasks as kt
from ..runlog import Runner, setup_logging

log = logging.getLogger("quantlab")
STEP = "06_eval_vllm"
T_START = time.time()
AWQ_LOCAL = Path("/tmp/granite-4.2-8b-AWQ-W4A16")
BENCHES = ("mmlu_5shot", "hellaswag_0shot", "gsm8k_cot_chat")
# No time limit on the benchmarks (run 1 lost AWQ MMLU at 70 % to a 3600 s limit: MMLU 5-shot is
# ~3.3 M prompt tokens at ~720 tok/s on one T4). The watchdog still stops a job on fatal log patterns
# and when the model has not loaded within 20 min; Kaggle's 12 h session limit is the outer bound.
BENCH_TIMEOUT = {"mmlu_5shot": None, "hellaswag_0shot": None, "gsm8k_cot_chat": None}
MODELS = {"awq": 1, "bf16": 2}                  # name -> tensor parallel size
VENV_OF_TASK = {f"{m}_{b}": kt.VENV_PY["eval"] for m in MODELS for b in BENCHES}


def out_dir(ctx: kt.Ctx) -> Path:
    return ctx.small / "vllm"


def pinned_awq(repo: Path) -> dict:
    import yaml  # noqa: PLC0415

    return yaml.safe_load((repo / "config" / "versions.yaml").read_text())["artifacts"]["awq"]


def locate_awq(ctx: kt.Ctx) -> dict:
    """The AWQ model of Step 5a (kernel output, mounted read-only): copied to local disk, every file
    checked against the pinned sizes and SHA-256."""
    pin = pinned_awq(ctx.repo)
    hits = glob.glob(f"/kaggle/input/**/{pin['dir']}/model.safetensors", recursive=True)
    if not hits:
        raise RuntimeError(f"{pin['dir']} not mounted (kernel_sources must include {pin['kaggle_kernel']})")
    src = Path(hits[0]).parent
    shutil.rmtree(AWQ_LOCAL, ignore_errors=True)
    t = time.time()
    shutil.copytree(src, AWQ_LOCAL)
    copy_s = round(time.time() - t, 1)
    bad = []
    for name, want in pin["files"].items():
        p = AWQ_LOCAL / name
        if not p.exists():
            bad.append(f"{name}: missing")
            continue
        size, sha = p.stat().st_size, kt.sha256_file(p)
        if size != want["bytes"] or sha != want["sha256"]:
            bad.append(f"{name}: {size} B, sha256 {sha}")
    if bad:
        raise RuntimeError("AWQ model differs from the pinned files: " + "; ".join(bad))
    return {"mounted": str(src), "local": str(AWQ_LOCAL), "copy_s": copy_s, "files_checked": len(pin["files"]),
            "extra_files": sorted(set(x.name for x in AWQ_LOCAL.iterdir()) - set(pin["files"]))}


def model_path(ctx: kt.Ctx, model: str) -> Path | None:
    return AWQ_LOCAL if model == "awq" else ctx.bf16


def bench_cmd(ctx: kt.Ctx, model: str, bench: str) -> str:
    return (f"{kt.VENV_PY['eval']} -m quantlab.jobs.vllm_bench --model {model_path(ctx, model)} "
            f"--out {out_dir(ctx)} --name {model} --bench {bench} --tp {MODELS[model]} --max-model-len 4096")


def run_bench(ctx: kt.Ctx, model: str, bench: str) -> dict:
    kt.free_gpus()
    r = kt.run_logged(ctx, f"{model}_{bench}", bench_cmd(ctx, model, bench), timeout=BENCH_TIMEOUT[bench],
                      milestones=[("QL_STAGE loaded", 1200)])
    p = out_dir(ctx) / f"{model}_{bench}_summary.json"
    rec = json.loads(p.read_text()) if p.exists() else {}
    res = {"seconds": r["seconds"], "lm_eval_s": rec.get("seconds"), "load_s": rec.get("load_s"), "n": rec.get("n"),
           "quantization": rec.get("quantization"), "results": rec.get("results"),
           "gpu_mem_after_load": rec.get("gpu_mem_after_load"), "vram_peak_mib": rec.get("vram_peak_mib")}
    if rec.get("generation"):
        res["generation"] = {k: v for k, v in rec["generation"].items() if k != "items"}
    return res


def main(out_root: Path, repo_dir: Path) -> None:
    run(out_root, repo_dir, STEP, [(m, b) for m in MODELS for b in BENCHES])


def run(out_root: Path, repo_dir: Path, step: str, pairs: list[tuple[str, str]]) -> None:
    """Run the (model, benchmark) pairs in order: AWQ ones first, then BF16 (local copy only if needed)."""
    ctx = kt.Ctx(out_root, repo_dir)
    out_dir(ctx).mkdir(parents=True, exist_ok=True)
    setup_logging(ctx.small)
    kt.write_session_info(ctx, step, {"awq": {k: v for k, v in pinned_awq(repo_dir).items() if k != "files"},
                                      "models_tp": MODELS, "pairs": pairs, "bench_timeout_s": BENCH_TIMEOUT})
    r = Runner(ctx.small, step, fail_fast=False)
    awq = [b for m, b in pairs if m == "awq"]
    bf16 = [b for m, b in pairs if m == "bf16"]
    try:
        r.task("environment", env.snapshot, ctx.small / "env", ctx.repo)
        r.task("locate_cache", kt.locate_cache, ctx, False, required=True)
        if awq:
            r.task("locate_awq", locate_awq, ctx, required=True)
        r.task("install_uv", kt.install_uv, ctx, required=True)
        r.task("venv_eval", kt.make_venv, ctx, "eval", required=True)
        for b in awq:
            r.task(f"awq_{b}", run_bench, ctx, "awq", b)
        shutil.rmtree(AWQ_LOCAL, ignore_errors=True)
        if bf16:
            r.task("copy_bf16_local", kt.copy_bf16_local, ctx, required=True)
        for b in bf16:
            r.task(f"bf16_{b}", run_bench, ctx, "bf16", b)
    finally:
        kt.finish(ctx, r, T_START)
    r.finish()
    log.info("%s done in %.0fs: %s", step, time.time() - T_START, r.status.get("overall"))
