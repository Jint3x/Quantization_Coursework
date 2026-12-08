"""Step 5a entry point (Kaggle T4x2): AWQ W4A16 of granite-4.2-8b, then a vLLM smoke check.

Runs in parallel with Step 5b (GGUF, `quantize_gguf.py`) in a separate notebook, so that a failure
of one does not stop the other (owner's decision, 2026-12-08). Both notebooks use T4x2.

Tasks (fail fast: the first failed task ends the session, Runner(fail_fast=True)):
  environment, locate_cache  -> BF16 weights from kernel jint3x/qc-03-prep-cpu
  copy_bf16_local            -> /tmp (lazy reads from the FUSE mount are slow)
  install_uv, venv_quant, venv_eval
  awq_quantize               -> quantlab.jobs.awq_quantize (full calibration, D24; ~2.8 h estimated;
                                stops itself if the projected time exceeds MAX_AWQ_HOURS)
  awq_manifest               -> size + SHA-256 of every file of the checkpoint
  vllm_awq_smoke             -> vLLM 0.34 TP=1: load, chat, speed b1/b8, a few lm-eval items

Outputs: /kaggle/working/cache/granite-4.2-8b-AWQ-W4A16/ (checkpoint, ~5.5 GB, later uploaded to
HF from the agent container), /kaggle/working/small/ (logs, status, per-layer AWQ record, memory
samples, smoke results) - only small/ is fetched into the repo.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

from .. import env
from .. import kaggle_tasks as kt
from ..runlog import Runner, setup_logging

log = logging.getLogger("quantlab")
STEP = "05a_quantize_awq"
T_START = time.time()
AWQ_NAME = "granite-4.2-8b-AWQ-W4A16"
MAX_AWQ_HOURS = 5.5            # projected AWQ time above this -> stop (estimate 2.8 h)
AWQ_TIMEOUT_S = int(6.5 * 3600)
# Interpreter of each job; the dry run checks that the venv is built before the task.
VENV_OF_TASK = {"awq_quantize": kt.VENV_PY["quant"], "vllm_awq_smoke": kt.VENV_PY["eval"]}


def awq_cmd(ctx: kt.Ctx) -> str:
    return (f"{kt.VENV_PY['quant']} -m quantlab.jobs.awq_quantize --model {ctx.bf16} "
            f"--save {ctx.cache_out / AWQ_NAME} --out {ctx.small / 'awq'} --n 256 --seq-len 1024 "
            f"--awq-offload cuda:1 --seq-offload cpu --max-hours {MAX_AWQ_HOURS}")


def awq_quantize(ctx: kt.Ctx) -> dict:
    # milestones: model loaded; first decoder layer done (subgraph 2, includes cache set-up);
    # time projection printed after subgraph 5 (the job itself stops if it is over budget)
    r = kt.run_logged(ctx, "awq_quantize", awq_cmd(ctx), timeout=AWQ_TIMEOUT_S,
                      milestones=[("QL_STAGE loaded", 1200), ("QL_STAGE awq_subgraph 2/", 3000),
                                  ("QL_STAGE projection", 4500)])
    rec = _read_json(ctx.small / "awq" / "awq_quantize.json")
    keep = ("load_s", "oneshot_s", "save_s", "saved_bytes", "max_rss_gib", "min_mem_available_gib",
            "vram_peak_gib", "projection", "calibration", "loss_stats", "saved_dtype")
    return {"seconds": r["seconds"], **{k: rec.get(k) for k in keep}}


def awq_manifest(ctx: kt.Ctx) -> dict:
    m = kt.files_manifest(ctx.cache_out / AWQ_NAME)
    (ctx.small / "awq" / "awq_files.json").write_text(json.dumps(m, indent=2))
    return {"total_bytes": m["total_bytes"], "files": len(m["files"])}


def vllm_smoke_cmd(ctx: kt.Ctx) -> str:
    return (f"{kt.VENV_PY['eval']} -m quantlab.probes.vllm_probe --model {ctx.cache_out / AWQ_NAME} "
            f"--out {ctx.small / 'awq'} --name awq8b_tp1 --tp 1 --lm-eval --batches 1,8 "
            f"--mmlu-subjects 3 --hellaswag-n 10 --gsm8k-n 3")


def vllm_awq_smoke(ctx: kt.Ctx) -> dict:
    r = kt.run_logged(ctx, "vllm_awq_smoke", vllm_smoke_cmd(ctx), timeout=1800,
                      milestones=[("QL_STAGE loaded", 900)])
    rec = _read_json(ctx.small / "awq" / "awq8b_tp1_vllm_probe.json")
    return {"seconds": r["seconds"], "load_s": rec.get("load_s"), "gpu_mem_after_load": rec.get("gpu_mem_after_load"),
            "chat": [c.get("output", "")[:200] for c in rec.get("chat", [])],
            "speed": [{k: s.get(k) for k in ("batch", "prefill_tok_per_s", "decode_tok_per_s_aggregate")}
                      for s in rec.get("speed", [])],
            "lm_eval": {k: v.get("results") for k, v in (rec.get("lm_eval") or {}).items()}}


def _read_json(p: Path) -> dict:
    return json.loads(p.read_text()) if p.exists() else {}


def main(out_root: Path, repo_dir: Path) -> None:
    ctx = kt.Ctx(out_root, repo_dir)
    (ctx.small / "awq").mkdir(parents=True, exist_ok=True)
    setup_logging(ctx.small)
    kt.write_session_info(ctx, STEP, {"awq_name": AWQ_NAME, "max_awq_hours": MAX_AWQ_HOURS,
                                      "awq_cmd": awq_cmd(ctx), "vllm_smoke_cmd": vllm_smoke_cmd(ctx)})
    r = Runner(ctx.small, STEP, fail_fast=True)
    try:
        r.task("environment", env.snapshot, ctx.small / "env", ctx.repo)
        r.task("locate_cache", kt.locate_cache, ctx, False, required=True)
        r.task("copy_bf16_local", kt.copy_bf16_local, ctx)
        r.task("install_uv", kt.install_uv, ctx)
        r.task("venv_quant", kt.make_venv, ctx, "quant")
        r.task("venv_eval", kt.make_venv, ctx, "eval")
        r.task("awq_quantize", awq_quantize, ctx)
        r.task("awq_manifest", awq_manifest, ctx)
        r.task("vllm_awq_smoke", vllm_awq_smoke, ctx)
    finally:
        kt.finish(ctx, r, T_START)
    r.finish()
    log.info("%s done in %.0fs: %s", STEP, time.time() - T_START, r.status.get("overall"))
