"""Step 6c (Kaggle T4x2): perplexity and exact KL divergence of the AWQ W4A16 against the BF16
original in HF transformers (quant venv: transformers + compressed-tensors + accelerate, the
stack the pilot's HF probe used).

Approved by the owner on 2026-12-08. WikiText-2 test, all 141 windows of 2048 tokens, all tokens
after the first scored (config/experiment.yaml -> evaluation.perplexity), FP16 compute, both
models split over the two T4s (`quantlab.jobs.hf_ppl`).

Tasks (setup and the reference are required, the AWQ comparison needs them):
  setup              environment, cache (BF16 weights), the AWQ model of Step 5a (copied; sizes +
                     SHA-256 checked against config/versions.yaml), uv, quant venv, local BF16 copy
  ppl_bf16_reference BF16 as FP16: PPL + FP16 logits of every scored position to /tmp (58 GB, D23);
                     self-check of 2 windows (recomputed = saved)
  ppl_awq_kld        AWQ: PPL, exact full-vocabulary KL(P_bf16 || P_awq) per token, top-1
                     agreement, p(correct) under both; per-token parquet
The reference logits are deleted at the end.
Outputs: /kaggle/working/small/hf_ppl/ (summaries, per-token parquet files).
"""
from __future__ import annotations

import json
import logging
import shutil
import time
from pathlib import Path

from .. import env
from .. import kaggle_tasks as kt
from ..runlog import Runner, setup_logging
from . import eval_vllm

log = logging.getLogger("quantlab")
STEP = "06_eval_hfppl"
T_START = time.time()
REF_DIR = Path("/tmp/ref_logits_bf16")
TIMEOUT = None                       # no time limit (see eval_vllm.BENCH_TIMEOUT)
VENV_OF_TASK = {"ppl_bf16_reference": kt.VENV_PY["quant"], "ppl_awq_kld": kt.VENV_PY["quant"]}


def out_dir(ctx: kt.Ctx) -> Path:
    return ctx.small / "hf_ppl"


def ppl_cmd(ctx: kt.Ctx, name: str) -> str:
    model = eval_vllm.AWQ_LOCAL if name == "awq" else ctx.bf16
    mode = "compare" if name == "awq" else "reference --self-check 2"
    return (f"{kt.VENV_PY['quant']} -m quantlab.jobs.hf_ppl --model {model} --name {name} --out {out_dir(ctx)} "
            f"--ref-dir {REF_DIR} --mode {mode}")


def run_ppl(ctx: kt.Ctx, name: str) -> dict:
    kt.free_gpus()
    if name == "bf16":
        free = shutil.disk_usage("/tmp").free
        if free < 100e9:
            raise RuntimeError(f"only {free / 1e9:.0f} GB free on /tmp; the reference logits need ~58 GB")
    r = kt.run_logged(ctx, f"ppl_{name}_{'reference' if name == 'bf16' else 'kld'}", ppl_cmd(ctx, name),
                      timeout=TIMEOUT, milestones=[("QL_STAGE loaded", 900)])
    p = out_dir(ctx) / f"{name}_hf_ppl.json"
    rec = json.loads(p.read_text()) if p.exists() else {}
    keys = ("load_s", "ppl", "ppl_se_windows", "scored_tokens", "nonfinite_logits", "forward_s", "io_s",
            "vram_peak_mib", "self_check", "ref_bytes", "ppl_ref", "ppl_ratio", "kld", "top1_agreement",
            "kld_by_position", "layer_types")
    return {"seconds": r["seconds"], **{k: rec[k] for k in keys if k in rec}}


def main(out_root: Path, repo_dir: Path) -> None:
    ctx = kt.Ctx(out_root, repo_dir)
    out_dir(ctx).mkdir(parents=True, exist_ok=True)
    setup_logging(ctx.small)
    kt.write_session_info(ctx, STEP, {"awq": {k: v for k, v in eval_vllm.pinned_awq(repo_dir).items() if k != "files"},
                                      "ref_dir": str(REF_DIR), "timeout_s": TIMEOUT})
    r = Runner(ctx.small, STEP, fail_fast=False)
    try:
        r.task("environment", env.snapshot, ctx.small / "env", ctx.repo)
        r.task("locate_cache", kt.locate_cache, ctx, False, required=True)
        r.task("locate_awq", eval_vllm.locate_awq, ctx, required=True)
        r.task("install_uv", kt.install_uv, ctx, required=True)
        r.task("venv_quant", kt.make_venv, ctx, "quant", required=True)
        r.task("copy_bf16_local", kt.copy_bf16_local, ctx, required=True)
        r.task("ppl_bf16_reference", run_ppl, ctx, "bf16", required=True)
        r.task("ppl_awq_kld", run_ppl, ctx, "awq")
    finally:
        shutil.rmtree(REF_DIR, ignore_errors=True)
        kt.finish(ctx, r, T_START)
    r.finish()
    log.info("%s done in %.0fs: %s", STEP, time.time() - T_START, r.status.get("overall"))
