"""Step 5b entry point (Kaggle T4x2): GGUF Q4_K_M of granite-4.2-8b with llama.cpp, then GPU checks.

Runs in parallel with Step 5a (AWQ, `quantize_awq.py`) in a separate notebook, so a failure of one
does not stop the other (owner's decision, 2026-12-08). Both use T4x2 (hard requirement: all
quantization on Kaggle 2x T4); conversion and `llama-quantize` use only the CPU, the GPUs are used
by the checks at the end.

Recipe (config/experiment.yaml -> quantization.gguf, D2/D3):
  HF safetensors (BF16) --convert_hf_to_gguf.py --outtype bf16--> BF16 GGUF (lossless, /tmp)
  BF16 GGUF --llama-quantize Q4_K_M, 4 threads, no imatrix--> Q4_K_M GGUF (kept as output)
  HF safetensors --convert --outtype f16--> F16 GGUF (/tmp): the llama.cpp baseline of D22, used
  here for the KLD check; too big to keep next to the Q4_K_M (20 GB output limit), regenerated in
  Step 6.

Checks (fail fast):
  gguf_info      per-tensor types / bytes / bits per weight of all three files (D20, §2.2.10)
  smoke_q4km     CUDA llama-server, 1 GPU: tokens == HF (no BOS), chat, lm-eval @ ad8737ae with
                 GGUFChatLM on a few MMLU / HellaSwag / GSM8K items (all log-likelihoods finite)
  smoke_f16      CUDA llama-server, F16 split over both GPUs: tokens, chat
  kld_check      llama-perplexity: F16 (2 GPUs) writes the KLD base, Q4_K_M (1 GPU) is compared,
                 8 windows of 2048 tokens - first 8B quality number, and the Step 6 path tested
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
STEP = "05b_quantize_gguf"
T_START = time.time()
Q4_NAME = "granite-4.2-8b-Q4_K_M.gguf"
BF16_GGUF = Path("/tmp/granite-4.2-8b-BF16.gguf")
F16_GGUF = Path("/tmp/granite-4.2-8b-F16.gguf")
KLD_BASE = Path("/tmp/granite-4.2-8b-F16.kld-base.bin")
KLD_CHUNKS = 8
VENV_OF_TASK = {"convert_bf16": kt.VENV_PY["convert"], "convert_f16": kt.VENV_PY["convert"],
                "gguf_info": kt.VENV_PY["convert"], "smoke_q4km": kt.VENV_PY["eval"],
                "smoke_f16": kt.VENV_PY["eval"]}


def q4_path(ctx: kt.Ctx) -> Path:
    return ctx.cache_out / Q4_NAME


def convert_cmd(ctx: kt.Ctx, outtype: str, outfile: Path) -> str:
    return (f"PYTHONPATH={ctx.llama_src / 'gguf-py'} {kt.VENV_PY['convert']} "
            f"{ctx.llama_src / 'convert_hf_to_gguf.py'} {ctx.bf16} --outtype {outtype} --outfile {outfile} "
            f"--model-name granite-4.2-8b")


def convert(ctx: kt.Ctx, outtype: str, outfile: Path) -> dict:
    r = kt.run_logged(ctx, f"convert_{outtype}", convert_cmd(ctx, outtype, outfile), timeout=2400)
    return {"seconds": r["seconds"], "bytes": outfile.stat().st_size if outfile.exists() else None}


def quantize_cmd(ctx: kt.Ctx) -> str:
    nthreads = ctx.cfg["quantization"]["gguf"]["nthreads"]
    return f"{ctx.llama_cpu_bin / 'llama-quantize'} {BF16_GGUF} {q4_path(ctx)} Q4_K_M {nthreads}"


def quantize_q4km(ctx: kt.Ctx) -> dict:
    r = kt.run_logged(ctx, "quantize_q4km", quantize_cmd(ctx), timeout=3600)
    q = q4_path(ctx)
    res = {"seconds": r["seconds"], "bytes": q.stat().st_size if q.exists() else None}
    if BF16_GGUF.exists() and q.exists():
        res["ratio_vs_bf16_gguf"] = round(q.stat().st_size / BF16_GGUF.stat().st_size, 4)
    return res


def gguf_info(ctx: kt.Ctx) -> dict:
    res = {}
    for tag, f in (("q4km", q4_path(ctx)), ("bf16", BF16_GGUF), ("f16", F16_GGUF)):
        out = ctx.small / "gguf" / f"{tag}_gguf_info.json"
        kt.run_logged(ctx, "gguf_info", f"PYTHONPATH={ctx.llama_src / 'gguf-py'}:{ctx.repo / 'src'} "
                                        f"{kt.VENV_PY['convert']} -m quantlab.jobs.gguf_info {f} {out}", timeout=900)
        rec = _read_json(out)
        res[tag] = {"file_bytes": rec.get("file_bytes"), "bpw_overall": rec.get("bpw_overall"),
                    "by_type": {k: v["tensors"] for k, v in (rec.get("by_type") or {}).items()}}
    return res


def checksums(ctx: kt.Ctx) -> dict:
    m = kt.files_manifest(ctx.cache_out)
    m["intermediates"] = [{"file": f.name, "bytes": f.stat().st_size, "sha256": kt.sha256_file(f)}
                          for f in (BF16_GGUF, F16_GGUF) if f.exists()]
    (ctx.small / "gguf" / "gguf_files.json").write_text(json.dumps(m, indent=2))
    return {"q4km": m["files"], "intermediates": m["intermediates"]}


def smoke_cmd(ctx: kt.Ctx, name: str, model: Path, gpus: str, split: bool, lm_eval: bool) -> str:
    return (f"{kt.VENV_PY['eval']} -m quantlab.jobs.gguf_smoke --server {ctx.llama_cuda_bin / 'llama-server'} "
            f"--model {model} --tokenizer {ctx.bf16} --out {ctx.small / 'gguf'} --name {name} --gpus {gpus}"
            + (" --split-layer" if split else "") + (" --lm-eval" if lm_eval else ""))


def smoke(ctx: kt.Ctx, name: str, model: Path, gpus: str, split: bool, lm_eval: bool) -> dict:
    r = kt.run_logged(ctx, f"smoke_{name}", smoke_cmd(ctx, name, model, gpus, split, lm_eval), timeout=2400,
                      milestones=[("QL_STAGE loaded", 900)])
    rec = _read_json(ctx.small / "gguf" / f"{name}_gguf_smoke.json")
    return {"seconds": r["seconds"], "server_start_s": rec.get("server_start_s"),
            "gpu_mem_after_load": rec.get("gpu_mem_after_load"), "tokens": rec.get("tokens"),
            "chat": [c.get("output", "")[:200] for c in rec.get("chat", [])],
            "lm_eval": {k: {"results": v.get("results"), "all_finite": v.get("all_finite")}
                        for k, v in (rec.get("lm_eval") or {}).items()}}


def kld_cmds(ctx: kt.Ctx) -> list[tuple[str, str]]:
    b = ctx.llama_cuda_bin / "llama-perplexity"
    common = f"-f /tmp/wiki.test.raw -c 2048 --chunks {KLD_CHUNKS} -ngl 99 --seed 1234"
    return [("ppl_f16_base", f"CUDA_VISIBLE_DEVICES=0,1 {b} -m {F16_GGUF} {common} -sm layer "
                             f"--kl-divergence-base {KLD_BASE}"),
            ("ppl_q4km_kld", f"CUDA_VISIBLE_DEVICES=0 {b} -m {q4_path(ctx)} {common} "
                             f"--kl-divergence-base {KLD_BASE} --kl-divergence")]


def kld_check(ctx: kt.Ctx) -> dict:
    res = {}
    for name, cmd in kld_cmds(ctx):
        res[name + "_s"] = kt.run_logged(ctx, name, cmd, timeout=1200)["seconds"]
    if KLD_BASE.exists():
        res["kld_base_bytes"] = KLD_BASE.stat().st_size
        KLD_BASE.unlink()
    log_q = ctx.logs / "ppl_q4km_kld.log"
    res["kld_tail"] = log_q.read_text()[-2500:] if log_q.exists() else None
    return res


def _read_json(p: Path) -> dict:
    return json.loads(p.read_text()) if p.exists() else {}


def main(out_root: Path, repo_dir: Path) -> None:
    ctx = kt.Ctx(out_root, repo_dir)
    (ctx.small / "gguf").mkdir(parents=True, exist_ok=True)
    setup_logging(ctx.small)
    kt.write_session_info(ctx, STEP, {"q4_name": Q4_NAME, "kld_chunks": KLD_CHUNKS})
    r = Runner(ctx.small, STEP, fail_fast=True)
    try:
        r.task("environment", env.snapshot, ctx.small / "env", ctx.repo)
        r.task("locate_cache", kt.locate_cache, ctx, True, required=True)
        r.task("llama_bins", kt.prepare_llama_bins, ctx)
        r.task("clone_llama_src", kt.clone_llama_src, ctx)
        r.task("install_uv", kt.install_uv, ctx)
        r.task("venv_convert", kt.venv_convert, ctx)
        r.task("copy_bf16_local", kt.copy_bf16_local, ctx)
        r.task("convert_bf16", convert, ctx, "bf16", BF16_GGUF)
        r.task("quantize_q4km", quantize_q4km, ctx)
        r.task("convert_f16", convert, ctx, "f16", F16_GGUF)
        r.task("gguf_info", gguf_info, ctx)
        r.task("checksums", checksums, ctx)
        r.task("wikitext_txt", kt.write_wikitext_txt, ctx)
        r.task("venv_eval", kt.make_venv, ctx, "eval")
        r.task("smoke_q4km", smoke, ctx, "q4km", q4_path(ctx), "0", False, True)
        r.task("smoke_f16", smoke, ctx, "f16", F16_GGUF, "0,1", True, False)
        r.task("kld_check", kld_check, ctx)
    finally:
        kt.finish(ctx, r, T_START)
    r.finish()
    log.info("%s done in %.0fs: %s", STEP, time.time() - T_START, r.status.get("overall"))
