"""Step 6, Q4_K_M (Kaggle T4x2): benchmarks and perplexity / KL divergence in llama.cpp (part A).

Approved by the owner on 2026-12-08 ("Go only with A"): no evaluation of the GGUF in HF transformers
(transformers 5.22 cannot load a Granite GGUF; the one-engine part of D22 is dropped), no speed or
power measurements (D27).

Tasks (fail_fast=False: setup tasks are required; the benchmarks and the perplexity part are
independent, so a failure of one still leaves the others' results):
  setup        environment, cache (BF16 weights, llama.cpp tools), the Q4_K_M from Step 5b (SHA-256
               checked against config/versions.yaml), uv, eval venv, WikiText-2 test as text
  bench_*      MMLU 1140 (5-shot), HellaSwag 1000 (0-shot), GSM8K 250 (8-shot CoT, chat template,
               thinking off, greedy, <= 500 tokens): one llama-server per benchmark on GPU 0,
               8 slots x 4096 tokens, GGUFChatLM(group_slots=True) (D25, D28)
  f16 GGUF     llama.cpp source, convert venv, local BF16 copy, HF -> F16 GGUF (/tmp)
  ppl_f16_base llama-perplexity, F16 on both GPUs, all 141 windows of 2048 tokens; writes the full
               log-probabilities of every scored token (~29 GB, /tmp) as the KL reference
  ppl_q4km_kld llama-perplexity, Q4_K_M on GPU 0, same windows: PPL(Q), PPL(base), KLD and
               token-probability statistics
Note: llama-perplexity scores the second half of every window (tokens 1024-2047), so these numbers
compare Q4_K_M with F16 inside llama.cpp; they are not on the same footing as the HF numbers of
BF16 / AWQ (all tokens after the first).

Outputs: /kaggle/working/small/q4km/ (results, logged samples, summaries, server logs, parsed
llama-perplexity statistics); nothing big is kept.
"""
from __future__ import annotations

import glob
import json
import logging
import re
import shutil
import time
from pathlib import Path

from .. import env
from .. import kaggle_tasks as kt
from ..runlog import Runner, setup_logging

log = logging.getLogger("quantlab")
STEP = "06_eval_q4km"
T_START = time.time()
Q4_LOCAL = Path("/tmp/q4km/granite-4.2-8b-Q4_K_M.gguf")
F16_GGUF = Path("/tmp/granite-4.2-8b-F16.gguf")
KLD_BASE = Path("/tmp/granite-4.2-8b-F16.kld-base.bin")
BENCHES = ("mmlu_5shot", "hellaswag_0shot", "gsm8k_cot_chat")
BENCH_TIMEOUT = {"mmlu_5shot": 3600, "hellaswag_0shot": 7200, "gsm8k_cot_chat": 3600}
SLOTS = 8
VENV_OF_TASK = {**{f"bench_{b}": kt.VENV_PY["eval"] for b in BENCHES}, "convert_f16": kt.VENV_PY["convert"]}


def out_dir(ctx: kt.Ctx) -> Path:
    return ctx.small / "q4km"


def pinned_q4km(repo: Path) -> dict:
    import yaml  # noqa: PLC0415

    return yaml.safe_load((repo / "config" / "versions.yaml").read_text())["artifacts"]["q4km"]


def locate_q4km(ctx: kt.Ctx) -> dict:
    """The Q4_K_M of Step 5b (kernel output, mounted read-only): copied to local disk, then checked."""
    pin = pinned_q4km(ctx.repo)
    hits = glob.glob(f"/kaggle/input/**/{pin['file']}", recursive=True)
    if not hits:
        raise RuntimeError(f"{pin['file']} not mounted (kernel_sources must include {pin['kaggle_kernel']})")
    Q4_LOCAL.parent.mkdir(parents=True, exist_ok=True)
    t = time.time()
    shutil.copyfile(hits[0], Q4_LOCAL)
    copy_s = round(time.time() - t, 1)
    sha = kt.sha256_file(Q4_LOCAL)
    size = Q4_LOCAL.stat().st_size
    if sha != pin["sha256"] or size != pin["bytes"]:
        raise RuntimeError(f"Q4_K_M differs from the pinned file: {size} B, sha256 {sha}")
    return {"mounted": hits[0], "local": str(Q4_LOCAL), "bytes": size, "sha256": sha, "copy_s": copy_s}


def bench_cmd(ctx: kt.Ctx, bench: str) -> str:
    return (f"{kt.VENV_PY['eval']} -m quantlab.jobs.gguf_bench --server {ctx.llama_cuda_bin / 'llama-server'} "
            f"--model {Q4_LOCAL} --tokenizer {ctx.bf16} --out {out_dir(ctx)} --name q4km --bench {bench} "
            f"--gpus 0 --parallel {SLOTS}")


def run_bench(ctx: kt.Ctx, bench: str) -> dict:
    r = kt.run_logged(ctx, f"bench_{bench}", bench_cmd(ctx, bench), timeout=BENCH_TIMEOUT[bench],
                      milestones=[("QL_STAGE loaded", 900)])
    rec = _read_json(out_dir(ctx) / f"q4km_{bench}_summary.json")
    res = {"seconds": r["seconds"], "lm_eval_s": rec.get("seconds"), "n": rec.get("n"),
           "results": rec.get("results"), "gpu_mem_after_load": rec.get("gpu_mem_after_load"),
           "vram_peak_mib": rec.get("vram_peak_mib")}
    if rec.get("generation"):
        res["generation"] = {k: v for k, v in rec["generation"].items() if k != "items"}
    return res


def convert_f16_cmd(ctx: kt.Ctx) -> str:
    return (f"PYTHONPATH={ctx.llama_src / 'gguf-py'} {kt.VENV_PY['convert']} "
            f"{ctx.llama_src / 'convert_hf_to_gguf.py'} {ctx.bf16} --outtype f16 --outfile {F16_GGUF} "
            f"--model-name granite-4.2-8b")


def convert_f16(ctx: kt.Ctx) -> dict:
    r = kt.run_logged(ctx, "convert_f16", convert_f16_cmd(ctx), timeout=2400)
    res = {"seconds": r["seconds"], "bytes": F16_GGUF.stat().st_size if F16_GGUF.exists() else None}
    if ctx.bf16 == kt.LOCAL_BF16:                    # local copy no longer needed: free 17.6 GB
        shutil.rmtree(kt.LOCAL_BF16, ignore_errors=True)
        res["local_bf16_removed"] = True
    return res


def ppl_cmds(ctx: kt.Ctx) -> dict[str, str]:
    b = ctx.llama_cuda_bin / "llama-perplexity"
    common = "-f /tmp/wiki.test.raw -c 2048 -ngl 99 --seed 1234"
    return {"ppl_f16_base": f"CUDA_VISIBLE_DEVICES=0,1 {b} -m {F16_GGUF} {common} -sm layer "
                            f"--kl-divergence-base {KLD_BASE}",
            "ppl_q4km_kld": f"CUDA_VISIBLE_DEVICES=0 {b} -m {Q4_LOCAL} {common} "
                            f"--kl-divergence-base {KLD_BASE} --kl-divergence"}


def ppl_f16_base(ctx: kt.Ctx) -> dict:
    free = shutil.disk_usage("/tmp").free
    if free < 40e9:
        raise RuntimeError(f"only {free / 1e9:.0f} GB free on /tmp; the KL base needs ~29 GB")
    r = kt.run_logged(ctx, "ppl_f16_base", ppl_cmds(ctx)["ppl_f16_base"], timeout=3600)
    stats = parse_llama_ppl((ctx.logs / "ppl_f16_base.log").read_text())
    (out_dir(ctx) / "f16_llama_ppl.json").write_text(json.dumps(stats, indent=1))
    return {"seconds": r["seconds"], "kld_base_bytes": KLD_BASE.stat().st_size if KLD_BASE.exists() else None,
            "final": stats.get("final"), "n_chunks": len(stats.get("chunk_running_ppl", []))}


def ppl_q4km_kld(ctx: kt.Ctx) -> dict:
    try:
        r = kt.run_logged(ctx, "ppl_q4km_kld", ppl_cmds(ctx)["ppl_q4km_kld"], timeout=3600)
    finally:
        KLD_BASE.unlink(missing_ok=True)
    stats = parse_llama_ppl((ctx.logs / "ppl_q4km_kld.log").read_text())
    (out_dir(ctx) / "q4km_llama_ppl_kld.json").write_text(json.dumps(stats, indent=1))
    return {"seconds": r["seconds"], **{k: stats.get(k) for k in ("ppl", "kld", "token_probability")}}


_NUM = re.compile(r"(-?[\d.]+)\s*%?(?:\s*±\s*(-?[\d.]+))?")


def parse_llama_ppl(text: str) -> dict:
    """llama-perplexity output -> dict: running PPL per chunk ([i]value), final estimate, and the
    'Perplexity' / 'KL divergence' / 'Token probability' statistics blocks (value, ± error)."""
    res: dict = {"chunk_running_ppl": [float(v) for v in re.findall(r"\[\d+\](-?[\d.]+|nan|inf)", text)
                                       if v not in ("nan", "inf")]}
    m = re.search(r"Final estimate: PPL = ([\d.]+) \+/- ([\d.]+)", text)
    if m:
        res["final"] = {"ppl": float(m[1]), "err": float(m[2])}
    blocks = {"Perplexity statistics": "ppl", "KL divergence statistics": "kld",
              "Token probability statistics": "token_probability"}
    cur = None
    for line in text.splitlines():
        h = re.match(r"=+ (.+?) =+", line.strip())
        if h:
            cur = blocks.get(h[1])
            if cur:
                res[cur] = {}
            continue
        if cur and ":" in line:
            key, val = line.split(":", 1)
            v = _NUM.search(val)
            if v:
                res[cur][" ".join(key.split())] = {"value": float(v[1]), "err": float(v[2]) if v[2] else None,
                                                    "percent": "%" in val}
        elif cur and not line.strip():
            cur = None if res.get(cur) else cur
    return res


def _read_json(p: Path) -> dict:
    return json.loads(p.read_text()) if p.exists() else {}


def main(out_root: Path, repo_dir: Path) -> None:
    run(out_root, repo_dir, STEP, BENCHES, with_ppl=True)


def run(out_root: Path, repo_dir: Path, step: str, benches: tuple, with_ppl: bool) -> None:
    ctx = kt.Ctx(out_root, repo_dir)
    out_dir(ctx).mkdir(parents=True, exist_ok=True)
    setup_logging(ctx.small)
    kt.write_session_info(ctx, step, {"q4km": pinned_q4km(repo_dir), "slots": SLOTS, "benches": benches,
                                      "bench_timeout_s": BENCH_TIMEOUT, "with_ppl": with_ppl})
    r = Runner(ctx.small, step, fail_fast=False)
    try:
        r.task("environment", env.snapshot, ctx.small / "env", ctx.repo)
        r.task("locate_cache", kt.locate_cache, ctx, True, required=True)
        r.task("locate_q4km", locate_q4km, ctx, required=True)
        r.task("llama_bins", kt.prepare_llama_bins, ctx, required=True)
        r.task("install_uv", kt.install_uv, ctx, required=True)
        r.task("venv_eval", kt.make_venv, ctx, "eval", required=True)
        for b in benches:
            r.task(f"bench_{b}", run_bench, ctx, b)
        if with_ppl:
            r.task("wikitext_txt", kt.write_wikitext_txt, ctx, required=True)
            r.task("clone_llama_src", kt.clone_llama_src, ctx, required=True)
            r.task("venv_convert", kt.venv_convert, ctx, required=True)
            r.task("copy_bf16_local", kt.copy_bf16_local, ctx, required=True)
            r.task("convert_f16", convert_f16, ctx, required=True)
            r.task("ppl_f16_base", ppl_f16_base, ctx, required=True)
            r.task("ppl_q4km_kld", ppl_q4km_kld, ctx)
    finally:
        KLD_BASE.unlink(missing_ok=True)
        kt.finish(ctx, r, T_START)
    r.finish()
    log.info("%s done in %.0fs: %s", step, time.time() - T_START, r.status.get("overall"))
