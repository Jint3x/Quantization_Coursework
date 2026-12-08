"""One benchmark of a GGUF model in llama.cpp's CUDA llama-server (eval venv), Step 6.

Starts llama-server (all layers on the GPU(s), `--parallel N`, 4096 tokens per slot like vLLM's
max_model_len), runs one benchmark of `quantlab.bench` with `GGUFChatLM(group_slots=True)` (D28)
and writes into --out:
  <name>_<bench>_results.json, <name>_<bench>_samples.json.gz   (quantlab.bench)
  <name>_<bench>_summary.json   scores, time, VRAM, server props; GSM8K: per-item generated tokens,
                                finish_reason, truncated (= hit max_gen_toks), truncation rate
  <name>_<bench>_vram.csv       nvidia-smi every 30 s
  <name>_<bench>_llama_server.log
Progress lines `QL_STAGE ...` are echoed to the Kaggle console by the orchestrator.

Usage: python -m quantlab.jobs.gguf_bench --server BIN --model FILE.gguf --tokenizer HF_DIR --out DIR
       --name q4km --bench mmlu_5shot|hellaswag_0shot|gsm8k_cot_chat [--gpus 0] [--parallel 8]
       [--limit N]   (first N items per task, local tests only)
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import threading
import time
import traceback
from pathlib import Path

import requests

from quantlab import bench
from quantlab.jobs.gguf_smoke import BASE, gpu_mem, start_server, stop_server


class VramSampler(threading.Thread):
    def __init__(self, path: Path, every: float = 30.0):
        super().__init__(daemon=True)
        self.path, self.every, self.stop = path, every, threading.Event()
        self.peak: dict[str, int] = {}

    def run(self) -> None:
        t0 = time.time()
        with open(self.path, "w") as f:
            f.write("t_s,gpu,used_mib,util_pct\n")
            while not self.stop.is_set():
                q = subprocess.run("nvidia-smi --query-gpu=index,memory.used,utilization.gpu "
                                   "--format=csv,noheader,nounits", shell=True, capture_output=True, text=True)
                for line in q.stdout.strip().splitlines():
                    parts = [x.strip() for x in line.split(",")]
                    if len(parts) == 3:
                        f.write(f"{time.time() - t0:.0f},{','.join(parts)}\n")
                        try:
                            self.peak[parts[0]] = max(self.peak.get(parts[0], 0), int(parts[1]))
                        except ValueError:
                            pass
                f.flush()
                self.stop.wait(self.every)


def generation_meta(lm, samples: dict) -> list[dict]:
    """Per GSM8K item: generated tokens and whether the 500-token cap cut it off."""
    from quantlab.gguf_lm import prompt_key  # noqa: PLC0415

    rows = {}
    for task, items in samples.items():
        for s in items:
            args = s.get("arguments") or {}
            prompt = args.get("gen_args_0", {}).get("arg_0") if isinstance(args, dict) else None
            if prompt is None and isinstance(args, (list, tuple)) and args:
                prompt = args[0][0] if isinstance(args[0], (list, tuple)) else args[0]
            m = lm.gen_meta.get(prompt_key(prompt), {}) if prompt is not None else {}
            rows[(task, s["doc_id"])] = {"task": task, "doc_id": s["doc_id"],
                                         "completion_tokens": m.get("completion_tokens"),
                                         "prompt_tokens": m.get("prompt_tokens"),
                                         "finish_reason": m.get("finish_reason"),
                                         "truncated": m.get("finish_reason") == "length" if m else None}
    return list(rows.values())


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--bench", required=True, choices=bench.NAMES)
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--limit", type=int)
    return ap


def main() -> None:
    a = parser().parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{a.name}_{a.bench}"
    res: dict = {"model": a.model, "bench": a.bench, "gpus": a.gpus, "parallel": a.parallel, "limit": a.limit}
    srv = None
    vram = VramSampler(out / f"{stem}_vram.csv")
    vram.start()
    try:
        srv, res["server_start_s"] = start_server(a.server, a.model, a.gpus, False, out / f"{stem}_llama_server.log",
                                                  parallel=a.parallel)
        print("QL_STAGE loaded", res["server_start_s"], flush=True)
        res["gpu_mem_after_load"] = gpu_mem()
        res["props"] = {k: v for k, v in requests.get(BASE + "/props", timeout=10).json().items()
                        if k in ("total_slots", "build_info", "model_path", "n_ctx")}
        from quantlab.gguf_lm import GGUFChatLM  # noqa: PLC0415

        lm = GGUFChatLM(base_url=BASE, tokenizer=a.tokenizer, max_gen_toks=500, group_slots=True)
        print(f"QL_STAGE {a.bench} started (slots {a.parallel})", flush=True)
        r = bench.run_benchmark(lm, a.bench, out, a.name, limit=a.limit)
        res.update(seconds=r["seconds"], n=r["n"], results=r["results"], score_fallbacks=lm.score_fallbacks)
        if a.bench.startswith("gsm8k"):
            rows = generation_meta(lm, r["samples"])
            toks = [x["completion_tokens"] for x in rows if x["completion_tokens"] is not None]
            res["generation"] = {
                "items": rows, "n_with_meta": len(toks),
                "truncation_rate": (sum(bool(x["truncated"]) for x in rows) / len(rows)) if rows else None,
                "mean_tokens": statistics.mean(toks) if toks else None,
                "median_tokens": statistics.median(toks) if toks else None, "max_tokens": max(toks) if toks else None}
        print(f"QL_STAGE {a.bench} done in {r['seconds']} s: {json.dumps(r['results'])[:400]}", flush=True)
        res["gpu_mem_end"] = gpu_mem()
    except BaseException:
        res["error"] = traceback.format_exc()
        print("QL_FATAL gguf bench failed\n" + res["error"][-3000:], flush=True)
        raise
    finally:
        vram.stop.set()
        res["vram_peak_mib"] = vram.peak
        if srv is not None:
            stop_server(srv)
        with open(out / f"{stem}_summary.json", "w") as f:
            json.dump(res, f, indent=2, ensure_ascii=False, default=str)


if __name__ == "__main__":
    main()
