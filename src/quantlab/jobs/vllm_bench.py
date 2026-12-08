"""One benchmark of a Hugging Face model (BF16 as FP16, or the AWQ W4A16) in vLLM (eval venv), Step 6.

The same lm-eval call as the vLLM probe of the pilot (`quantlab.probes.vllm_probe`) and the same
benchmark definitions as the Q4_K_M (`quantlab.bench`); writes into --out:
  <name>_<bench>_results.json, <name>_<bench>_samples.json.gz   (quantlab.bench)
  <name>_<bench>_summary.json   scores, time, VRAM; GSM8K: per-item generated tokens, finish_reason,
                                truncated (= hit max_gen_toks), truncation rate
  <name>_<bench>_vram.csv       nvidia-smi every 30 s
Progress lines `QL_STAGE ...` are echoed to the Kaggle console by the orchestrator.

GSM8K truncation: lm-eval keeps only the generated text, so `MetaVLLM._model_generate` records, for
every generation request, the prompt length, the number of generated tokens and vLLM's
finish_reason ("length" = cut by the 500-token cap, "stop" = EOS or a stop sequence).

Usage: python -m quantlab.jobs.vllm_bench --model DIR --out DIR --name awq|bf16
       --bench mmlu_5shot|hellaswag_0shot|gsm8k_cot_chat [--tp 1] [--max-model-len 4096] [--limit N]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
import traceback
from pathlib import Path

from quantlab import bench

MAX_GEN_TOKS = 500


def ids_key(ids) -> str:
    return hashlib.sha1(",".join(map(str, ids)).encode()).hexdigest()


def meta_class(base):
    """`base` (lm-eval's VLLM) with a `_model_generate` that records generation metadata."""
    class MetaVLLM(base):
        def _model_generate(self, requests, generate=False, sampling_params=None):
            outs = super()._model_generate(requests, generate=generate, sampling_params=sampling_params)
            if generate:
                meta = self.__dict__.setdefault("gen_meta", {})
                for req, o in zip(requests, outs):
                    c = o.outputs[0]
                    meta[ids_key(req)] = {"prompt_tokens": len(req), "completion_tokens": len(c.token_ids),
                                          "finish_reason": c.finish_reason}
            return outs
    return MetaVLLM


def make_lm(model: str, tp: int, max_model_len: int):
    from lm_eval.models.vllm_causallms import VLLM  # noqa: PLC0415

    lm = meta_class(VLLM)(pretrained=model, enable_thinking=False, batch_size="auto", dtype="half",
                          tensor_parallel_size=tp, gpu_memory_utilization=0.90, max_model_len=max_model_len,
                          seed=1234, enable_prefix_caching=False, max_gen_toks=MAX_GEN_TOKS)
    lm.gen_meta = {}
    return lm


def generation_meta(lm, samples: dict) -> list[dict]:
    """Per GSM8K item: prompt / generated tokens and finish_reason (matched by the prompt's token ids,
    encoded exactly as lm-eval's generate_until does)."""
    rows = {}                                  # samples are logged once per filter: one row per item
    for task, items in samples.items():
        for s in items:
            args = s.get("arguments") or {}
            prompt = args.get("gen_args_0", {}).get("arg_0") if isinstance(args, dict) else None
            if prompt is None and isinstance(args, (list, tuple)) and args:
                prompt = args[0][0] if isinstance(args[0], (list, tuple)) else args[0]
            m = lm.gen_meta.get(ids_key(lm.tok_encode(prompt)), {}) if prompt is not None else {}
            rows[(task, s["doc_id"])] = {"task": task, "doc_id": s["doc_id"], "prompt_tokens": m.get("prompt_tokens"),
                                         "completion_tokens": m.get("completion_tokens"),
                                         "finish_reason": m.get("finish_reason"),
                                         "truncated": m.get("finish_reason") == "length" if m else None}
    return list(rows.values())


def generation_summary(lm, rows: list[dict]) -> dict:
    toks = [x["completion_tokens"] for x in rows if x["completion_tokens"] is not None]
    all_meta = list(lm.gen_meta.values())
    return {"items": rows, "n_with_meta": len(toks),
            "truncation_rate": (sum(bool(x["truncated"]) for x in rows) / len(rows)) if rows else None,
            # independent of the prompt matching: every generation request vLLM answered
            "requests": len(all_meta),
            "requests_cut_by_length": sum(m["finish_reason"] == "length" for m in all_meta),
            "max_prompt_tokens": max((m["prompt_tokens"] for m in all_meta), default=None),
            "mean_tokens": statistics.mean(toks) if toks else None,
            "median_tokens": statistics.median(toks) if toks else None, "max_tokens": max(toks) if toks else None}


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--bench", required=True, choices=bench.NAMES)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--limit", type=int)
    return ap


def main() -> None:
    a = parser().parse_args()
    from quantlab.jobs.gguf_bench import VramSampler  # noqa: PLC0415
    from quantlab.jobs.gguf_smoke import gpu_mem  # noqa: PLC0415

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{a.name}_{a.bench}"
    res: dict = {"model": a.model, "bench": a.bench, "tp": a.tp, "max_model_len": a.max_model_len, "limit": a.limit}
    vram = VramSampler(out / f"{stem}_vram.csv")
    vram.start()
    try:
        import vllm  # noqa: PLC0415

        res["versions"] = {"vllm": vllm.__version__}
        t = time.time()
        lm = make_lm(a.model, a.tp, a.max_model_len)
        res["load_s"] = round(time.time() - t, 1)
        print("QL_STAGE loaded", res["load_s"], flush=True)
        res["gpu_mem_after_load"] = gpu_mem()
        res["quantization"] = str(getattr(lm.model.llm_engine.model_config, "quantization", None))
        print(f"QL_STAGE {a.bench} started (quantization {res['quantization']}, tp {a.tp})", flush=True)
        r = bench.run_benchmark(lm, a.bench, out, a.name, limit=a.limit)
        res.update(seconds=r["seconds"], n=r["n"], results=r["results"])
        if a.bench.startswith("gsm8k"):
            res["generation"] = generation_summary(lm, generation_meta(lm, r["samples"]))
        print(f"QL_STAGE {a.bench} done in {r['seconds']} s: {json.dumps(r['results'])[:400]}", flush=True)
        res["gpu_mem_end"] = gpu_mem()
    except BaseException:
        res["error"] = traceback.format_exc()
        print("QL_FATAL vllm bench failed\n" + res["error"][-3000:], flush=True)
        raise
    finally:
        vram.stop.set()
        res["vram_peak_mib"] = vram.peak
        with open(out / f"{stem}_summary.json", "w") as f:
            json.dump(res, f, indent=2, ensure_ascii=False, default=str)


if __name__ == "__main__":
    main()
