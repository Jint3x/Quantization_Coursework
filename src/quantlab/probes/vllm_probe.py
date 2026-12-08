"""vLLM probe (runs in the eval venv): load once, chat check, speed cases, lm-eval smoke.

Usage: python -m quantlab.probes.vllm_probe --model PATH --out DIR [--tokenizer PATH]
       [--hf-config PATH] [--tp 2] [--lm-eval] [--name bf16]
Writes DIR/<name>_vllm_probe.json and DIR/<name>_gpu.csv (+ lm-eval sample logs).
"""
from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from pathlib import Path

import numpy as np

from quantlab.gpumon import GpuMonitor

REPO = Path(__file__).resolve().parents[3]
CHAT_PROMPTS = [
    "What is the capital of Bulgaria? Answer in one sentence.",
    "A shop sells pens at 3 for $2. How much do 12 pens cost? Show the steps briefly.",
    "Write one sentence explaining what quantization of a neural network is.",
]


def speed_case(llm, pool: np.ndarray, offset: int, batch: int, prompt_len: int, gen: int, mon) -> dict:
    from vllm import SamplingParams  # noqa: PLC0415
    from vllm.inputs import TokensPrompt  # noqa: PLC0415

    def prompts(off):
        return [TokensPrompt(prompt_token_ids=pool[off + i * prompt_len: off + (i + 1) * prompt_len].tolist())
                for i in range(batch)]

    sp1 = SamplingParams(temperature=0, max_tokens=1, ignore_eos=True)
    spg = SamplingParams(temperature=0, max_tokens=gen, ignore_eos=True)
    llm.generate(prompts(offset), sp1, use_tqdm=False)  # warm-up (different tokens than the timed runs)
    off = offset + batch * prompt_len
    t0 = time.time()
    llm.generate(prompts(off), sp1, use_tqdm=False)
    t_prefill = time.time() - t0
    off2 = off + batch * prompt_len
    tag = f"b{batch}_p{prompt_len}_g{gen}"
    mon.mark(tag + "_start")
    t1 = time.time()
    outs = llm.generate(prompts(off2), spg, use_tqdm=False)
    t_full = time.time() - t1
    mon.mark(tag + "_end")
    n_gen = sum(len(o.outputs[0].token_ids) for o in outs)
    decode_t = max(t_full - t_prefill, 1e-6)
    res = {
        "batch": batch, "prompt_tokens": prompt_len, "gen_tokens": gen, "generated_total": n_gen,
        "prefill_s": round(t_prefill, 4), "prefill_tok_per_s": round(batch * prompt_len / t_prefill, 1),
        "ttft_s_approx": round(t_prefill, 4), "full_s": round(t_full, 4),
        "decode_tok_per_s_aggregate": round((n_gen - batch) / decode_t, 1),
        "decode_tok_per_s_per_seq": round((n_gen - batch) / decode_t / batch, 2),
        "tpot_ms_approx": round(1000 * decode_t / max(gen - 1, 1), 2),
        "power": mon.summary(t1, t1 + t_full),
    }
    res["joules_per_generated_token"] = round(res["power"]["energy_j_total"] / max(n_gen, 1), 3)
    return res


def stop_if_errors(res: dict, out: Path, name: str) -> None:
    """Fail fast: write what we have and exit non-zero at the first error."""
    if res["errors"]:
        with open(out / f"{name}_vllm_probe.json", "w") as f:
            json.dump(res, f, indent=2, ensure_ascii=False, default=str)
        print("QL_FATAL probe error in", list(res["errors"]), flush=True)
        print(next(iter(res["errors"].values()))[-3000:], flush=True)
        os._exit(2)   # skip vLLM's slow teardown; the orchestrator cleans up the GPUs


def gpu_mem() -> dict:
    import subprocess  # noqa: PLC0415

    q = subprocess.run("nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits",
                       shell=True, capture_output=True, text=True).stdout.strip().splitlines()
    return {f"gpu{l.split(',')[0].strip()}": {"used_mib": int(l.split(',')[1]), "total_mib": int(l.split(',')[2])}
            for l in q if l.strip()}


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="model")
    ap.add_argument("--tokenizer")
    ap.add_argument("--hf-config")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--lm-eval", action="store_true")
    ap.add_argument("--batches", default="1,8")
    ap.add_argument("--mmlu-subjects", type=int, default=0, help="lm-eval smoke: first N MMLU subjects (0 = all 57)")
    ap.add_argument("--hellaswag-n", type=int, default=50)
    ap.add_argument("--gsm8k-n", type=int, default=10)
    ap.add_argument("--load-strategy", help="vLLM safetensors_load_strategy (e.g. eager for FUSE mounts)")
    return ap


def main() -> None:
    a = parser().parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res: dict = {"model": a.model, "name": a.name, "tp": a.tp, "errors": {}}
    pool = np.load(REPO / "data" / "wikitext" / "wikitext2_test_tokens.npy").astype(np.int64)

    import torch  # noqa: PLC0415
    import vllm  # noqa: PLC0415

    res["versions"] = {"vllm": vllm.__version__, "torch": torch.__version__, "cuda": torch.version.cuda}
    with GpuMonitor(out / f"{a.name}_gpu.csv") as mon:
        mon.mark("load_start")
        t0 = time.time()
        kwargs = dict(dtype="half", tensor_parallel_size=a.tp, gpu_memory_utilization=0.90,
                      max_model_len=a.max_model_len, seed=1234, enable_prefix_caching=False)
        if a.tokenizer:
            kwargs["tokenizer"] = a.tokenizer
        if a.hf_config:
            kwargs["hf_config_path"] = a.hf_config
        if a.load_strategy:
            kwargs["safetensors_load_strategy"] = a.load_strategy
        if a.lm_eval:
            from lm_eval.models.vllm_causallms import VLLM  # noqa: PLC0415

            lm = VLLM(pretrained=a.model, enable_thinking=False, batch_size="auto", **kwargs)
            llm = lm.model
        else:
            from vllm import LLM  # noqa: PLC0415

            llm = LLM(model=a.model, **kwargs)
        res["load_s"] = round(time.time() - t0, 1)
        mon.mark("load_end")
        print("QL_STAGE loaded", res["load_s"], flush=True)
        res["gpu_mem_after_load"] = gpu_mem()

        # chat check: thinking disabled, greedy
        try:
            from vllm import SamplingParams  # noqa: PLC0415

            msgs = [[{"role": "user", "content": p}] for p in CHAT_PROMPTS]
            outs = llm.chat(msgs, SamplingParams(temperature=0, max_tokens=200), use_tqdm=False,
                            chat_template_kwargs={"enable_thinking": False})
            res["chat"] = [{"prompt": p, "output": o.outputs[0].text, "tokens": len(o.outputs[0].token_ids),
                            "prompt_tokens": len(o.prompt_token_ids)} for p, o in zip(CHAT_PROMPTS, outs)]
        except Exception:  # noqa: BLE001
            res["errors"]["chat"] = traceback.format_exc()
        if not res["errors"] and not all(c["output"].strip() for c in res["chat"]):
            res["errors"]["chat"] = "empty chat output"
        stop_if_errors(res, out, a.name)

        # speed cases
        res["speed"] = []
        offset = 0
        for b in [int(x) for x in a.batches.split(",")]:
            try:
                res["speed"].append(speed_case(llm, pool, offset, b, 512, 128, mon))
            except Exception:  # noqa: BLE001
                res["errors"][f"speed_b{b}"] = traceback.format_exc()
            offset += 3 * b * 512
        res["gpu_mem_after_speed"] = gpu_mem()
        stop_if_errors(res, out, a.name)
        print("QL_STAGE speed_done", flush=True)

        # lm-eval smoke test on a small part of the frozen subsets
        if a.lm_eval:
            import lm_eval  # noqa: PLC0415

            res["versions"]["lm_eval"] = lm_eval.__version__ if hasattr(lm_eval, "__version__") else "?"
            samples = json.loads((REPO / "data" / "manifests" / "lm_eval_samples.json").read_text())
            mmlu = {k: v[:1] for k, v in samples.items() if k.startswith("mmlu_")}
            if a.mmlu_subjects:
                mmlu = dict(list(mmlu.items())[:a.mmlu_subjects])
            runs = [
                ("mmlu_5shot", list(mmlu), mmlu, dict(num_fewshot=5)),
                ("hellaswag_0shot", ["hellaswag"], {"hellaswag": samples["hellaswag"][:a.hellaswag_n]}, dict(num_fewshot=0)),
                ("gsm8k_cot_chat", ["gsm8k_cot"], {"gsm8k_cot": samples["gsm8k"][:a.gsm8k_n]},
                 dict(apply_chat_template=True, fewshot_as_multiturn=True, gen_kwargs="max_gen_toks=500")),
            ]
            res["lm_eval"] = {}
            for name, tasks, smp, extra in runs:
                try:
                    t = time.time()
                    mon.mark(name + "_start")
                    r = lm_eval.simple_evaluate(model=lm, tasks=tasks, samples=smp, log_samples=True,
                                               random_seed=1234, numpy_random_seed=1234, torch_random_seed=1234,
                                               fewshot_random_seed=1234, **extra)
                    mon.mark(name + "_end")
                    n = sum(len(v) for v in smp.values())
                    res["lm_eval"][name] = {"seconds": round(time.time() - t, 1), "n": n,
                                            "s_per_item": round((time.time() - t) / n, 3),
                                            "results": r.get("results"), "config_gen_kwargs": extra.get("gen_kwargs")}
                    with open(out / f"{a.name}_lmeval_{name}.json", "w") as f:
                        json.dump(r, f, default=str, ensure_ascii=False)
                except Exception:  # noqa: BLE001
                    res["errors"][f"lm_eval_{name}"] = traceback.format_exc()
                stop_if_errors(res, out, a.name)

    with open(out / f"{a.name}_vllm_probe.json", "w") as f:
        json.dump(res, f, indent=2, ensure_ascii=False, default=str)
    print(json.dumps({k: res.get(k) for k in ("load_s", "gpu_mem_after_load")}, default=str))
    print("errors:", list(res["errors"]))


if __name__ == "__main__":
    main()
