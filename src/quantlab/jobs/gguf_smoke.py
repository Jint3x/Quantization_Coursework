"""Smoke checks of a GGUF in llama.cpp's CUDA llama-server (eval venv), Step 5b.

The 8B version of the CPU validation of 2026-12-08 (tests/test_gguf_lmeval_cpu.py), cut down
to what can fail on the GPU or only with the 8B file:
  1. the server starts with all layers on the GPU(s) and reports its slots;
  2. token ids: /tokenize == HF tokenizer of the original, no BOS (D16), for WikiText text and
     a rendered chat prompt (thinking off);
  3. chat: greedy answers to 3 prompts are non-empty (thinking off);
  4. (--lm-eval) lm-eval @ ad8737ae with `GGUFChatLM` on a few items of MMLU (5-shot),
     HellaSwag (0-shot) and GSM8K (8-shot CoT, chat template): every log-likelihood finite.
Exit code != 0 at the first failed check (fail fast); results in <out>/<name>_gguf_smoke.json.

Usage: python -m quantlab.jobs.gguf_smoke --server BIN --model FILE.gguf --tokenizer HF_DIR --out DIR
       --name q4km [--gpus 0] [--split-layer] [--lm-eval]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time
import traceback
from pathlib import Path

import requests

REPO = Path(__file__).resolve().parents[3]
PORT = 8091
BASE = f"http://127.0.0.1:{PORT}"
CHAT_PROMPTS = [
    "What is the capital of Bulgaria? Answer in one sentence.",
    "A shop sells pens at 3 for $2. How much do 12 pens cost? Show the steps briefly.",
    "Write one sentence explaining what quantization of a neural network is.",
]


def gpu_mem() -> dict:
    q = subprocess.run("nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits",
                       shell=True, capture_output=True, text=True).stdout.strip().splitlines()
    return {f"gpu{l.split(',')[0].strip()}": {"used_mib": int(l.split(',')[1]), "total_mib": int(l.split(',')[2])}
            for l in q if l.strip()}


def start_server(binary: str, model: str, gpus: str, split_layer: bool, log: Path, parallel: int = 2,
                 ctx_per_slot: int = 4096) -> tuple[subprocess.Popen, float]:
    # -c is the total context of all slots: ctx_per_slot tokens each (4096 = vLLM max_model_len)
    cmd = [binary, "-m", model, "--host", "127.0.0.1", "--port", str(PORT), "-c", str(ctx_per_slot * parallel),
           "--parallel", str(parallel), "-ngl", "99", "--seed", "1234"]
    if split_layer:
        cmd += ["-sm", "layer"]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus)
    t = time.time()
    p = subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT, env=env, start_new_session=True)
    for _ in range(900):
        try:
            if requests.get(BASE + "/health", timeout=2).status_code == 200:
                return p, round(time.time() - t, 1)
        except requests.RequestException:
            pass
        if p.poll() is not None:
            raise RuntimeError(f"llama-server exited: {log.read_text()[-3000:]}")
        time.sleep(1)
    raise RuntimeError("llama-server did not become healthy in 900 s")


def stop_server(p: subprocess.Popen) -> None:
    p.terminate()
    try:
        p.wait(30)
    except subprocess.TimeoutExpired:
        p.kill()


def server_tokenize(text: str) -> list[int]:
    r = requests.post(BASE + "/tokenize", json={"content": text, "add_special": True, "parse_special": True},
                      timeout=60)
    r.raise_for_status()
    return r.json()["tokens"]


def check_tokens(tok) -> dict:
    wiki = Path("/tmp/wiki.test.raw").read_text()[:6000] if Path("/tmp/wiki.test.raw").exists() else \
        "The quick brown fox.\n\n = Valkyria Chronicles III = \n"
    chat = tok.apply_chat_template([{"role": "user", "content": CHAT_PROMPTS[1]}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    res = {}
    for name, text in (("wikitext", wiki), ("chat_prompt", chat)):
        s, h = server_tokenize(text), tok(text, add_special_tokens=True)["input_ids"]
        res[name] = {"n_server": len(s), "n_hf": len(h), "identical": s == h,
                     "first_server": s[:3], "bos_added": bool(s) and s[0] == tok.bos_token_id}
        if s != h or res[name]["bos_added"]:
            first = next((i for i, (a, b) in enumerate(zip(s, h)) if a != b), min(len(s), len(h)))
            res[name]["first_difference"] = first
            raise AssertionError(f"tokenization differs for {name}: {res[name]}")
    return res


def check_chat(tok) -> list[dict]:
    outs = []
    for p in CHAT_PROMPTS:
        prompt = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
        t = time.time()
        r = requests.post(BASE + "/completion", json={"prompt": prompt, "n_predict": 200, "temperature": 0,
                                                      "seed": 1234}, timeout=300)
        r.raise_for_status()
        j = r.json()
        outs.append({"prompt": p, "output": j["content"], "seconds": round(time.time() - t, 2),
                     "tokens_predicted": j.get("tokens_predicted"), "timings": j.get("timings")})
        if not j["content"].strip():
            raise AssertionError(f"empty answer to {p!r}")
    return outs


def check_lm_eval(tokenizer: str, out: Path, name: str) -> dict:
    import lm_eval  # noqa: PLC0415

    from quantlab.gguf_lm import GGUFChatLM  # noqa: PLC0415

    lm = GGUFChatLM(base_url=BASE, tokenizer=tokenizer, max_gen_toks=500)
    samples = json.loads((REPO / "data" / "manifests" / "lm_eval_samples.json").read_text())
    mmlu = dict(list({k: v[:1] for k, v in samples.items() if k.startswith("mmlu_")}.items())[:3])
    runs = [("mmlu_5shot", list(mmlu), mmlu, dict(num_fewshot=5)),
            ("hellaswag_0shot", ["hellaswag"], {"hellaswag": samples["hellaswag"][:10]}, dict(num_fewshot=0)),
            ("gsm8k_cot_chat", ["gsm8k_cot"], {"gsm8k_cot": samples["gsm8k"][:3]},
             dict(apply_chat_template=True, fewshot_as_multiturn=True, gen_kwargs="max_gen_toks=500"))]
    res = {}
    for rname, tasks, smp, extra in runs:
        t = time.time()
        r = lm_eval.simple_evaluate(model=lm, tasks=tasks, samples=smp, log_samples=True, random_seed=1234,
                                    numpy_random_seed=1234, torch_random_seed=1234, fewshot_random_seed=1234,
                                    **extra)
        n = sum(len(v) for v in smp.values())
        # log-likelihood requests: resps = [[(ll, is_greedy)], ...] per choice; GSM8K generates text
        lls = [] if rname.startswith("gsm8k") else \
            [float(rr[0][0]) for task in tasks for smp_ in r["samples"][task] for rr in smp_["resps"]]
        res[rname] = {"seconds": round(time.time() - t, 1), "n": n, "results": r.get("results"),
                      "loglikelihoods": len(lls), "all_finite": all(math.isfinite(v) for v in lls)}
        if rname.startswith("gsm8k"):
            # one logged sample per filter (strict / flexible): keep one per document
            by_doc = {s_["doc_id"]: s_["resps"][0][0][:300] for s_ in r["samples"]["gsm8k_cot"]}
            res[rname]["responses"] = list(by_doc.values())
        with open(out / f"{name}_lmeval_{rname}.json", "w") as f:
            json.dump(r, f, default=str, ensure_ascii=False)
        if not res[rname]["all_finite"]:
            raise AssertionError(f"non-finite log-likelihood in {rname}")
    return res


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--split-layer", action="store_true")
    ap.add_argument("--lm-eval", action="store_true")
    return ap


def main() -> None:
    a = parser().parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    from transformers import AutoTokenizer  # noqa: PLC0415

    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    res: dict = {"model": a.model, "gpus": a.gpus, "split_layer": a.split_layer}
    srv = None
    try:
        srv, res["server_start_s"] = start_server(a.server, a.model, a.gpus, a.split_layer,
                                                  out / f"{a.name}_llama_server.log")
        print("QL_STAGE loaded", res["server_start_s"], flush=True)
        res["gpu_mem_after_load"] = gpu_mem()
        res["props"] = {k: v for k, v in requests.get(BASE + "/props", timeout=10).json().items()
                        if k in ("total_slots", "build_info", "model_path", "n_ctx")}
        res["tokens"] = check_tokens(tok)
        res["chat"] = check_chat(tok)
        print("QL_STAGE chat_done", flush=True)
        if a.lm_eval:
            res["lm_eval"] = check_lm_eval(a.tokenizer, out, a.name)
            print("QL_STAGE lm_eval_done", flush=True)
        res["gpu_mem_end"] = gpu_mem()
    except BaseException:
        res["error"] = traceback.format_exc()
        print("QL_FATAL gguf smoke failed\n" + res["error"][-3000:], flush=True)
        raise
    finally:
        if srv is not None:
            stop_server(srv)
        with open(out / f"{a.name}_gguf_smoke.json", "w") as f:
            json.dump(res, f, indent=2, ensure_ascii=False, default=str)


if __name__ == "__main__":
    main()
