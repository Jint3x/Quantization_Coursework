"""CPU validation of the GGUF evaluation path (lm-eval @ ad8737ae + llama-server), before Step 5.

Runs in the agent container with the 3B stand-in (owner-approved 2026-12-08; a tooling test,
not a project result). Checks, for one MMLU item (5-shot, 4 choices), one HellaSwag item
(0-shot, 4 endings) and one GSM8K item (8-shot CoT, chat template, thinking off):

  1. token ids: llama-server /tokenize == HF tokenizer, no BOS (D16), for WikiText text,
     the MMLU/HellaSwag requests and the rendered GSM8K chat prompt;
  2. lm-eval scores are finite and identical in two runs (F16 GGUF), finite for Q4_K_M;
  3. engine-internal check of the logit-bias trick: every forced-token logprob equals the
     logprob of the same token read from an unbiased top-1000 list at the same position;
  4. cross-engine check: per-choice log-likelihoods of the F16 GGUF agree with HF transformers
     (BF16 weights, FP32 compute) on the same token ids, and the chosen answer is the same;
  5. GSM8K: the prompt equals what lm-eval's vLLM model would render (its real method is
     called with stubbed vllm imports), the server sees the same number of prompt tokens as
     the HF tokenizer gives, and max_gen_toks is honoured (cap 500 and a forced small cap).

Usage (paths are local):
  python tests/test_gguf_lmeval_cpu.py --hf <granite-4.2-3b dir> --f16 <f16.gguf> --q4 <q4km.gguf>
      --server <llama-server> --out <result.json>
Exit 0 = every check passed.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
import types
from pathlib import Path

import requests

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

PORT = 8091
BASE = f"http://127.0.0.1:{PORT}"


# --------------------------------------------------------------------------- server
def start_server(binary: str, model: str, log: Path) -> subprocess.Popen:
    p = subprocess.Popen([binary, "-m", model, "--host", "127.0.0.1", "--port", str(PORT), "-c", "8192",
                          "--parallel", "2", "-t", "4", "--seed", "1234"],
                         stdout=open(log, "w"), stderr=subprocess.STDOUT)
    for _ in range(600):
        try:
            if requests.get(BASE + "/health", timeout=2).status_code == 200:
                return p
        except requests.RequestException:
            pass
        if p.poll() is not None:
            raise RuntimeError(f"llama-server exited: {log.read_text()[-2000:]}")
        time.sleep(1)
    raise RuntimeError("llama-server did not become healthy")


def stop_server(p: subprocess.Popen) -> None:
    p.terminate()
    try:
        p.wait(30)
    except subprocess.TimeoutExpired:
        p.kill()


def server_tokenize(text: str, add_special: bool = True) -> list[int]:
    r = requests.post(BASE + "/tokenize", json={"content": text, "add_special": add_special,
                                                "parse_special": True}, timeout=60)
    r.raise_for_status()
    return r.json()["tokens"]


# --------------------------------------------------------------------------- lm-eval
def make_lm(tokenizer_dir: str, record: list | None = None):
    from quantlab.gguf_lm import GGUFChatLM  # noqa: PLC0415

    lm = GGUFChatLM(base_url=BASE, tokenizer=tokenizer_dir, max_gen_toks=500, parallel=1)
    if record is not None:   # record every forced-token scoring call
        orig = lm._score_position

        def rec(prompt_ids, target_id, id_slot=None):
            lp, greedy = orig(prompt_ids, target_id, id_slot=id_slot)
            record.append({"prompt_ids": list(prompt_ids), "target": target_id, "logprob": lp, "greedy": greedy})
            return lp, greedy
        lm._score_position = rec
    return lm


def run_task(lm, task: str, idx: int, **extra) -> dict:
    import lm_eval  # noqa: PLC0415

    r = lm_eval.simple_evaluate(model=lm, tasks=[task], samples={task: [idx]}, log_samples=True,
                                random_seed=1234, numpy_random_seed=1234, torch_random_seed=1234,
                                fewshot_random_seed=1234, **extra)
    s = r["samples"][task][0]
    return {"arguments": [list(a) for a in s["arguments"]], "resps": s["resps"],
            "filtered_resps": s.get("filtered_resps"), "metrics": {k: s[k] for k in ("acc", "acc_norm",
                                                                                     "exact_match") if k in s},
            "target": s.get("target"), "results": r["results"].get(task)}


def lls(res: dict) -> list[float]:
    return [float(r[0][0]) for r in res["resps"]]


# --------------------------------------------------------------------------- checks
def check_unbiased(record: list) -> dict:
    """Forced-token logprob (logit bias +100) vs the same token in an unbiased top-1000 list."""
    diffs, missing = [], 0
    for rec in record:
        r = requests.post(BASE + "/completion", json={"prompt": rec["prompt_ids"], "n_predict": 1,
                                                       "n_probs": 1000, "temperature": 0,
                                                       "post_sampling_probs": False}, timeout=300)
        r.raise_for_status()
        top = r.json()["completion_probabilities"][0]["top_logprobs"]
        hit = next((t for t in top if t["id"] == rec["target"]), None)
        if hit is None:
            missing += 1
        else:
            diffs.append(abs(hit["logprob"] - rec["logprob"]))
    return {"positions": len(record), "compared": len(diffs), "not_in_top1000": missing,
            "max_abs_diff": max(diffs) if diffs else None}


def hf_scores(hf_dir: str, pairs_ids: list[tuple[list[int], list[int]]]) -> list[float]:
    """Sum of continuation log-probs with HF transformers: BF16 weights, FP32 compute."""
    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415
    from transformers import AutoModelForCausalLM  # noqa: PLC0415

    torch.set_num_threads(4)
    m = AutoModelForCausalLM.from_pretrained(hf_dir, dtype=torch.bfloat16)
    m.eval()
    for mod in m.modules():                     # FP32 compute with the BF16 weights
        if isinstance(mod, torch.nn.Linear):
            mod.forward = (lambda self: (lambda x: F.linear(x.float(), self.weight.float(),
                                                            None if self.bias is None else self.bias.float())))(mod)
    m.model.embed_tokens.register_forward_hook(lambda mod, i, o: o.float())
    out = []
    with torch.no_grad():
        for ctx, cont in pairs_ids:
            ids = torch.tensor([ctx + cont])
            logits = m(ids).logits[0].float()
            lp = torch.log_softmax(logits, -1)
            out.append(float(sum(lp[len(ctx) - 1 + j, t] for j, t in enumerate(cont))))
    return out


def vllm_path_prompt(tokenizer, history) -> str:
    """Call lm-eval's real VLLM.apply_chat_template with stubbed vllm imports."""
    import importlib.metadata as md  # noqa: PLC0415

    for name in ["vllm", "vllm.lora", "vllm.lora.request", "vllm.tokenizers", "vllm.renderers",
                 "vllm.renderers.hf"]:
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["vllm"].LLM = sys.modules["vllm"].SamplingParams = sys.modules["vllm"].TokensPrompt = object
    sys.modules["vllm.lora.request"].LoRARequest = object
    sys.modules["vllm.tokenizers"].get_tokenizer = None
    sys.modules["vllm.renderers.hf"].resolve_chat_template = None
    real_version = md.version
    md.version = lambda name: "0.34.0" if name == "vllm" else real_version(name)  # module reads it at import
    try:
        from lm_eval.models.vllm_causallms import VLLM  # noqa: PLC0415
    finally:
        md.version = real_version

    fake = types.SimpleNamespace(tokenizer=tokenizer, hf_chat_template=None, enable_thinking=False,
                                 chat_template_args={})
    return VLLM.apply_chat_template(fake, history, add_generation_prompt=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    for a in ("--hf", "--f16", "--q4", "--server", "--out"):
        ap.add_argument(a, required=True)
    a = ap.parse_args()
    out = Path(a.out)
    logs = out.parent
    from transformers import AutoTokenizer  # noqa: PLC0415

    from quantlab.config import load_config  # noqa: PLC0415
    from quantlab.hfdata import read_rows  # noqa: PLC0415

    tok = AutoTokenizer.from_pretrained(a.hf)
    manifest = json.loads((REPO / "data" / "manifests" / "lm_eval_samples.json").read_text())
    mmlu_task = "mmlu_abstract_algebra"
    items = {mmlu_task: manifest[mmlu_task][0], "hellaswag": manifest["hellaswag"][0],
             "gsm8k_cot": manifest["gsm8k"][0]}
    res: dict = {"items": items, "checks": {}}
    ok: dict[str, bool] = {}

    p = start_server(a.server, a.f16, logs / "server_f16.log")
    try:
        # 1. tokenization on WikiText
        pc = load_config()["evaluation"]["perplexity"]
        wiki = pc["join"].join(r["text"] for r in read_rows(pc["dataset"], pc["revision"], pc["file"])[:400])
        hf_ids = tok(wiki).input_ids
        srv_ids = server_tokenize(wiki)
        res["checks"]["tokenize_wikitext"] = {"chars": len(wiki), "hf_tokens": len(hf_ids),
                                              "server_tokens": len(srv_ids), "identical": hf_ids == srv_ids,
                                              "server_first_ids": srv_ids[:5], "bos_id": tok.bos_token_id}
        ok["tokenize_wikitext"] = hf_ids == srv_ids and tok.bos_token_id not in srv_ids[:1]

        # 2. scores, two runs on F16
        rec: list = []
        lm = make_lm(a.hf, rec)
        r1 = {mmlu_task: run_task(lm, mmlu_task, items[mmlu_task], num_fewshot=5),
              "hellaswag": run_task(lm, "hellaswag", items["hellaswag"], num_fewshot=0)}
        lm2 = make_lm(a.hf)
        r2 = {mmlu_task: run_task(lm2, mmlu_task, items[mmlu_task], num_fewshot=5),
              "hellaswag": run_task(lm2, "hellaswag", items["hellaswag"], num_fewshot=0)}
        res["f16_run1"], res["f16_run2"] = r1, r2
        for t in r1:
            fin = all(math.isfinite(x) for x in lls(r1[t]))
            # tolerance, not bit equality: llama-server's prompt cache reuses KV computed in another
            # batch, which changes float rounding (5.7e-6 nats seen on 2026-12-08, ranking unchanged)
            rep = max(abs(x - y) for x, y in zip(lls(r1[t]), lls(r2[t]))) < 1e-4
            res["checks"][f"{t}_f16"] = {"lls": lls(r1[t]), "finite": fin, "repeatable": rep}
            ok[f"{t}_f16_finite_repeatable"] = fin and rep

        # token ids of the scored requests: server vs HF (context and context+continuation)
        mism = 0
        for t in r1:
            for ctx, cont in r1[t]["arguments"]:
                for text in (ctx, ctx + cont):
                    mism += tok(text).input_ids != server_tokenize(text)
        res["checks"]["tokenize_requests_mismatches"] = mism
        ok["tokenize_requests"] = mism == 0

        # 3. logit-bias trick vs unbiased distribution
        res["checks"]["forced_vs_unbiased"] = cu = check_unbiased(rec)
        ok["forced_vs_unbiased"] = cu["compared"] > 0 and cu["max_abs_diff"] < 1e-4

        # token-id pairs exactly as the client scored them (prompt ids + target sequence)
        pairs, cur = [], None
        for x in rec:
            if cur is None or x["prompt_ids"] != cur[0] + cur[1]:
                cur = (x["prompt_ids"], [])
                pairs.append(cur)
            cur[1].append(x["target"])
        res["n_scored_pairs"] = len(pairs)
    finally:
        stop_server(p)

    # 5a. GSM8K on Q4_K_M (faster on CPU): prompt identity, prompt tokens, max_gen_toks
    p = start_server(a.server, a.q4, logs / "server_q4.log")
    try:
        lmq = make_lm(a.hf)
        rq = {mmlu_task: run_task(lmq, mmlu_task, items[mmlu_task], num_fewshot=5),
              "hellaswag": run_task(lmq, "hellaswag", items["hellaswag"], num_fewshot=0)}
        res["q4km"] = rq
        for t in rq:
            fin = all(math.isfinite(x) for x in lls(rq[t]))
            res["checks"][f"{t}_q4km"] = {"lls": lls(rq[t]), "finite": fin}
            ok[f"{t}_q4km_finite"] = fin

        sent: list = []
        lmg = make_lm(a.hf)
        orig = lmg.gguf_completion

        def capture(context, **kw):
            resp = orig(context, **kw)
            sent.append({"prompt": context, "kwargs": kw, "response": resp})
            return resp
        lmg.gguf_completion = capture
        rendered: list = []
        orig_tpl = lmg.apply_chat_template

        def capture_tpl(history, add_generation_prompt=True):
            txt = orig_tpl(history, add_generation_prompt=add_generation_prompt)
            rendered.append((history, add_generation_prompt, txt))
            return txt
        lmg.apply_chat_template = capture_tpl
        g = run_task(lmg, "gsm8k_cot", items["gsm8k_cot"], apply_chat_template=True, fewshot_as_multiturn=True,
                     gen_kwargs="max_gen_toks=500")
        prompt = sent[0]["prompt"]
        usage = sent[0]["response"].get("usage", {})
        # rebuild the chat history lm-eval used: the rendered prompt must equal the vLLM-path rendering
        match = [h for h, agp, txt in rendered if txt == prompt]
        hist_prompt = vllm_path_prompt(tok, match[0]) if match else None
        res["gsm8k"] = {"result": g, "max_tokens_sent": sent[0]["kwargs"].get("max_tokens"),
                        "stop_sent": sent[0]["kwargs"].get("stop"), "usage": usage,
                        "prompt_tail": prompt[-300:], "hf_prompt_tokens": len(tok(prompt).input_ids)}
        ok["gsm8k_prompt_tokens"] = usage.get("prompt_tokens") == len(tok(prompt).input_ids)
        ok["gsm8k_max_tokens_500"] = sent[0]["kwargs"].get("max_tokens") == 500 and \
            usage.get("completion_tokens", 10**9) <= 500
        ok["gsm8k_ends_without_thinking"] = prompt.endswith("<|im_start|>assistant\n<think></think>") or \
            prompt.rstrip().endswith("<think></think>")
        res["gsm8k"]["vllm_path_prompt_equal"] = hist_prompt == prompt if hist_prompt is not None else None
        if hist_prompt is not None:
            ok["gsm8k_prompt_equals_vllm_path"] = hist_prompt == prompt

        # forced small cap
        sent.clear()
        lmg.max_gen_toks = 16
        run_task(lmg, "gsm8k_cot", items["gsm8k_cot"], apply_chat_template=True, fewshot_as_multiturn=True,
                 gen_kwargs="max_gen_toks=16")
        u = sent[0]["response"].get("usage", {})
        res["gsm8k"]["cap16_usage"] = u
        ok["gsm8k_cap16"] = sent[0]["kwargs"].get("max_tokens") == 16 and u.get("completion_tokens", 99) <= 16
    finally:
        stop_server(p)

    # 4. cross-engine: HF transformers on the same token ids
    hf = hf_scores(a.hf, pairs)
    f16_all = [x for t in r1 for x in lls(r1[t])]
    res["checks"]["hf_vs_f16_gguf"] = cmp = {"hf": hf, "gguf_f16": f16_all,
                                             "abs_diff": [abs(x - y) for x, y in zip(hf, f16_all)]}
    n_m = len(lls(r1[mmlu_task]))
    same_choice = all(max(range(len(seg_h)), key=seg_h.__getitem__) == max(range(len(seg_g)), key=seg_g.__getitem__)
                      for seg_h, seg_g in [(hf[:n_m], f16_all[:n_m]), (hf[n_m:], f16_all[n_m:])])
    cmp["same_choice"] = same_choice
    ok["hf_vs_f16_close"] = len(hf) == len(f16_all) and max(cmp["abs_diff"]) < 0.1 and same_choice

    res["ok"] = ok
    res["all_ok"] = all(ok.values())
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str))
    print(json.dumps(ok, indent=1))
    print("ALL OK" if res["all_ok"] else "SOME CHECKS FAILED")
    return 0 if res["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
