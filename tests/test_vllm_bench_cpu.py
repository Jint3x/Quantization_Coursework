"""CPU check of `quantlab.jobs.vllm_bench` before Step 6b runs it on Kaggle (2026-12-08).

There is no GPU here, so vLLM is replaced by the stand-in package in tests/fakes/vllm (deterministic
outputs: every continuation token gets log p = -(id % 7) / 3; a generation hits the 500-token cap
exactly when the prompt length is divisible by 3). Everything else is real: lm-eval @ ad8737ae's
VLLM class (subclassed by vllm_bench.meta_class), the frozen item lists, the 8B tokenizer and
chat template, quantlab.bench. The job runs as a subprocess with the same arguments as on Kaggle.
Checks, for each of the three benchmarks (first N items per task):
  1. the job exits 0 and writes results, logged samples and summary;
  2. GSM8K: every item is matched to its generation record (prompt encoded as lm-eval encodes it),
     `truncated` equals the stand-in's rule, the rate equals the requests cut by length, and no
     prompt + 500 tokens exceeds max_model_len (lm-eval's maybe_truncate would cut the prompt);
  3. log-likelihood benchmarks: every logged log-likelihood equals the stand-in's value computed
     independently from the tokenizer (so the request -> output plumbing is intact).
Usage: python tests/test_vllm_bench_cpu.py --tokenizer <8B tokenizer dir with config.json> --out DIR [--limit 4]
Exit 0 = all checks pass.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=4)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    envv = dict(os.environ, PYTHONPATH=f"{REPO / 'tests' / 'fakes'}:{REPO / 'src'}", TOKENIZERS_PARALLELISM="false")
    from transformers import AutoTokenizer  # noqa: PLC0415

    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    report, ok = {}, True
    for b in ("mmlu_5shot", "hellaswag_0shot", "gsm8k_cot_chat"):
        p = subprocess.run([sys.executable, "-m", "quantlab.jobs.vllm_bench", "--model", a.tokenizer, "--out", str(out),
                            "--name", "fake", "--bench", b, "--tp", "1", "--limit", str(a.limit)],
                           env=envv, capture_output=True, text=True)
        (out / f"{b}.log").write_text(p.stdout + p.stderr)
        rep: dict = {"exit": p.returncode}
        summ = json.loads((out / f"fake_{b}_summary.json").read_text())
        rep["n"], rep["results_keys"] = summ.get("n"), sorted((summ.get("results") or {}).keys())[:3]
        good = p.returncode == 0 and (out / f"fake_{b}_results.json").exists() and summ.get("n")
        with gzip.open(out / f"fake_{b}_samples.json.gz", "rt") as f:
            samples = json.load(f)
        if b.startswith("gsm8k"):
            g = summ["generation"]
            items = g["items"]
            expect, seen = [], set()
            for task, ss in samples.items():
                for s in ss:
                    if (task, s["doc_id"]) in seen:          # logged once per filter
                        continue
                    seen.add((task, s["doc_id"]))
                    prompt = s["arguments"]["gen_args_0"]["arg_0"] if isinstance(s["arguments"], dict) \
                        else s["arguments"][0][0]
                    expect.append(len(tok(prompt, add_special_tokens=False)["input_ids"]) % 3 == 0)
            rep.update(n_with_meta=g["n_with_meta"], truncation_rate=g["truncation_rate"],
                       requests_cut_by_length=g["requests_cut_by_length"], requests=g["requests"],
                       max_prompt_tokens=g["max_prompt_tokens"], expected_truncated=expect,
                       got_truncated=[x["truncated"] for x in items])
            good = good and g["n_with_meta"] == len(items) == summ["n"] \
                and [x["truncated"] for x in items] == expect \
                and g["requests_cut_by_length"] == sum(expect) \
                and g["max_prompt_tokens"] + 500 <= summ["max_model_len"]
        else:
            # independent recomputation of the stand-in's log-likelihoods for each logged request
            worst = 0.0
            nreq = 0
            for task, ss in samples.items():
                for s in ss:
                    args = s["arguments"]
                    args = list(args.values()) if isinstance(args, dict) else args
                    for arg, resp in zip(args, s["resps"]):
                        ctx, cont = (arg["arg_0"], arg["arg_1"]) if isinstance(arg, dict) else (arg[0], arg[1])
                        whole = tok(ctx + cont, add_special_tokens=False)["input_ids"]
                        c = tok(ctx, add_special_tokens=False)["input_ids"]
                        want = sum(-(t % 7) / 3 for t in whole[len(c):])
                        worst = max(worst, abs(float(resp[0][0]) - want))
                        nreq += 1
            rep.update(loglikelihood_requests=nreq, max_abs_diff=worst)
            good = good and nreq > 0 and worst < 1e-6
        rep["ok"] = bool(good)
        ok = ok and bool(good)
        report[b] = rep
        print(b, json.dumps({k: v for k, v in rep.items() if not k.endswith("truncated")}), flush=True)
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print("OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
