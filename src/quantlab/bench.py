"""The three benchmarks of the project, defined once for every model and engine (Step 6).

Same items for all models (data/manifests/lm_eval_samples.json, D-decisions in config/experiment.yaml
-> evaluation.benchmarks): MMLU 57 subjects x 20 (5-shot, log-likelihood), HellaSwag 1000 (0-shot,
acc_norm), GSM8K 250 (8-shot chain of thought, chat template with thinking off, greedy, at most 500
new tokens, few-shot examples as chat turns). The same lm-eval call as the vLLM probe of the pilot
and the Step 5 smoke checks (lm-eval @ ad8737ae, D25), seeds 1234.

`run_benchmark` writes, per benchmark: <tag>_<name>_results.json (scores, config, versions) and
<tag>_<name>_samples.json.gz (every logged sample: prompts, per-choice log-likelihoods, answers).
"""
from __future__ import annotations

import gzip
import json
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SEEDS = dict(random_seed=1234, numpy_random_seed=1234, torch_random_seed=1234, fewshot_random_seed=1234)
NAMES = ("mmlu_5shot", "hellaswag_0shot", "gsm8k_cot_chat")


def load_samples() -> dict:
    return json.loads((REPO / "data" / "manifests" / "lm_eval_samples.json").read_text())


def spec(name: str, samples: dict | None = None, limit: int | None = None) -> tuple[list, dict, dict]:
    """(lm-eval task names, samples per task, extra simple_evaluate arguments) of one benchmark.
    `limit` keeps the first N items per task (local tests only)."""
    s = samples or load_samples()

    def cut(v):
        return v[:limit] if limit else v
    if name == "mmlu_5shot":
        smp = {k: cut(v) for k, v in s.items() if k.startswith("mmlu_")}
        return list(smp), smp, dict(num_fewshot=5)
    if name == "hellaswag_0shot":
        return ["hellaswag"], {"hellaswag": cut(s["hellaswag"])}, dict(num_fewshot=0)
    if name == "gsm8k_cot_chat":
        return (["gsm8k_cot"], {"gsm8k_cot": cut(s["gsm8k"])},
                dict(apply_chat_template=True, fewshot_as_multiturn=True, gen_kwargs="max_gen_toks=500"))
    raise ValueError(f"unknown benchmark {name!r}; known: {NAMES}")


def run_benchmark(lm, name: str, out: Path, tag: str, limit: int | None = None) -> dict:
    import lm_eval  # noqa: PLC0415

    tasks, smp, extra = spec(name, limit=limit)
    t = time.time()
    r = lm_eval.simple_evaluate(model=lm, tasks=tasks, samples=smp, log_samples=True, **SEEDS, **extra)
    seconds = round(time.time() - t, 1)
    samples = r.pop("samples", {})
    with gzip.open(out / f"{tag}_{name}_samples.json.gz", "wt", encoding="utf-8") as f:
        json.dump(samples, f, default=str, ensure_ascii=False)
    with open(out / f"{tag}_{name}_results.json", "w", encoding="utf-8") as f:
        json.dump(r, f, default=str, ensure_ascii=False, indent=1)
    n = sum(len(v) for v in smp.values())
    return {"seconds": seconds, "n": n, "results": r.get("results"), "samples": samples}
