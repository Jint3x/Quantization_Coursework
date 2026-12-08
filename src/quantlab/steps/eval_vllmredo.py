"""Step 6b, rerun of the vLLM benchmarks that Step 6b run 1 did not finish (owner, 2026-12-08).

Run 1 (runs/2026-12-08_06_eval_vllm_1) killed AWQ MMLU at 3191 / 4560 prompts with its 3600 s per-
benchmark limit (my mistake: the limit was set from a too optimistic speed estimate). Same job, same
settings (`quantlab.steps.eval_vllm`, `quantlab.jobs.vllm_bench`), now without a time limit; only the
pairs listed in PAIRS. Outputs go to small/vllm/ as in 6b.
"""
from __future__ import annotations

from pathlib import Path

from . import eval_vllm

STEP = "06_eval_vllmredo"
PAIRS = [("awq", "mmlu_5shot")]
VENV_OF_TASK = {f"{m}_{b}": eval_vllm.VENV_OF_TASK[f"{m}_{b}"] for m, b in PAIRS}


def main(out_root: Path, repo_dir: Path) -> None:
    eval_vllm.run(out_root, repo_dir, STEP, PAIRS)
