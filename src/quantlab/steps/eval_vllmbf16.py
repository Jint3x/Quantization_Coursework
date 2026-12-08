"""Step 6b rerun, BF16 only (owner, 2026-12-08): the vLLM benchmarks of the BF16 model that 6b run 1 did
not deliver, in a session of their own (AWQ and BF16 run as two parallel sessions to save time).

6b run 1 (runs/2026-12-08_06_eval_vllm_1) killed AWQ MMLU at 3191 / 4560 prompts with a 3600 s per-
benchmark limit (my mistake) and the owner cancelled the rest. Same job and settings as 6b
(`quantlab.steps.eval_vllm`, `quantlab.jobs.vllm_bench`), now with no time limit of any kind.
Edit PAIRS to rerun a subset. Outputs: small/vllm/ as in 6b.
"""
from __future__ import annotations

from pathlib import Path

from . import eval_vllm

STEP = "06_eval_vllmbf16"
PAIRS = [("bf16", b) for b in eval_vllm.BENCHES]
VENV_OF_TASK = {f"{m}_{b}": eval_vllm.VENV_OF_TASK[f"{m}_{b}"] for m, b in PAIRS}


def main(out_root: Path, repo_dir: Path) -> None:
    eval_vllm.run(out_root, repo_dir, STEP, PAIRS)
