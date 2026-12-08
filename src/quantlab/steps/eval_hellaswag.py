"""Step 6, Q4_K_M: HellaSwag only (rerun, 2026-12-08).

Run 1 of `eval_q4km` (runs/2026-12-08_06_eval_q4km_1) finished MMLU, GSM8K and the perplexity /
KL divergence part, but HellaSwag failed at pair 3,972 of 4,000: llama-server answered one scoring
request without log-probabilities and lm-eval's GGUF client crashed. `GGUFChatLM` now retries such
requests (up to 5 times, each retry recorded). Same setup and settings as run 1 otherwise.
"""
from __future__ import annotations

from pathlib import Path

from . import eval_q4km

STEP = "06_eval_hellaswag"
VENV_OF_TASK = {"bench_hellaswag_0shot": eval_q4km.VENV_OF_TASK["bench_hellaswag_0shot"]}


def main(out_root: Path, repo_dir: Path) -> None:
    eval_q4km.run(out_root, repo_dir, STEP, ("hellaswag_0shot",), with_ppl=False)
