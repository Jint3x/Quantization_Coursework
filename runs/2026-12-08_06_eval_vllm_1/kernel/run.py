# Step 6b (AWQ W4A16 + BF16) - Kaggle T4x2: MMLU, HellaSwag, GSM8K in vLLM (lm-eval).
# The copy of this file in runs/<...>/kernel/run.py is exactly what ran on Kaggle;
# tools/kaggle_run.py fills in COMMIT so the code that runs is pinned.
# Needs only the standard library at this level: every heavy package is installed
# by the step into its own uv virtual environment (see quantlab/steps/eval_vllm.py).
import subprocess
import sys
from pathlib import Path

REPO = "https://github.com/Jint3x/Quantization_Coursework"
COMMIT = "a3f861de8430d1352e5ed09f4ff680d046ef434d"


def run(cmd):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


run(f"git clone -q {REPO} /tmp/repo && git -C /tmp/repo checkout -q {COMMIT}")
sys.path.insert(0, "/tmp/repo/src")

from quantlab.steps import eval_vllm  # noqa: E402

eval_vllm.main(Path("/kaggle/working"), Path("/tmp/repo"))
