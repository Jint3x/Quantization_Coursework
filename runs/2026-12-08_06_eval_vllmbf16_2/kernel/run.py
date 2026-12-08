# Step 6b rerun, BF16 only - Kaggle T4x2: MMLU, HellaSwag, GSM8K in vLLM (no time limits).
# The copy of this file in runs/<...>/kernel/run.py is exactly what ran on Kaggle;
# tools/kaggle_run.py fills in COMMIT so the code that runs is pinned.
# Needs only the standard library at this level: every heavy package is installed
# by the step into its own uv virtual environment (see quantlab/steps/eval_vllmbf16.py).
import subprocess
import sys
from pathlib import Path

REPO = "https://github.com/Jint3x/Quantization_Coursework"
COMMIT = "e2f2c66981d9a866e73ebd8d92eabc679c71d0ad"


def run(cmd):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


run(f"git clone -q {REPO} /tmp/repo && git -C /tmp/repo checkout -q {COMMIT}")
sys.path.insert(0, "/tmp/repo/src")

from quantlab.steps import eval_vllmbf16  # noqa: E402

eval_vllmbf16.main(Path("/kaggle/working"), Path("/tmp/repo"))
