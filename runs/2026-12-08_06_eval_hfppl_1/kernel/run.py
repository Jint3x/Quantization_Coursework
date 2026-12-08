# Step 6c (AWQ vs BF16) - Kaggle T4x2: perplexity + exact KL divergence in HF transformers.
# The copy of this file in runs/<...>/kernel/run.py is exactly what ran on Kaggle;
# tools/kaggle_run.py fills in COMMIT so the code that runs is pinned.
# Needs only the standard library at this level: every heavy package is installed
# by the step into its own uv virtual environment (see quantlab/steps/eval_hfppl.py).
import subprocess
import sys
from pathlib import Path

REPO = "https://github.com/Jint3x/Quantization_Coursework"
COMMIT = "4c5335cb5dd635152e32c145c04e3742220b2987"


def run(cmd):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


run(f"git clone -q {REPO} /tmp/repo && git -C /tmp/repo checkout -q {COMMIT}")
sys.path.insert(0, "/tmp/repo/src")

from quantlab.steps import eval_hfppl  # noqa: E402

eval_hfppl.main(Path("/kaggle/working"), Path("/tmp/repo"))
