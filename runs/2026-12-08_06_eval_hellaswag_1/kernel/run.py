# Step 6 (Q4_K_M) - Kaggle T4x2: HellaSwag rerun in llama.cpp (llama-server + lm-eval).
# The copy of this file in runs/<...>/kernel/run.py is exactly what ran on Kaggle;
# tools/kaggle_run.py fills in COMMIT so the code that runs is pinned.
# Needs only the standard library at this level: every heavy package is installed
# by the step into its own uv virtual environment (see quantlab/steps/eval_hellaswag.py).
import subprocess
import sys
from pathlib import Path

REPO = "https://github.com/Jint3x/Quantization_Coursework"
COMMIT = "d902b9d72b238dd01f2b814e8dee5ebfb61927e8"


def run(cmd):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


run(f"git clone -q {REPO} /tmp/repo && git -C /tmp/repo checkout -q {COMMIT}")
sys.path.insert(0, "/tmp/repo/src")

from quantlab.steps import eval_hellaswag  # noqa: E402

eval_hellaswag.main(Path("/kaggle/working"), Path("/tmp/repo"))
