# Step 6b rerun - Kaggle T4x2: the vLLM benchmarks that 6b run 1 did not finish (no time limit).
# The copy of this file in runs/<...>/kernel/run.py is exactly what ran on Kaggle;
# tools/kaggle_run.py fills in COMMIT so the code that runs is pinned.
# Needs only the standard library at this level: every heavy package is installed
# by the step into its own uv virtual environment (see quantlab/steps/eval_vllmredo.py).
import subprocess
import sys
from pathlib import Path

REPO = "https://github.com/Jint3x/Quantization_Coursework"
COMMIT = "3c74e61454776cdea792d795eaf4196b372afc45"


def run(cmd):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


run(f"git clone -q {REPO} /tmp/repo && git -C /tmp/repo checkout -q {COMMIT}")
sys.path.insert(0, "/tmp/repo/src")

from quantlab.steps import eval_vllmredo  # noqa: E402

eval_vllmredo.main(Path("/kaggle/working"), Path("/tmp/repo"))
