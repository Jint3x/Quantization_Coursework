# Step 5b - Kaggle T4x2: GGUF Q4_K_M of granite-4.2-8b (llama.cpp) + CUDA smoke checks.
# The copy of this file in runs/<...>/kernel/run.py is exactly what ran on Kaggle;
# tools/kaggle_run.py fills in COMMIT so the code that runs is pinned.
# Needs only the standard library at this level: every heavy package is installed
# by the step into its own uv virtual environment (see quantlab/steps/quantize_gguf.py).
import subprocess
import sys
from pathlib import Path

REPO = "https://github.com/Jint3x/Quantization_Coursework"
COMMIT = "bb7027a96a328bc17a9aeeee515875d4812f5438"


def run(cmd):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


run(f"git clone -q {REPO} /tmp/repo && git -C /tmp/repo checkout -q {COMMIT}")
sys.path.insert(0, "/tmp/repo/src")

from quantlab.steps import quantize_gguf  # noqa: E402

quantize_gguf.main(Path("/kaggle/working"), Path("/tmp/repo"))
