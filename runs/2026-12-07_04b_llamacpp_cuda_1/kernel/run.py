# Step 4b - Kaggle CPU session (no GPU quota): build llama.cpp with CUDA for sm_75.
# The copy of this file in runs/<...>/kernel/run.py is exactly what ran on Kaggle;
# tools/kaggle_run.py fills in COMMIT so the code that runs is pinned.
import subprocess
import sys
from pathlib import Path

REPO = "https://github.com/Jint3x/Quantization_Coursework"
COMMIT = "d367371d4e46648deaf42d0584e5204391a71872"


def run(cmd):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


run(f"git clone -q {REPO} /tmp/repo && git -C /tmp/repo checkout -q {COMMIT}")
sys.path.insert(0, "/tmp/repo/src")

from quantlab.steps import build_llamacpp_cuda  # noqa: E402

build_llamacpp_cuda.main(Path("/kaggle/working"), Path("/tmp/repo"))
