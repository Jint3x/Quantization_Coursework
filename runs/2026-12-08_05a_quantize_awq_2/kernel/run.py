# Step 5a - Kaggle T4x2: AWQ W4A16 of granite-4.2-8b (llm-compressor) + vLLM smoke check.
# The copy of this file in runs/<...>/kernel/run.py is exactly what ran on Kaggle;
# tools/kaggle_run.py fills in COMMIT so the code that runs is pinned.
# Needs only the standard library at this level: every heavy package is installed
# by the step into its own uv virtual environment (see quantlab/steps/quantize_awq.py).
import subprocess
import sys
from pathlib import Path

REPO = "https://github.com/Jint3x/Quantization_Coursework"
COMMIT = "47543a829aece8b77a63f1fedd0c0663d44632d6"


def run(cmd):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


run(f"git clone -q {REPO} /tmp/repo && git -C /tmp/repo checkout -q {COMMIT}")
sys.path.insert(0, "/tmp/repo/src")

from quantlab.steps import quantize_awq  # noqa: E402

quantize_awq.main(Path("/kaggle/working"), Path("/tmp/repo"))
