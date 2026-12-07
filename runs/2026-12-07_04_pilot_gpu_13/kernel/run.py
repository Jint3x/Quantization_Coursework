# Step 4 - Kaggle T4x2 pilot (toolchain check + timings).
# The copy of this file in runs/<...>/kernel/run.py is exactly what ran on Kaggle;
# tools/kaggle_run.py fills in COMMIT so the code that runs is pinned.
# Needs only the standard library at this level: every heavy package is installed
# by the pilot into its own uv virtual environment (see quantlab/steps/pilot_gpu.py).
import subprocess
import sys
from pathlib import Path

REPO = "https://github.com/Jint3x/Quantization_Coursework"
COMMIT = "141f2f193e067223fdace5c802c8aa950f92c50b"


def run(cmd):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


run(f"git clone -q {REPO} /tmp/repo && git -C /tmp/repo checkout -q {COMMIT}")
sys.path.insert(0, "/tmp/repo/src")

from quantlab.steps import pilot_gpu  # noqa: E402

pilot_gpu.main(Path("/kaggle/working"), Path("/tmp/repo"))
