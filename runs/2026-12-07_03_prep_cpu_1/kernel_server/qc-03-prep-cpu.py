# Step 3 - Kaggle CPU preparation session (no GPU quota).
# The copy of this file in runs/<...>/kernel/run.py is exactly what ran on Kaggle;
# tools/kaggle_run.py fills in COMMIT so the code that runs is pinned.
import subprocess
import sys
from pathlib import Path

REPO = "https://github.com/Jint3x/Quantization_Coursework"
COMMIT = "7f816153b8a6129d960db3ae0b6b0d68e6c7c0e9"
PIP = ["transformers==4.57.1", "hf_xet"]


def run(cmd):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


run(f"git clone -q {REPO} /tmp/repo && git -C /tmp/repo checkout -q {COMMIT}")
run(f"{sys.executable} -m pip install -q " + " ".join(f'"{p}"' for p in PIP))
sys.path.insert(0, "/tmp/repo/src")

from quantlab.steps import prep_cpu  # noqa: E402

prep_cpu.main(Path("/kaggle/working"), Path("/tmp/repo"))
