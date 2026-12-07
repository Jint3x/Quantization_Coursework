"""Local dry run of the Step 4b orchestrator (all tasks stubbed with signature checks).

Usage: python tools/dryrun_llamacpp.py   (exit 0 = every task reached and ok)
"""
from __future__ import annotations

import inspect
import json
import shutil
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from quantlab import env  # noqa: E402
from quantlab.steps import build_llamacpp_cuda as b  # noqa: E402


def stub(orig):
    sig = inspect.signature(orig)

    def f(*args, **kwargs):
        sig.bind(*args, **kwargs)
        return {}
    return f


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="dryrun_llamacpp_"))
    try:
        for n in ("install_toolkit", "clone", "build", "package"):
            setattr(b, n, stub(getattr(b, n)))
        env.snapshot = stub(env.snapshot)
        b.main(tmp / "working", REPO)
        status = json.loads((tmp / "working" / "small" / "status.json").read_text())
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    states = {k: v["state"] for k, v in status["tasks"].items()}
    print(states, status.get("overall"))
    ok = status.get("overall") == "ok" and len(states) == 5
    print("DRY RUN OK" if ok else "DRY RUN FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
