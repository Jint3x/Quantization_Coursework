"""Local dry run of the Step 6 evaluation orchestrators before pushing them to Kaggle
(preflight runs it for every step named 06_eval_*).

Reuses the stubs of tools/dryrun_quantize.py: every building block is checked against its real
signature, commands are recorded instead of run, commands of our own job scripts are parsed with
their real argument parsers, no "None" paths, every job runs after the venv it uses.

Usage: python tools/dryrun_eval.py      (exit code 0 = every orchestrator ran every task)
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from collections import namedtuple
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dryrun_quantize as dq  # noqa: E402

from quantlab.steps import eval_hellaswag, eval_hfppl, eval_q4km, eval_vllm, eval_vllmawq, eval_vllmbf16  # noqa: E402


def fake_run_logged(ctx, name, cmd, timeout=None, cwd="/tmp", milestones=None):
    dq.CMDS.append((name, cmd))
    (ctx.logs / f"{name}.log").write_text(f"$ {cmd}\n")      # jobs' log files exist after a real run
    return {"seconds": 0.0}


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="dryrun_eval_"))
    bad = []
    du = namedtuple("du", "total used free")
    real_du = shutil.disk_usage
    try:
        eval_q4km.locate_q4km = dq.stub("locate_q4km", eval_q4km.locate_q4km)
        eval_vllm.locate_awq = dq.stub("locate_awq", eval_vllm.locate_awq)
        eval_vllm.pinned_awq(dq.REPO)["files"]["model.safetensors"]     # the pin exists and parses
        shutil.disk_usage = lambda p: du(2.6e12, 0, 2.6e12)    # Kaggle /tmp, not this container
        orig_rl = dq.fake_run_logged
        dq.fake_run_logged = fake_run_logged
        for mod in (eval_q4km, eval_hellaswag, eval_vllm, eval_hfppl, eval_vllmawq, eval_vllmbf16):
            rep, problems = dq.run_one(mod, tmp)
            print(f"== {mod.STEP}")
            print(json.dumps(rep, indent=1))
            bad += [f"{mod.STEP}: {p}" for p in problems]
        dq.fake_run_logged = orig_rl
    finally:
        shutil.disk_usage = real_du
        shutil.rmtree(tmp, ignore_errors=True)
    if bad:
        print("DRY RUN FAILED:\n  " + "\n  ".join(bad))
        return 1
    print("DRY RUN OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
