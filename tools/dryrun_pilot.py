"""Local dry run of the Step 4 orchestrator before pushing it to Kaggle.

Every task function is replaced by a stub that checks the call against the real
function's signature (inspect.signature(...).bind) and returns a dummy result, so the
whole control flow of `pilot_gpu.main` runs in seconds without GPUs, venvs or models.
Catches the class of bug that ended attempt 4 (NameError in the task list).

Usage: python tools/dryrun_pilot.py      (exit code 0 = every task reached and ok)
Also run `python -m pyflakes src tools kaggle tests` before every push.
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
from quantlab.steps import pilot_gpu as pg  # noqa: E402

CALLS: list[str] = []
FAKE_FILES: list[Path] = []


def stub(name, orig, result=None, side=None):
    sig = inspect.signature(orig)

    def f(*args, **kwargs):
        sig.bind(*args, **kwargs)          # raises TypeError on a wrong call
        CALLS.append(name)
        if side:
            side(*args, **kwargs)
        return {} if result is None else result
    return f


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="dryrun_pilot_"))
    created = [p for p in FAKE_FILES if not p.exists()]
    for p in created:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()
    fake_bf16 = tmp / "input" / "cache" / "granite-4.2-8b-bf16"
    fake_bf16.mkdir(parents=True)

    def set_cache(ctx):
        ctx.bf16 = fake_bf16
        ctx.llama_cpu_bin = tmp / "bin"

    def set_variant(ctx):
        ctx.eval_variant = "cu130"

    try:
        pg.locate_cache = stub("locate_cache", pg.locate_cache, side=set_cache)
        pg.choose_eval_variant = stub("choose_eval_variant", pg.choose_eval_variant, side=set_variant)
        for n in ["clone_llama_src", "prepare_llama_bins", "install_uv", "make_venv", "venv_convert",
                  "download_small_model", "copy_bf16_local", "probe", "write_wikitext_txt", "gguf_small",
                  "llama_cuda_tests", "mount_read_speed"]:
            setattr(pg, n, stub(n, getattr(pg, n)))
        pg.free_gpus = lambda ctx: []
        env.snapshot = stub("environment", env.snapshot)
        pg.main(tmp / "working", REPO)
        status = json.loads((tmp / "working" / "small" / "status.json").read_text())
    finally:
        for p in created:
            p.unlink(missing_ok=True)
        shutil.rmtree(tmp, ignore_errors=True)
    states = {k: v["state"] for k, v in status["tasks"].items()}
    print(json.dumps(states, indent=1))
    print("probe calls:", CALLS.count("probe"), "| overall:", status.get("overall"))
    bad = {k: v for k, v in states.items() if v not in ("ok", "confirmed")}
    # a task must not run before the venv whose interpreter it uses (attempt 14 failed on this)
    builder = {"/tmp/venv-convert/bin/python": "venv_convert", "/tmp/venv-quant/bin/python": "venv_quant",
               "/tmp/venv-eval/bin/python": "venv_eval"}
    order = list(states)
    for task, py in pg.VENV_OF_TASK.items():
        if task in order and order.index(builder[py]) > order.index(task):
            bad[task] = f"runs before {builder[py]}"
    if bad or status.get("overall") != "ok":
        print("DRY RUN FAILED:", bad, status.get("failed_task"))
        return 1
    print("DRY RUN OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
