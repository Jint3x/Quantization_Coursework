"""Local dry run of the Step 5 orchestrators (5a AWQ and 5b GGUF) before pushing them to Kaggle.

Every task building block is replaced by a stub that checks the call against the real
signature and returns a dummy result; `run_logged` records each command instead of running it.
For commands of our own job scripts (`-m quantlab.<module> ...`) the arguments are parsed with
that script's real argument parser, so a misspelled option fails here, not after hours on a T4.
Also checks that no command contains an unset path ("None") and that every job runs after the
venv whose interpreter it uses (pilot attempt 14 failed on exactly this).

Usage: python tools/dryrun_quantize.py      (exit code 0 = both orchestrators ran every task)
"""
from __future__ import annotations

import importlib
import inspect
import json
import shlex
import shutil
import sys
import tempfile
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from quantlab import env  # noqa: E402
from quantlab import kaggle_tasks as kt  # noqa: E402
from quantlab.steps import quantize_awq, quantize_gguf  # noqa: E402

CMDS: list[tuple[str, str]] = []


def stub(name, orig, side=None):
    sig = inspect.signature(orig)

    def f(*args, **kwargs):
        sig.bind(*args, **kwargs)          # raises TypeError on a wrong call
        if side:
            side(*args, **kwargs)
        return {}
    return f


def check_cmd(name: str, cmd: str) -> list[str]:
    problems = []
    if "None" in cmd:
        problems.append(f"{name}: unset path in command: {cmd}")
    parts = shlex.split(cmd)
    if "-m" in parts:
        mod = parts[parts.index("-m") + 1]
        args = parts[parts.index("-m") + 2:]
        if not mod.startswith("quantlab."):
            return problems
        # the agent venv has no torch/vllm: stand-in modules are enough to build the parsers
        for dep in ("torch", "requests", "numpy"):
            try:
                importlib.import_module(dep)
            except ImportError:
                sys.modules[dep] = types.ModuleType(dep)
        m = importlib.import_module(mod)
        if hasattr(m, "parser"):
            try:
                m.parser().parse_args(args)
            except SystemExit:
                problems.append(f"{name}: {mod} rejects its arguments: {args}")
        elif not hasattr(m, "main"):
            problems.append(f"{name}: {mod} has no main()")
    return problems


def fake_run_logged(ctx, name, cmd, timeout=None, cwd="/tmp", milestones=None):
    CMDS.append((name, cmd))
    return {"seconds": 0.0}


def run_one(step_mod, tmp: Path) -> tuple[dict, list[str]]:
    fake_root = tmp / "input" / "cache"
    fake_bf16 = fake_root / kt.BF16_DIR
    fake_bf16.mkdir(parents=True, exist_ok=True)

    def set_cache(ctx, need_llama):
        ctx.bf16 = fake_bf16
        if need_llama:
            ctx.llama_cpu_bin = fake_root / "llama.cpp" / "cpu" / "bin"
            ctx.llama_cuda_tar = tmp / "llama.cpp-cuda.tar.gz"

    def set_bins(ctx):
        ctx.llama_cpu_bin, ctx.llama_cuda_bin = Path("/tmp/llama-cpu/bin"), Path("/tmp/llama-cuda/bin")

    def set_src(ctx):
        ctx.llama_src = kt.LLAMA_SRC

    def set_local(ctx):
        ctx.bf16 = kt.LOCAL_BF16

    kt.locate_cache = stub("locate_cache", ORIG["locate_cache"], set_cache)
    kt.prepare_llama_bins = stub("prepare_llama_bins", ORIG["prepare_llama_bins"], set_bins)
    kt.clone_llama_src = stub("clone_llama_src", ORIG["clone_llama_src"], set_src)
    kt.copy_bf16_local = stub("copy_bf16_local", ORIG["copy_bf16_local"], set_local)
    for n in ("install_uv", "make_venv", "venv_convert", "write_wikitext_txt"):
        setattr(kt, n, stub(n, ORIG[n]))
    kt.run_logged = fake_run_logged
    kt.free_gpus = lambda: []
    env.snapshot = stub("environment", ORIG["environment"])
    CMDS.clear()
    out = tmp / ("working_" + step_mod.STEP)
    step_mod.main(out, REPO)
    status = json.loads((out / "small" / "status.json").read_text())
    states = {k: v["state"] for k, v in status["tasks"].items()}
    problems = [f"{k}: {v}" for k, v in states.items() if v != "ok"]
    if status.get("overall") != "ok":
        problems.append(f"overall {status.get('overall')}, failed task {status.get('failed_task')}")
    order = list(states)
    problems += [f"{t}: {p}" for t, p in kt.check_venv_order(order, step_mod.VENV_OF_TASK).items()]
    for name, cmd in CMDS:
        problems += check_cmd(name, cmd)
    return {"tasks": states, "commands": [f"{n}: {c}" for n, c in CMDS]}, problems


ORIG = {n: getattr(kt, n) for n in ("locate_cache", "prepare_llama_bins", "clone_llama_src", "copy_bf16_local",
                                    "install_uv", "make_venv", "venv_convert", "write_wikitext_txt")}
ORIG["environment"] = env.snapshot


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="dryrun_quantize_"))
    bad = []
    try:
        for mod in (quantize_awq, quantize_gguf):
            rep, problems = run_one(mod, tmp)
            print(f"== {mod.STEP}")
            print(json.dumps(rep, indent=1))
            bad += [f"{mod.STEP}: {p}" for p in problems]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if bad:
        print("DRY RUN FAILED:\n  " + "\n  ".join(bad))
        return 1
    print("DRY RUN OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
