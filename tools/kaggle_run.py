"""Prepare, push, watch and fetch Kaggle runs; every run gets an immutable folder.

  python -I tools/kaggle_run.py prepare 03_prep_cpu          -> runs/<date>_03_prep_cpu_<n>/
  python -I tools/kaggle_run.py push    runs/<run> [--accelerator NvidiaTeslaT4] [--timeout S]
  python -I tools/kaggle_run.py status  runs/<run>
  python -I tools/kaggle_run.py wait    runs/<run>            (polls every 60 s)
  python -I tools/kaggle_run.py fetch   runs/<run> [--pattern REGEX]
  python -I tools/kaggle_run.py quota

The Kaggle token is injected by the network proxy (see tools/kaggle_cli.py).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLI = [sys.executable, "-I", str(ROOT / "tools" / "kaggle_cli.py")]
os.environ.setdefault("KAGGLE_API_TOKEN", "KGAT_proxy_injected")


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def git(*args) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True).stdout.strip()


def cli(*args) -> str:
    p = subprocess.run([*CLI, *args], capture_output=True, text=True)
    out = p.stdout + p.stderr
    if p.returncode != 0:
        raise SystemExit(f"kaggle {' '.join(args)} failed:\n{out}")
    return out


def quota() -> dict:
    from kagglesdk import KaggleClient  # noqa: PLC0415
    from kagglesdk.kernels.types.kernels_api_service import ApiGetAcceleratorQuotaStatisticsRequest  # noqa: PLC0415

    with KaggleClient() as k:
        r = k.kernels.kernels_api_client.get_accelerator_quota_statistics(ApiGetAcceleratorQuotaStatisticsRequest())
    return {"queried_utc": now(), **json.loads(r.to_json())} if hasattr(r, "to_json") else {"queried_utc": now(), "raw": str(r)}


def load(run: Path) -> dict:
    return json.loads((run / "run.json").read_text())


def save(run: Path, meta: dict) -> None:
    (run / "run.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")


def preflight(step: str) -> None:
    """Checks that must pass before any GPU time is spent (attempt 4 of the pilot died on a
    NameError after 4 s): pyflakes over all code, then the step's local dry run if it has one
    (tools/dryrun_<name>.py, name = step without its number prefix, e.g. 04_pilot_gpu -> pilot)."""
    py = sys.executable
    r = subprocess.run([py, "-m", "pyflakes", "src", "tools", "kaggle", "tests"], cwd=ROOT,
                       capture_output=True, text=True)
    if r.returncode:
        raise SystemExit("preflight: pyflakes found problems:\n" + r.stdout + r.stderr)
    name = step.split("_", 1)[1].rsplit("_", 1)[0] if "_" in step else step
    dry = ROOT / "tools" / f"dryrun_{name}.py"
    if dry.exists():
        r = subprocess.run([py, str(dry)], cwd=ROOT, capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(f"preflight: {dry.name} failed:\n" + (r.stdout + r.stderr)[-4000:])
        print(f"preflight: pyflakes clean, {dry.name} OK")
    else:
        print(f"preflight: pyflakes clean (no {dry.name})")


def prepare(step: str) -> Path:
    src = ROOT / "kaggle" / step
    if git("status", "--porcelain", "--", "src", "config", "kaggle", "tools"):
        raise SystemExit("commit src/, config/, kaggle/ and tools/ first: the run must use pushed code")
    preflight(step)
    git("fetch", "-q", "origin", "+refs/heads/main:refs/remotes/origin/main")
    commit = git("rev-parse", "HEAD")
    if subprocess.run(["git", "-C", str(ROOT), "merge-base", "--is-ancestor", commit, "origin/main"]).returncode:
        raise SystemExit(f"HEAD {commit} is not on origin/main yet: push it first")
    date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    n = 1
    while (ROOT / "runs" / f"{date}_{step}_{n}").exists():
        n += 1
    run = ROOT / "runs" / f"{date}_{step}_{n}"
    (run / "kernel").mkdir(parents=True)
    meta_k = json.loads((src / "kernel-metadata.json").read_text())
    (run / "kernel" / "kernel-metadata.json").write_text(json.dumps(meta_k, indent=2) + "\n")
    (run / "kernel" / meta_k["code_file"]).write_text((src / "run_template.py").read_text().replace("__COMMIT__", commit))
    save(run, {"step": step, "run": run.name, "kernel_id": meta_k["id"], "code_commit": commit, "prepared_utc": now()})
    print(run.relative_to(ROOT))
    return run


def push(run: Path, accelerator: str | None, timeout: int | None) -> None:
    meta = load(run)
    meta["quota_before"] = quota()
    args = ["kernels", "push", "-p", str(run / "kernel")]
    if accelerator:
        args += ["--accelerator", accelerator]
    if timeout:
        args += ["--timeout", str(timeout)]
    meta.update(pushed_utc=now(), accelerator=accelerator, timeout_s=timeout)
    meta["push_output"] = cli(*args).strip()
    m = re.search(r"version (\d+)", meta["push_output"])
    meta["kernel_version"] = int(m.group(1)) if m else None
    save(run, meta)
    print(meta["push_output"])


def status(run: Path) -> str:
    out = cli("kernels", "status", load(run)["kernel_id"]).strip()
    print(out)
    return out


def wait(run: Path, every: int = 60) -> None:
    while True:
        s = status(run).lower()
        if any(k in s for k in ("complete", "error", "cancel")):
            meta = load(run)
            meta.update(final_status=s, finished_seen_utc=now())
            save(run, meta)
            return
        time.sleep(every)


def fetch(run: Path, pattern: str | None) -> None:
    meta = load(run)
    out = run / "output"
    out.mkdir(exist_ok=True)
    args = ["kernels", "output", meta["kernel_id"], "-p", str(out), "-o"]
    if pattern:
        args += ["--file-pattern", pattern]
    meta["fetch_output_tail"] = cli(*args)[-2000:]
    srv = run / "kernel_server"
    srv.mkdir(exist_ok=True)
    cli("kernels", "pull", meta["kernel_id"], "-p", str(srv), "-m")
    meta["quota_after"] = quota()
    meta["fetched_utc"] = now()
    save(run, meta)
    print(f"fetched into {out.relative_to(ROOT)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "push", "status", "wait", "fetch", "quota"])
    ap.add_argument("target", nargs="?")
    ap.add_argument("--accelerator")
    ap.add_argument("--timeout", type=int)
    ap.add_argument("--pattern")
    a = ap.parse_args()
    if a.cmd == "quota":
        print(json.dumps(quota(), indent=2))
    elif a.cmd == "prepare":
        prepare(a.target)
    else:
        run = (ROOT / a.target) if not Path(a.target).is_absolute() else Path(a.target)
        {"push": lambda: push(run, a.accelerator, a.timeout), "status": lambda: status(run),
         "wait": lambda: wait(run), "fetch": lambda: fetch(run, a.pattern)}[a.cmd]()


if __name__ == "__main__":
    main()
