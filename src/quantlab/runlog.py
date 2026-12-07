"""Logging and a small task runner used by every Kaggle step.

Each step writes into an output directory:
  <out>/logs/run.log      full log (also echoed to stdout, i.e. the Kaggle log)
  <out>/status.json       per-task status, timings and error tracebacks
A failing task is recorded and the step continues with the next task unless the
task is marked `required`.
"""
from __future__ import annotations

import json
import logging
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger("quantlab")


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def setup_logging(out: Path) -> None:
    (out / "logs").mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%dT%H:%M:%S")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(out / "logs" / "run.log", encoding="utf-8")):
        h.setFormatter(fmt)
        root.addHandler(h)


def sh(cmd: str, cwd: str | Path | None = None, check: bool = True, log_file: Path | None = None) -> str:
    """Run a shell command, log it and its output; return the output."""
    log.info("$ %s", cmd)
    t = time.time()
    p = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True)
    out = (p.stdout or "") + (p.stderr or "")
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(f"$ {cmd}\n{out}\n[exit {p.returncode}, {time.time() - t:.1f}s]\n")
    else:
        for line in out.splitlines()[-40:]:
            log.info("  %s", line)
    log.info("  [exit %d, %.1fs]", p.returncode, time.time() - t)
    if check and p.returncode != 0:
        raise RuntimeError(f"command failed ({p.returncode}): {cmd}\n{out[-4000:]}")
    return out


class RunAborted(SystemExit):
    """Raised to end a Kaggle session right after a failure (fail-fast), so no quota is
    spent on a run that is already broken. Status and logs are saved first."""


class Runner:
    """Runs named tasks and records status/timing.

    fail_fast=True (default for GPU sessions): the first failed task stops the whole run
    (status.json gets overall="failed" and failed_task). fail_fast=False keeps going and
    only stops on tasks marked required=True (used by the CPU preparation step)."""

    def __init__(self, out: Path, step: str, fail_fast: bool = False):
        self.out = out
        self.fail_fast = fail_fast
        self.status = {"step": step, "started_utc": utcnow(), "fail_fast": fail_fast, "tasks": {}}
        self._save()

    def _save(self) -> None:
        with open(self.out / "status.json", "w", encoding="utf-8") as f:
            json.dump(self.status, f, indent=2, ensure_ascii=False)

    def task(self, name: str, fn, *args, required: bool = False, **kwargs):
        log.info("=== task %s: start", name)
        rec = {"start_utc": utcnow(), "state": "running"}
        self.status["tasks"][name] = rec
        self._save()
        t = time.time()
        try:
            result = fn(*args, **kwargs)
            rec.update(state="ok", result=_summarize(result))
            return result
        except Exception as e:  # noqa: BLE001 - we want to record everything
            rec.update(state="failed", error=repr(e), traceback=traceback.format_exc())
            log.error("=== task %s FAILED: %r", name, e)
            if required or self.fail_fast:
                self.abort(name)
            return None
        finally:
            rec.update(end_utc=utcnow(), seconds=round(time.time() - t, 1))
            self._save()
            log.info("=== task %s: %s (%.1fs)", name, rec["state"], rec["seconds"])

    def abort(self, failed_task: str) -> None:
        self.status.update(overall="failed", failed_task=failed_task, finished_utc=utcnow())
        self._save()
        log.error("=== run aborted after failed task %s (fail-fast)", failed_task)
        raise RunAborted(1)

    def finish(self) -> None:
        self.status["finished_utc"] = utcnow()
        states = [t["state"] for t in self.status["tasks"].values()]
        self.status["overall"] = "ok" if all(s in ("ok", "confirmed") for s in states) else "partial"
        self._save()


def _summarize(x):
    """Keep JSON-able results; describe anything else briefly (never dump big objects)."""
    if _jsonable(x):
        return x
    if isinstance(x, dict):
        return {str(k): (_summarize(v) if _jsonable(v) else f"<{type(v).__name__} len={len(v) if hasattr(v, '__len__') else '?'}>")
                for k, v in x.items()}
    text = repr(x)
    return text if len(text) <= 300 else text[:300] + f"... <{type(x).__name__}, truncated>"


def _jsonable(x) -> bool:
    try:
        json.dumps(x)
        return True
    except TypeError:
        return False
