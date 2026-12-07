"""Sample GPU power/utilisation/memory/clock with nvidia-smi while code runs.

Standard library only, so it can be imported from any virtual environment.

    with GpuMonitor(path_csv) as mon:
        mon.mark("decode_b8_start")
        ...
        mon.mark("decode_b8_end")
    summary = mon.summary("decode_b8_start", "decode_b8_end")  # mean W, J, util...
"""
from __future__ import annotations

import csv
import subprocess
import time
from pathlib import Path

FIELDS = ["timestamp", "index", "power.draw", "utilization.gpu", "utilization.memory",
          "memory.used", "memory.total", "clocks.sm", "clocks.mem", "temperature.gpu"]


class GpuMonitor:
    def __init__(self, csv_path: Path | str, interval_ms: int = 100):
        self.csv_path = Path(csv_path)
        self.interval_ms = interval_ms
        self.marks: list[tuple[str, float]] = []
        self._proc = None
        self._fh = None

    def __enter__(self):
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.csv_path, "w")
        self._fh.write("t_unix," + ",".join(FIELDS) + "\n")
        self._fh.flush()
        # nvidia-smi timestamps have 1 s resolution, so we prefix our own clock
        cmd = (f"nvidia-smi --query-gpu={','.join(FIELDS)} --format=csv,noheader,nounits "
               f"-lms {self.interval_ms} | while IFS= read -r l; do printf '%s,%s\\n' \"$(date +%s.%N)\" \"$l\"; done")
        self._proc = subprocess.Popen(["bash", "-c", cmd], stdout=self._fh, stderr=subprocess.DEVNULL)
        time.sleep(0.5)
        return self

    def mark(self, name: str) -> None:
        self.marks.append((name, time.time()))

    def __exit__(self, *exc):
        time.sleep(0.3)
        if self._proc:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        if self._fh:
            self._fh.close()
        with open(self.csv_path.with_suffix(".marks.csv"), "w") as f:
            f.write("name,t_unix\n")
            for n, t in self.marks:
                f.write(f"{n},{t:.6f}\n")

    def rows(self) -> list[dict]:
        out = []
        with open(self.csv_path) as f:
            for r in csv.DictReader(f, skipinitialspace=True):
                try:
                    out.append({"t": float(r["t_unix"]), "gpu": int(r["index"]),
                                "power_w": float(r["power.draw"]), "util": float(r["utilization.gpu"]),
                                "mem_mib": float(r["memory.used"]), "sm_mhz": float(r["clocks.sm"])})
                except (ValueError, KeyError, TypeError):
                    continue
        return out

    def summary(self, t0: float, t1: float) -> dict:
        """Mean power/util and energy per GPU between two unix times."""
        res = {}
        rows = [r for r in self.rows() if t0 <= r["t"] <= t1]
        for g in sorted({r["gpu"] for r in rows}):
            rr = [r for r in rows if r["gpu"] == g]
            p = [r["power_w"] for r in rr]
            res[f"gpu{g}"] = {
                "samples": len(rr), "power_w_mean": round(sum(p) / len(p), 1), "power_w_max": max(p),
                "util_mean": round(sum(r["util"] for r in rr) / len(rr), 1),
                "mem_mib_max": max(r["mem_mib"] for r in rr),
                "sm_mhz_mean": round(sum(r["sm_mhz"] for r in rr) / len(rr)),
                "energy_j": round(sum(p) / len(p) * (t1 - t0), 1),
            }
        res["energy_j_total"] = round(sum(v["energy_j"] for k, v in res.items() if k.startswith("gpu")), 1)
        return res
