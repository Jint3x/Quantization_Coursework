"""AWQ W4A16 (group 128, asymmetric) of the 8B model with llm-compressor 0.15.0 (quant venv).

Step 5a. Same recipe as the pilot probe (`quantlab.probes.awq_probe`, verified on the 3B), with
the full calibration set (D24: 256 samples x <=1024 tokens = 161,606 tokens) and these additions:

* Memory placement for the 8B on 2x T4 (15 GiB each) and 32 GB CPU RAM. Calibration data for
  one decoder layer, all 256 samples, FP16:
      hidden states   256 x 1024 x 4096  x 2 B = 2.0 GiB  (inputs of self_attn, o_proj, mlp)
      MLP activations 256 x 1024 x 12800 x 2 B = 6.25 GiB (input of down_proj)
  AWQ caches the inputs of all four parent modules of a layer at once (~12.3 GiB). Default
  placement (on the execution GPU cuda:0) would not fit next to the layer, the reference and the
  candidate outputs (~4 GiB), so the AWQ cache goes to the second GPU (`--awq-offload cuda:1`).
  The activations passed between layers (2 GiB) stay in CPU RAM (`--seq-offload cpu`), next to the
  FP16 model (16.4 GiB). The 3B pilot had used 1.3 GiB of VRAM with 13,034 tokens.
* D21 fix (`quantlab.awq_patches.apply`) plus instrumentation: one line per decoder layer
  (`QL_STAGE awq_subgraph i/N`, seconds, RAM, VRAM) appended to <out>/awq_layers.jsonl as it
  happens, and AWQ's own per-mapping errors (initial vs best grid-search MSE).
* Projection: after a few layers the total time is projected and printed. No time limit by
  default (owner, 2026-12-08: a stopped run loses all work); --max-hours > 0 would re-enable one.
* RAM/VRAM sampled every 15 s to <out>/awq_memory.csv (quantization cost, D20).

Usage: python -m quantlab.jobs.awq_quantize --model DIR --save DIR --out DIR
       [--n 256 --seq-len 1024 --awq-offload cuda:1 --seq-offload cpu --max-hours 0]
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import threading
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[3]


def rss_gib() -> float:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 2**20
    return -1.0


def mem_available_gib() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 2**20
    return -1.0


def reset_vram_peaks() -> None:
    """Start the peak-VRAM counters at calibration start. A device that has not been used yet
    has no allocator state and torch raises "Invalid device argument" (run 05a_2 failed on this
    for cuda:1), so a tiny tensor is created on each device first; diagnostics never stop the job."""
    if not torch.cuda.is_available():
        return
    for i in range(torch.cuda.device_count()):
        try:
            torch.zeros(1, device=f"cuda:{i}")
            torch.cuda.reset_peak_memory_stats(i)
        except Exception as e:  # noqa: BLE001
            print(f"QL_WARN reset_peak_memory_stats(cuda:{i}) failed: {e!r}", flush=True)


def vram() -> dict:
    if not torch.cuda.is_available():
        return {}
    try:
        return _vram()
    except Exception as e:  # noqa: BLE001 - diagnostics must never stop the job
        return {"error": repr(e)}


def _vram() -> dict:
    return {f"cuda{i}": {"alloc_gib": round(torch.cuda.memory_allocated(i) / 2**30, 2),
                         "reserved_gib": round(torch.cuda.memory_reserved(i) / 2**30, 2),
                         "peak_gib": round(torch.cuda.max_memory_allocated(i) / 2**30, 2)}
            for i in range(torch.cuda.device_count())}


class MemoryMonitor(threading.Thread):
    """Samples process RSS, available RAM and torch VRAM to a CSV; keeps the maxima."""

    def __init__(self, path: Path, every: float = 15.0):
        super().__init__(daemon=True)
        self.path, self.every, self.t0 = path, every, time.time()
        self.max_rss = 0.0
        self.min_avail = 1e9
        self._stop = threading.Event()

    def run(self) -> None:
        n = torch.cuda.device_count() if torch.cuda.is_available() else 0
        with open(self.path, "w") as f:
            f.write("t_s,rss_gib,mem_available_gib," + ",".join(
                f"cuda{i}_alloc_gib,cuda{i}_reserved_gib" for i in range(n)) + "\n")
            while not self._stop.is_set():
                r, a = rss_gib(), mem_available_gib()
                self.max_rss, self.min_avail = max(self.max_rss, r), min(self.min_avail, a)
                cols = [f"{time.time() - self.t0:.0f}", f"{r:.2f}", f"{a:.2f}"]
                for i in range(n):
                    cols += [f"{torch.cuda.memory_allocated(i) / 2**30:.2f}",
                             f"{torch.cuda.memory_reserved(i) / 2**30:.2f}"]
                f.write(",".join(cols) + "\n")
                f.flush()
                self._stop.wait(self.every)

    def stop(self) -> None:
        self._stop.set()


def instrument(out: Path, n_subgraphs: int, warmup: int, max_hours: float, stats: dict) -> None:
    """Wrap AWQModifier hooks: one timing/memory line per sequential subgraph, a projected-time
    guard, and a copy of the per-mapping error metrics (llm-compressor clears them at finalize).

    The sequential pipeline calls `_apply_smoothing` once per subgraph: subgraph 1 holds only the
    embeddings (no AWQ mapping), then one per decoder layer, so n_subgraphs = layers + 1 (seen in
    the local CPU test). Subgraph 2 also carries the cache set-up, so the projection uses the mean
    time of subgraphs 3..warmup."""
    from llmcompressor.modifiers.transform.awq import base  # noqa: PLC0415

    layers_f = out / "awq_layers.jsonl"
    ends: list[float] = []
    orig_smooth = base.AWQModifier._apply_smoothing
    orig_log = base.AWQModifier._log_error_metrics

    def _apply_smoothing(self, model):
        t0 = time.time()
        orig_smooth(self, model)
        now = time.time()
        try:
            _record(t0, now)
        except SystemExit:
            raise
        except Exception as e:  # noqa: BLE001 - diagnostics must never stop the calibration
            print(f"QL_WARN progress record failed: {e!r}", flush=True)

    def _record(t0: float, now: float) -> None:
        prev = ends[-1] if ends else stats["calibration_start"]
        ends.append(now)
        i = len(ends)
        rec = {"subgraph": i, "of": n_subgraphs, "smoothing_s": round(now - t0, 1),
               "subgraph_s": round(now - prev, 1), "elapsed_s": round(now - stats["calibration_start"], 1),
               "rss_gib": round(rss_gib(), 2), "mem_available_gib": round(mem_available_gib(), 2), "vram": vram(),
               "loss_calls_so_far": stats["patch"].get("calls"),
               "nonfinite_ref_so_far": stats["patch"].get("nonfinite_reference_values")}
        with open(layers_f, "a") as f:
            f.write(json.dumps(rec) + "\n")
        el = now - stats["calibration_start"]
        done = i - 1                         # subgraph 1 = embeddings, then one per decoder layer
        eta = (now - ends[1]) / (i - 2) * (n_subgraphs - i) if i > 2 else None
        g = rec["vram"]
        print(f"QL_STAGE awq_subgraph {i}/{n_subgraphs} | decoder layer {done}/{n_subgraphs - 1} done "
              f"in {rec['subgraph_s']:.0f} s | elapsed {el / 3600:.2f} h"
              + (f" | est. remaining {eta / 3600:.2f} h" if eta is not None else "")
              + f" | RAM {rec['rss_gib']} GiB (free {rec['mem_available_gib']})"
              + "".join(f" | {d} {v['alloc_gib']}/{v['peak_gib']} GiB" for d, v in g.items() if isinstance(v, dict)),
              flush=True)
        if i == warmup:
            per = (now - ends[1]) / (i - 2)
            proj = (now - stats["calibration_start"]) + per * (n_subgraphs - i)
            stats["projection"] = {"after_subgraphs": i, "per_layer_s": round(per, 1),
                                   "projected_total_s": round(proj)}
            print(f"QL_STAGE projection {json.dumps(stats['projection'])}", flush=True)
            if max_hours and proj > max_hours * 3600:
                print(f"QL_FATAL projected AWQ time {proj / 3600:.2f} h > limit {max_hours} h", flush=True)
                raise SystemExit(3)

    def _log_error_metrics(self):
        stats["error_metrics"] = [dict(m) for m in self._error_metrics]
        return orig_log(self)

    base.AWQModifier._apply_smoothing = _apply_smoothing
    base.AWQModifier._log_error_metrics = _log_error_metrics


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--save", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--awq-offload", default="cuda:1", help="device of AWQ's per-layer input cache")
    ap.add_argument("--seq-offload", default="cpu", help="device of the activations between layers")
    ap.add_argument("--max-hours", type=float, default=0.0,
                    help="stop if the projected AWQ time is longer (0 = never; owner decision 2026-12-08: no limit)")
    ap.add_argument("--warmup", type=int, default=5, help="subgraph after which the total is projected (>=3)")
    return ap


def main() -> None:
    a = parser().parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t_job = time.time()

    import compressed_tensors  # noqa: PLC0415
    import llmcompressor  # noqa: PLC0415
    import transformers  # noqa: PLC0415
    from datasets import Dataset  # noqa: PLC0415
    from llmcompressor import oneshot  # noqa: PLC0415
    from llmcompressor.modifiers.quantization import QuantizationModifier  # noqa: PLC0415
    from llmcompressor.modifiers.transform.awq import AWQModifier  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    from quantlab import awq_patches  # noqa: PLC0415

    res: dict = {"versions": {"llmcompressor": llmcompressor.__version__,
                              "compressed_tensors": compressed_tensors.__version__,
                              "transformers": transformers.__version__, "torch": torch.__version__},
                 "args": vars(a)}
    res["patch"] = awq_patches.apply()
    if not torch.cuda.is_available():   # local CPU test only: no pinned memory without CUDA
        from llmcompressor.pipelines.cache import IntermediatesCache  # noqa: PLC0415

        IntermediatesCache._pin_intermediate = classmethod(lambda cls, iv: None)
    rows = [json.loads(l) for l in open(REPO / "data" / "calibration" / "calibration.jsonl")]
    step = max(1, len(rows) // a.n)
    picked = rows[::step][:a.n]          # n=256 -> all rows, in file order
    ids = [r["input_ids"][:a.seq_len] for r in picked]
    ds = Dataset.from_dict({"input_ids": ids, "attention_mask": [[1] * len(x) for x in ids]})
    res["calibration"] = {"samples": len(ids), "tokens": sum(len(x) for x in ids),
                          "sources": {s: sum(r["source"] == s for r in picked) for s in sorted({r["source"] for r in picked})}}

    mon = MemoryMonitor(out / "awq_memory.csv")
    mon.start()
    stats = {"patch": awq_patches.STATS}

    def dump() -> None:
        res.update(loss_stats=dict(awq_patches.STATS), error_metrics=stats.get("error_metrics"),
                   projection=stats.get("projection"), max_rss_gib=round(mon.max_rss, 2),
                   min_mem_available_gib=round(mon.min_avail, 2), vram=vram(),
                   ru_maxrss_gib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2),
                   job_s=round(time.time() - t_job, 1))
        with open(out / "awq_quantize.json", "w") as f:
            json.dump(res, f, indent=2, default=str)

    try:
        t0 = time.time()
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=getattr(torch, a.dtype))
        tok = AutoTokenizer.from_pretrained(a.model)
        res["load_s"] = round(time.time() - t0, 1)
        res["rss_after_load_gib"] = round(rss_gib(), 2)
        n_layers = model.config.num_hidden_layers
        res["n_layers"] = n_layers
        print("QL_STAGE loaded", res["load_s"], f"rss={res['rss_after_load_gib']}GiB", flush=True)
        instrument(out, n_layers + 1, max(a.warmup, 3), a.max_hours, stats)

        awq_offload = None if a.awq_offload == "none" else torch.device(a.awq_offload)
        recipe = [AWQModifier(duo_scaling=True, offload_device=awq_offload),
                  QuantizationModifier(ignore=["lm_head"], scheme="W4A16_ASYM", targets=["Linear"])]
        res["recipe"] = [repr(m) for m in recipe]
        reset_vram_peaks()
        stats["calibration_start"] = time.time()
        oneshot(model=model, dataset=ds, recipe=recipe, max_seq_length=a.seq_len,
                num_calibration_samples=a.n, shuffle_calibration_samples=False,
                sequential_offload_device=a.seq_offload)
        res["oneshot_s"] = round(time.time() - stats["calibration_start"], 1)
        res["vram_peak_gib"] = {k: v["peak_gib"] for k, v in vram().items() if isinstance(v, dict)}
        print("QL_STAGE oneshot_done", res["oneshot_s"], flush=True)

        t0 = time.time()
        model.save_pretrained(a.save, save_compressed=True)
        tok.save_pretrained(a.save)
        res["save_s"] = round(time.time() - t0, 1)
        res["saved_bytes"] = sum(p.stat().st_size for p in Path(a.save).rglob("*") if p.is_file())
        cfg = json.loads((Path(a.save) / "config.json").read_text())
        res["quantization_config"] = cfg.get("quantization_config")
        res["saved_dtype"] = cfg.get("torch_dtype") or cfg.get("dtype")
        print("QL_STAGE saved", res["save_s"], res["saved_bytes"], flush=True)
    except BaseException as e:
        res["error"] = repr(e)
        raise
    finally:
        mon.stop()
        dump()
    print(json.dumps({k: res.get(k) for k in ("load_s", "oneshot_s", "save_s", "saved_bytes", "max_rss_gib",
                                               "vram_peak_gib")}), flush=True)
    os._exit(0)   # skip slow interpreter teardown of a 17 GB model


if __name__ == "__main__":
    main()
