"""AWQ probe (quant venv): AWQ W4A16 asymmetric on a small Granite model.

Validates the llm-compressor pipeline on T4 and measures time/memory so the full
8B run can be estimated. Uses the frozen calibration set (first N samples,
truncated to --seq-len tokens).

Usage: python -m quantlab.probes.awq_probe --model PATH --save DIR --out DIR [--n 32 --seq-len 512]
"""
from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[3]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--save", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--no-patch", action="store_true", help="run without the FP32 loss fix")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    import llmcompressor  # noqa: PLC0415
    import compressed_tensors  # noqa: PLC0415
    import transformers  # noqa: PLC0415
    from datasets import Dataset  # noqa: PLC0415
    from llmcompressor import oneshot  # noqa: PLC0415
    from llmcompressor.modifiers.quantization import QuantizationModifier  # noqa: PLC0415
    from llmcompressor.modifiers.transform.awq import AWQModifier  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    from quantlab import awq_patches  # noqa: PLC0415

    res = {"versions": {"llmcompressor": llmcompressor.__version__,
                        "compressed_tensors": compressed_tensors.__version__,
                        "transformers": transformers.__version__, "torch": torch.__version__},
           "n_samples": a.n, "seq_len": a.seq_len, "dtype": a.dtype}
    res["patch"] = awq_patches.apply() if not a.no_patch else None
    rows = [json.loads(l) for l in open(REPO / "data" / "calibration" / "calibration.jsonl")]
    step = max(1, len(rows) // a.n)
    picked = rows[::step][:a.n]                       # spread over all sources
    ids = [r["input_ids"][:a.seq_len] for r in picked]
    ds = Dataset.from_dict({"input_ids": ids, "attention_mask": [[1] * len(x) for x in ids]})
    res["calibration_tokens"] = sum(len(x) for x in ids)
    res["calibration_sources"] = sorted({r["source"] for r in picked})

    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=getattr(torch, a.dtype))
    tok = AutoTokenizer.from_pretrained(a.model)
    res["load_s"] = round(time.time() - t0, 1)
    print("QL_STAGE loaded", res["load_s"], flush=True)
    recipe = [AWQModifier(duo_scaling=True),
              QuantizationModifier(ignore=["lm_head"], scheme="W4A16_ASYM", targets=["Linear"])]
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    try:
        oneshot(model=model, dataset=ds, recipe=recipe, max_seq_length=a.seq_len,
                num_calibration_samples=a.n, shuffle_calibration_samples=False)
    finally:
        res["loss_stats"] = dict(awq_patches.STATS)
        with open(out / "awq_probe.json", "w") as f:
            json.dump(res, f, indent=2, default=str)
    res["oneshot_s"] = round(time.time() - t0, 1)
    res["vram_peak_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
    res["cpu_ram_peak_mib"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    t0 = time.time()
    model.save_pretrained(a.save, save_compressed=True)
    tok.save_pretrained(a.save)
    res["save_s"] = round(time.time() - t0, 1)
    res["saved_bytes"] = sum(p.stat().st_size for p in Path(a.save).rglob("*") if p.is_file())
    cfg = json.loads((Path(a.save) / "config.json").read_text())
    res["quantization_config"] = cfg.get("quantization_config")
    with open(out / "awq_probe.json", "w") as f:
        json.dump(res, f, indent=2, default=str)
    print(json.dumps({k: res[k] for k in ("oneshot_s", "vram_peak_mib", "saved_bytes")}))


if __name__ == "__main__":
    main()
