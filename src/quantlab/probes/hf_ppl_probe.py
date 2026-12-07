"""HF transformers FP16 perplexity probe on a few WikiText-2 windows (quant venv).

Measures: load time, VRAM per GPU, seconds per 2048-token window, NaN/inf checks,
NLL/PPL on the probed windows, and how fast full FP16 logits can be written to and
read back from local disk (needed to decide how KL divergence is computed).

Usage: python -m quantlab.probes.hf_ppl_probe --model PATH --out DIR [--windows 4]
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="bf16")
    ap.add_argument("--windows", type=int, default=4)
    ap.add_argument("--logits-dir", default="/tmp/ref_logits_probe")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    from transformers import AutoModelForCausalLM  # noqa: PLC0415
    import transformers  # noqa: PLC0415

    res = {"versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                        "cuda": torch.version.cuda}, "gpus": [torch.cuda.get_device_name(i)
                                                               for i in range(torch.cuda.device_count())]}
    toks = np.load(REPO / "data" / "wikitext" / "wikitext2_test_tokens.npy").astype(np.int64)
    W = 2048
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16, device_map="auto",
                                                 max_memory={0: "14GiB", 1: "14GiB", "cpu": "24GiB"})
    model.eval()
    torch.cuda.synchronize()
    res["load_s"] = round(time.time() - t0, 1)
    print("QL_STAGE loaded", res["load_s"], flush=True)
    res["device_map_summary"] = {str(v): sum(1 for x in model.hf_device_map.values() if x == v)
                                 for v in set(model.hf_device_map.values())}
    res["vram_after_load_mib"] = {f"gpu{i}": round(torch.cuda.memory_allocated(i) / 2**20)
                                  for i in range(torch.cuda.device_count())}
    for i in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(i)

    # FP16 range check (T4 has no BF16): max |value| per decoder layer output and per MLP
    # output; FP16 overflows above 65,504.
    act_max: dict[str, float] = {}
    nonfinite_act: dict[str, int] = {}

    def hook(name):
        def f(_m, _inp, out):
            t = out[0] if isinstance(out, tuple) else out
            fin = torch.isfinite(t)
            nonfinite_act[name] = nonfinite_act.get(name, 0) + int((~fin).sum())
            act_max[name] = max(act_max.get(name, 0.0), float(t.abs().masked_fill(~fin, 0).max()))
        return f

    hooks = []
    for i, layer in enumerate(model.model.layers):
        hooks.append(layer.register_forward_hook(hook(f"layer{i:02d}.out")))
        hooks.append(layer.mlp.register_forward_hook(hook(f"layer{i:02d}.mlp")))

    ld = Path(a.logits_dir)
    shutil.rmtree(ld, ignore_errors=True)
    ld.mkdir(parents=True)
    nll_sum, n_scored, per_window, nonfinite = 0.0, 0, [], 0
    write_s = 0.0
    with torch.inference_mode():
        for k in range(a.windows):
            ids = torch.from_numpy(toks[k * W:(k + 1) * W]).unsqueeze(0).to("cuda:0")
            torch.cuda.synchronize()
            t = time.time()
            logits = model(ids, use_cache=False).logits[0]          # [W, V] fp16
            torch.cuda.synchronize()
            t_fwd = time.time() - t
            nonfinite += int((~torch.isfinite(logits)).sum().item())
            lp = torch.log_softmax(logits[:-1].float(), dim=-1)
            tgt = ids[0, 1:].to(lp.device)
            nll = -lp.gather(1, tgt[:, None]).squeeze(1)
            nll_sum += float(nll.sum())
            n_scored += nll.numel()
            t = time.time()
            arr = logits[:-1].to("cpu").numpy()                      # fp16 [W-1, V]
            np.save(ld / f"w{k:03d}.npy", arr)
            write_s += time.time() - t
            per_window.append({"window": k, "forward_s": round(t_fwd, 3), "nll_mean": round(float(nll.mean()), 4),
                               "max_abs_logit": round(float(logits.abs().max()), 2)})
            del logits, lp
    for h in hooks:
        h.remove()
    t = time.time()
    for k in range(a.windows):
        _ = np.load(ld / f"w{k:03d}.npy")
    read_s = time.time() - t
    bytes_written = sum(p.stat().st_size for p in ld.iterdir())
    du = shutil.disk_usage("/tmp")
    fwd = [w["forward_s"] for w in per_window[1:]] or [per_window[0]["forward_s"]]
    res.update({
        "windows": per_window, "nonfinite_logits": nonfinite, "scored_tokens": n_scored,
        "ppl_probe": round(math.exp(nll_sum / n_scored), 4),
        "forward_s_per_window_steady": round(sum(fwd) / len(fwd), 3),
        "tokens_per_s_forward": round(W / (sum(fwd) / len(fwd)), 1),
        "vram_peak_mib": {f"gpu{i}": round(torch.cuda.max_memory_allocated(i) / 2**20)
                          for i in range(torch.cuda.device_count())},
        "logits_bytes_per_window": bytes_written // a.windows,
        "logits_write_mb_s": round(bytes_written / 2**20 / max(write_s, 1e-6), 1),
        "logits_read_mb_s": round(bytes_written / 2**20 / max(read_s, 1e-6), 1),
        "disk_tmp_free_gb": round(du.free / 1e9, 1), "disk_tmp_total_gb": round(du.total / 1e9, 1),
        "estimate_full_reference_logits_gb": round(bytes_written / a.windows * 141 / 1e9, 1),
        "fp16_max": 65504.0,
        "activation_abs_max": {k: round(v, 2) for k, v in sorted(act_max.items())},
        "activation_nonfinite": {k: v for k, v in sorted(nonfinite_act.items()) if v},
        "activation_abs_max_overall": round(max(act_max.values()), 2) if act_max else None,
    })
    shutil.rmtree(ld, ignore_errors=True)
    with open(out / f"{a.name}_hf_ppl_probe.json", "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps({k: res[k] for k in ("load_s", "ppl_probe", "tokens_per_s_forward", "nonfinite_logits",
                                          "disk_tmp_free_gb", "logits_write_mb_s")}))
    if nonfinite or not math.isfinite(res["ppl_probe"]):
        # FP16 overflow makes perplexity/KLD meaningless: stop (results above are saved)
        print("QL_FATAL non-finite logits:", nonfinite, flush=True)
        raise SystemExit(3)


if __name__ == "__main__":
    main()
