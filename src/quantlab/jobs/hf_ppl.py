"""Perplexity and exact KL divergence in HF transformers (quant venv), Step 6c.

WikiText-2 test (data/wikitext/wikitext2_test_tokens.npy, config/experiment.yaml -> evaluation):
non-overlapping windows of 2048 tokens (141, the last partial window dropped), no BOS; in every
window all tokens after the first are scored (2047 per window). FP16 compute (T4: no BF16).

--mode reference  (the BF16 original as FP16): PPL, and the FP16 logits of every scored position
                  saved to --ref-dir (one .npy per window, 2047 x 100352 fp16 = 411 MB, 58 GB in
                  all; D23). The logits are what the model outputs in FP16, so nothing is lost.
                  --self-check N recomputes the first N windows and compares them with the saved
                  file (KL should be ~0: shows the forward pass is deterministic).
--mode compare    (the AWQ model): PPL, and per token the exact KL divergence over the full vocabulary
                  KL(P_ref || P_q) = sum_v p_ref(v) (log p_ref(v) - log p_q(v)), top-1 agreement,
                  p(correct token) under both models.
Both modes write <name>_hf_ppl.json (summary) and <name>_hf_tokens.parquet (one row per scored token).

Models are split over the two T4s by an explicit, balanced device map (embeddings + first half of
the layers on GPU 0, the rest + norm + lm_head on GPU 1). An explicit map is needed for the AWQ
model: compressed-tensors keeps its weights packed (5.8 GB) at load and decompresses every layer to
FP16 at the first forward pass (CPU test 2026-12-08), so a map planned from the packed size would
put everything on one GPU and run out of memory there.

Usage: python -m quantlab.jobs.hf_ppl --model DIR --name bf16|awq --out DIR --ref-dir DIR
       --mode reference|compare [--windows N] [--self-check N] [--device-map two_gpus|cpu]
"""
from __future__ import annotations

import argparse
import json
import math
import time
import traceback
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
WINDOW = 2048
CHUNK = 512                          # rows per KL computation (bounds GPU memory)
POS_BINS = (1, 64, 256, 512, 1024, 1536, 2048)


def device_map(model_dir: str, kind: str) -> dict | str:
    if kind == "cpu":
        return {"": "cpu"}
    cfg = json.loads((Path(model_dir) / "config.json").read_text())
    n = cfg["num_hidden_layers"]
    half = n // 2
    m = {"model.embed_tokens": 0, "model.rotary_emb": 0}
    m.update({f"model.layers.{i}": 0 if i < half else 1 for i in range(n)})
    m.update({"model.norm": 1, "lm_head": 1})
    return m


def load(model_dir: str, kind: str):
    import torch  # noqa: PLC0415
    from transformers import AutoModelForCausalLM  # noqa: PLC0415

    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float16, device_map=device_map(model_dir, kind))
    model.eval()
    return model


def windows(n: int | None) -> np.ndarray:
    toks = np.load(REPO / "data" / "wikitext" / "wikitext2_test_tokens.npy").astype(np.int64)
    w = toks[: len(toks) // WINDOW * WINDOW].reshape(-1, WINDOW)
    return w[:n] if n else w


def forward_logits(model, ids_np: np.ndarray):
    """FP16 logits of positions 0..W-2 (predicting tokens 1..W-1), on the lm_head's device."""
    import torch  # noqa: PLC0415

    dev = model.get_input_embeddings().weight.device
    ids = torch.from_numpy(ids_np).unsqueeze(0).to(dev)
    with torch.inference_mode():
        return model(ids, use_cache=False).logits[0, :-1]


def token_stats(logits, targets, ref=None) -> dict:
    """Per-token statistics, computed in float32 in chunks. `ref`: reference FP16 logits (same shape)."""
    import torch  # noqa: PLC0415

    out: dict[str, list] = {k: [] for k in ("nll", "top1", "kld", "top1_match", "p_correct_ref", "nll_ref")}
    for s in range(0, logits.shape[0], CHUNK):
        lq = torch.log_softmax(logits[s:s + CHUNK].float(), dim=-1)
        t = targets[s:s + CHUNK].to(lq.device)
        nll = -lq.gather(1, t[:, None]).squeeze(1)
        out["nll"].append(nll)
        top_q = lq.argmax(-1)
        out["top1"].append(top_q)
        if ref is not None:
            lp = torch.log_softmax(ref[s:s + CHUNK].to(lq.device).float(), dim=-1)
            out["kld"].append((lp.exp() * (lp - lq)).sum(-1))
            out["top1_match"].append(lp.argmax(-1) == top_q)
            nll_ref = -lp.gather(1, t[:, None]).squeeze(1)
            out["nll_ref"].append(nll_ref)
            out["p_correct_ref"].append(torch.exp(-nll_ref))
            del lp
        del lq
    return {k: torch.cat(v).cpu().numpy() for k, v in out.items() if v}


def quantiles(x: np.ndarray) -> dict:
    q = np.quantile(x, [0.5, 0.9, 0.99, 0.999])
    return {"mean": float(x.mean()), "median": float(q[0]), "p90": float(q[1]), "p99": float(q[2]),
            "p99.9": float(q[3]), "max": float(x.max())}


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref-dir", required=True)
    ap.add_argument("--mode", required=True, choices=("reference", "compare"))
    ap.add_argument("--windows", type=int, help="first N windows only (local tests)")
    ap.add_argument("--self-check", type=int, default=0)
    ap.add_argument("--device-map", default="two_gpus", choices=("two_gpus", "cpu"))
    return ap


def main() -> None:
    a = parser().parse_args()
    import torch  # noqa: PLC0415
    import transformers  # noqa: PLC0415

    out, ref_dir = Path(a.out), Path(a.ref_dir)
    out.mkdir(parents=True, exist_ok=True)
    res: dict = {"model": a.model, "name": a.name, "mode": a.mode, "window": WINDOW,
                 "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}
    try:
        import compressed_tensors  # noqa: PLC0415

        res["versions"]["compressed_tensors"] = compressed_tensors.__version__
    except ImportError:
        pass
    cuda = torch.cuda.is_available() and a.device_map != "cpu"
    try:
        W = windows(a.windows)
        res["n_windows"] = len(W)
        t0 = time.time()
        model = load(a.model, a.device_map)
        res["load_s"] = round(time.time() - t0, 1)
        res["layer_types"] = sorted({type(m).__name__ for m in model.model.layers[0].modules()})
        print("QL_STAGE loaded", res["load_s"], flush=True)
        if a.mode == "reference":
            ref_dir.mkdir(parents=True, exist_ok=True)
        cols: dict[str, list] = {}
        t_fwd = t_io = 0.0
        nonfinite = 0
        t_start = time.time()
        for k, w in enumerate(W):
            t = time.time()
            logits = forward_logits(model, w)
            if cuda:
                torch.cuda.synchronize()
            t_fwd += time.time() - t
            nonfinite += int((~torch.isfinite(logits)).sum())
            targets = torch.from_numpy(w[1:])
            t = time.time()
            if a.mode == "reference":
                np.save(ref_dir / f"w{k:03d}.npy", logits.cpu().numpy())
                ref = None
            else:
                ref = torch.from_numpy(np.load(ref_dir / f"w{k:03d}.npy"))
            t_io += time.time() - t
            st = token_stats(logits, targets, ref)
            st.update(window=np.full(len(targets), k, np.int16), pos=np.arange(1, WINDOW, dtype=np.int16),
                      target=w[1:].astype(np.int32))
            for c, v in st.items():
                cols.setdefault(c, []).append(v)
            if k == 0 or (k + 1) % 10 == 0 or k + 1 == len(W):
                nll_so_far = np.concatenate(cols["nll"])
                print(f"QL_STAGE window {k + 1}/{len(W)} | running PPL {math.exp(nll_so_far.mean()):.4f}"
                      + (f" | KLD mean {np.concatenate(cols['kld']).mean():.5f}" if ref is not None else "")
                      + f" | {time.time() - t_start:.0f} s", flush=True)
            del logits, ref
        res["nonfinite_logits"] = nonfinite
        res["forward_s"], res["io_s"] = round(t_fwd, 1), round(t_io, 1)
        tab = {c: np.concatenate(v) for c, v in cols.items()}
        nll = tab["nll"]
        res["scored_tokens"] = int(len(nll))
        res["nll_mean"] = float(nll.mean())
        res["ppl"] = math.exp(nll.mean())
        per_w = nll.reshape(len(W), -1).mean(1)
        res["ppl_per_window"] = [round(math.exp(x), 4) for x in per_w]
        # standard error of the PPL from the spread of the per-window mean NLL
        res["ppl_se_windows"] = res["ppl"] * float(per_w.std(ddof=1) / math.sqrt(len(per_w))) if len(per_w) > 1 else None
        res["top1_accuracy"] = float((tab["top1"] == tab["target"]).mean())
        if a.mode == "compare":
            res["ppl_ref"] = math.exp(tab["nll_ref"].mean())
            res["ppl_ratio"] = res["ppl"] / res["ppl_ref"]
            res["kld"] = quantiles(tab["kld"])
            res["top1_agreement"] = float(tab["top1_match"].mean())
            res["delta_p_correct"] = quantiles(np.exp(-nll) - tab["p_correct_ref"])
            res["kld_by_position"] = {f"{lo}-{hi - 1}": float(tab["kld"][(tab["pos"] >= lo) & (tab["pos"] < hi)].mean())
                                      for lo, hi in zip(POS_BINS, POS_BINS[1:])}
            res["kld_negative_min"] = float(tab["kld"].min())       # tiny negatives = float rounding only
        if a.mode == "reference" and a.self_check:
            chk = []
            for k in range(min(a.self_check, len(W))):
                st = token_stats(forward_logits(model, W[k]), torch.from_numpy(W[k][1:]),
                                 torch.from_numpy(np.load(ref_dir / f"w{k:03d}.npy")))
                chk.append({"window": k, "kld_max": float(st["kld"].max()), "top1_agreement": float(st["top1_match"].mean())})
            res["self_check"] = chk
        if cuda:
            res["vram_peak_mib"] = {f"gpu{i}": round(torch.cuda.max_memory_allocated(i) / 2**20)
                                    for i in range(torch.cuda.device_count())}
        if a.mode == "reference":
            res["ref_bytes"] = sum(p.stat().st_size for p in ref_dir.glob("w*.npy"))
        import pyarrow as pa  # noqa: PLC0415
        import pyarrow.parquet as pq  # noqa: PLC0415

        keep = {"window": tab["window"], "pos": tab["pos"], "target": tab["target"], "nll": tab["nll"].astype(np.float32),
                "top1": tab["top1"].astype(np.int32)}
        if a.mode == "compare":
            keep.update(kld=tab["kld"].astype(np.float32), top1_match=tab["top1_match"],
                        p_correct_ref=tab["p_correct_ref"].astype(np.float32),
                        p_correct_q=np.exp(-tab["nll"]).astype(np.float32), nll_ref=tab["nll_ref"].astype(np.float32))
        pq.write_table(pa.table(keep), out / f"{a.name}_hf_tokens.parquet", compression="zstd")
        print(f"QL_STAGE done: PPL {res['ppl']:.4f}" + (f", KLD mean {res['kld']['mean']:.5f}, ratio "
                                                        f"{res['ppl_ratio']:.4f}" if a.mode == "compare" else ""),
              flush=True)
        if nonfinite or not math.isfinite(res["ppl"]):
            raise RuntimeError(f"non-finite logits: {nonfinite}")
    except BaseException:
        res["error"] = traceback.format_exc()
        print("QL_FATAL hf ppl failed\n" + res["error"][-3000:], flush=True)
        raise
    finally:
        with open(out / f"{a.name}_hf_ppl.json", "w") as f:
            json.dump(res, f, indent=2, default=str)


if __name__ == "__main__":
    main()
