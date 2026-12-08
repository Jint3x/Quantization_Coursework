"""CPU check of `quantlab.jobs.hf_ppl` before Step 6c runs it on Kaggle (2026-12-08).

Uses the tiny random Granite of the Step 5 CPU tests (3 layers, the real 100,352-token vocabulary)
and its AWQ W4A16 asym g128 version made by our AWQ job (compressed-tensors pack-quantized, the
same format as the 8B). Runs in the quant venv (transformers + compressed-tensors + accelerate, as
on Kaggle), the job as a subprocess with the first 3 windows; the AWQ goes through the path used on
Kaggle since run 3 (decompressed on the CPU, split by hand with input-moving hooks; --device-map cpu2
puts both halves on the CPU), the independent check below loads it the default way:
  1. reference mode writes 3 logit files, PPL finite, self-check KL ~ 0;
  2. compare mode: PPL / ratio / KL statistics consistent with its own per-token parquet;
  3. independent recomputation in this process (both models, window 1, float64 numpy) of NLL,
     KL(P_ref || P_q) and top-1 agreement equals the job's per-token values;
     Tolerance 1e-5 for the KL: the job sums 100,352 terms in float32, so its rounding error is
     ~1e-6 absolute (visible here only because the tiny random model's KL is ~4e-8; the 8B's
     per-token KL is 1e-3..1, measured 2026-12-08: max diff 2.0e-6, smallest value -2.0e-6);
  5. the AWQ as loaded by the job can be moved to other devices ('meta' stands in for the GPUs);
  4. `token_stats` on synthetic, strongly peaked logits gives KL in the right direction
     (KL(P||Q), not KL(Q||P); the tiny random model's KL is too small to tell them apart).
Usage: python tests/test_hf_ppl_cpu.py --orig <tiny dir> --awq <tiny AWQ dir> --out DIR
Exit 0 = all checks pass.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))


def lsm(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    m = x.max(-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", required=True)
    ap.add_argument("--awq", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    ref = out / "ref"
    out.mkdir(parents=True, exist_ok=True)
    envv = dict(os.environ, PYTHONPATH=str(REPO / "src"))
    rep: dict = {}
    for name, model, mode in (("bf16", a.orig, "reference"), ("awq", a.awq, "compare")):
        cmd = [sys.executable, "-m", "quantlab.jobs.hf_ppl", "--model", model, "--name", name, "--out", str(out),
               "--ref-dir", str(ref), "--mode", mode, "--windows", "3",
               # AWQ: the Kaggle path (decompress on CPU, hand split + input-moving hooks), both halves on CPU
               "--device-map", "cpu2" if name == "awq" else "cpu"]
        if mode == "reference":
            cmd += ["--self-check", "2"]
        p = subprocess.run(cmd, env=envv, capture_output=True, text=True)
        (out / f"{name}.log").write_text(p.stdout + p.stderr)
        rep[f"{name}_exit"] = p.returncode
    import pandas as pd  # noqa: PLC0415
    import torch  # noqa: PLC0415

    b = json.loads((out / "bf16_hf_ppl.json").read_text())
    q = json.loads((out / "awq_hf_ppl.json").read_text())
    tq = pd.read_parquet(out / "awq_hf_tokens.parquet")
    tb = pd.read_parquet(out / "bf16_hf_tokens.parquet")
    checks = {}
    checks["1_reference"] = (rep["bf16_exit"] == 0 and len(list(ref.glob("w*.npy"))) == 3
                             and math.isfinite(b["ppl"]) and b["scored_tokens"] == 3 * 2047
                             and all(c["kld_max"] < 1e-6 and c["top1_agreement"] == 1.0 for c in b["self_check"]))
    checks["2_compare"] = (rep["awq_exit"] == 0 and len(tq) == 3 * 2047
                           and abs(q["ppl"] - math.exp(tq.nll.mean())) < 1e-6 * q["ppl"]
                           and abs(q["ppl_ref"] - b["ppl"]) < 1e-6 * b["ppl"]
                           and abs(q["kld"]["mean"] - tq.kld.mean()) < 1e-9
                           and np.allclose(tq.nll_ref.values, tb.nll.values, atol=1e-6)
                           and q["kld_negative_min"] > -1e-5)
    # 3. independent recomputation of window 1 with both models, float64
    from transformers import AutoModelForCausalLM  # noqa: PLC0415

    from quantlab.jobs.hf_ppl import windows  # noqa: PLC0415

    w = windows(2)[1]
    ids = torch.from_numpy(w).unsqueeze(0)
    with torch.inference_mode():
        lo = AutoModelForCausalLM.from_pretrained(a.orig, dtype=torch.float16)(ids).logits[0, :-1].float().numpy()
        lq = AutoModelForCausalLM.from_pretrained(a.awq, dtype=torch.float16)(ids).logits[0, :-1].float().numpy()
    lp, lqq = lsm(lo), lsm(lq)
    kl = (np.exp(lp) * (lp - lqq)).sum(-1)
    nll = -lqq[np.arange(2047), w[1:]]
    row = tq[tq.window == 1]
    d = {"kl_max_abs_diff": float(np.abs(kl - row.kld.values).max()), "kl_mean_here": float(kl.mean()),
         "nll_max_abs_diff": float(np.abs(nll - row.nll.values).max()),
         "top1_agree_here": float((lp.argmax(-1) == lqq.argmax(-1)).mean()),
         "top1_agree_job": float(row.top1_match.mean())}
    rep["independent"] = d
    checks["3_independent"] = d["kl_max_abs_diff"] < 1e-5 and d["nll_max_abs_diff"] < 1e-3 \
        and d["top1_agree_here"] == d["top1_agree_job"]
    # 4. direction of the KL on synthetic peaked logits
    from quantlab.jobs.hf_ppl import token_stats  # noqa: PLC0415

    g = torch.Generator().manual_seed(0)
    P = torch.randn(600, 1000, generator=g) * 4
    Q = P + torch.randn(600, 1000, generator=g) * 2
    t = torch.randint(0, 1000, (600,), generator=g)
    st = token_stats(Q.half(), t, P.half())
    lp, lqq = lsm(P.half().float().numpy()), lsm(Q.half().float().numpy())
    pq_ = (np.exp(lp) * (lp - lqq)).sum(-1)
    qp_ = (np.exp(lqq) * (lqq - lp)).sum(-1)
    rep["synthetic"] = {"kl_p_q": float(pq_.mean()), "kl_q_p": float(qp_.mean()), "job": float(st["kld"].mean()),
                        "max_abs_diff": float(np.abs(st["kld"] - pq_).max())}
    checks["4_direction"] = rep["synthetic"]["max_abs_diff"] < 1e-4 and abs(pq_.mean() - qp_.mean()) > 0.01
    # 5. the AWQ as loaded by the job really moves to other devices (Step 6c run 3 failed here: CPU->CPU
    #    cannot show it, so the 'meta' device stands in for the GPUs)
    from quantlab.jobs.hf_ppl import load, place_split  # noqa: PLC0415

    try:
        mm = load(a.awq, "cpu")
        place_split(mm, torch.device("meta"), torch.device("meta"))
        rep["moves"] = sorted({str(p.device) for p in mm.parameters()})
        checks["5_moves"] = rep["moves"] == ["meta"]
    except Exception as e:  # noqa: BLE001
        rep["moves"] = repr(e)[:300]
        checks["5_moves"] = False
    rep["checks"] = {k: bool(v) for k, v in checks.items()}
    rep["summary_awq"] = {k: q.get(k) for k in ("ppl", "ppl_ref", "ppl_ratio", "kld", "top1_agreement", "layer_types",
                                                "versions")}
    rep["ok"] = all(checks.values())
    (out / "report.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps(rep, indent=1, default=str))
    print("OK" if rep["ok"] else "FAILED")
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
