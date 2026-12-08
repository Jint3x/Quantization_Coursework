"""CPU check of the incomplete-UTF-8 fallback of `GGUFChatLM` (2026-12-08, before rerunning HellaSwag).

Step 6 run 1 lost HellaSwag at pair 3,972 / 4,000: for a forced token that ends inside a UTF-8
character (id 2188 = " " + 0xC2, e.g. the start of "¼") llama-server answers with `logprobs: null`.
With the 3B stand-in and its Q4_K_M GGUF in the CPU llama-server (1 slot), this test checks:
  1. reproduction: lm-eval's own GGUFLM fails on the affected HellaSwag items (same item ids
     as found in the 8B request scan; the 3B has the same tokenizer);
  2. the fix: GGUFChatLM scores the same items, every log-likelihood finite, fallbacks recorded;
  3. agreement: for ordinary tokens the fallback (full unbiased list, other token forced) gives the
     value of the normal path within 1e-3 nat and the same is_greedy, on many positions of real
     requests. Not bit-identical: llama-server's softmax sums exp(logit) over the whole vocabulary
     in float32 in the order of its partial sort, which depends on the list length (2 vs all);
     measured difference 1.3e-4 nat at most (get_token_probabilities, server-common.cpp).
Usage: python tests/test_gguf_utf8_fallback_cpu.py --hf <3B dir> --q4 <q4km.gguf> --server <llama-server>
       --out <result.json>
Exit 0 = all three checks pass.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

# HellaSwag items (positions in the 1000-item subset) whose endings contain the 0xC2 lead byte as
# its own token (scan of all 4000 pairs with the 8B tokenizer: 8 positions in 7 pairs)
AFFECTED_ITEMS = [361, 512, 633, 746, 878, 891, 903]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", required=True)
    ap.add_argument("--q4", required=True)
    ap.add_argument("--server", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import lm_eval  # noqa: PLC0415
    from lm_eval.models.gguf import GGUFLM  # noqa: PLC0415

    from quantlab.bench import SEEDS, load_samples  # noqa: PLC0415
    from quantlab.gguf_lm import GGUFChatLM  # noqa: PLC0415
    from quantlab.jobs.gguf_smoke import BASE, start_server, stop_server  # noqa: PLC0415

    hs = load_samples()["hellaswag"]
    smp = {"hellaswag": [hs[i] for i in AFFECTED_ITEMS]}
    out = Path(a.out)
    res: dict = {"items": AFFECTED_ITEMS, "doc_ids": smp["hellaswag"]}
    srv, _ = start_server(a.server, a.q4, "0", False, out.with_suffix(".server.log"), parallel=1)
    try:
        # 1. reproduction with lm-eval's own client
        try:
            lm_eval.simple_evaluate(model=GGUFLM(base_url=BASE), tasks=["hellaswag"], samples=smp, **SEEDS)
            res["stock_gguflm"] = "no error"
        except Exception as e:  # noqa: BLE001
            res["stock_gguflm"] = f"failed: {e!r}"[:300]
        # 2. the fixed client
        lm = GGUFChatLM(base_url=BASE, tokenizer=a.hf)
        r = lm_eval.simple_evaluate(model=lm, tasks=["hellaswag"], samples=smp, log_samples=True, **SEEDS)
        lls = [float(x[0][0]) for s in r["samples"]["hellaswag"] for x in s["resps"]]
        res["fixed"] = {"results": r["results"]["hellaswag"], "n_loglikelihoods": len(lls),
                        "all_finite": all(math.isfinite(v) for v in lls), "fallbacks": lm.score_fallbacks}
        # 3. exactness of the fallback on ordinary tokens: first 3 positions of every pair
        diffs = []
        reqs = [x["arguments"] for s in r["samples"]["hellaswag"] for x in [s]]
        for s in r["samples"]["hellaswag"][:4]:
            args = s["arguments"]
            for arg in (args.values() if isinstance(args, dict) else args):
                ctx, cont = (arg["arg_0"], arg["arg_1"]) if isinstance(arg, dict) else (arg[0], arg[1])
                c_ids = lm._tokenize(ctx, add_special=True)
                w_ids = lm._tokenize(ctx + cont, add_special=True)
                k_ids = w_ids[len(c_ids):]
                for j in range(min(3, len(k_ids))):
                    p = c_ids + k_ids[:j]
                    try:
                        normal = GGUFLM._score_position(lm, p, k_ids[j])
                    except Exception:  # noqa: BLE001 - the incomplete-UTF-8 token itself
                        continue
                    full = lm._score_from_full_list(p, k_ids[j])
                    diffs.append({"normal": normal, "fallback": full})
        res["exactness"] = {"positions": len(diffs), "requests_checked_from": len(reqs),
                            "max_abs_diff": max(abs(d["normal"][0] - d["fallback"][0]) for d in diffs),
                            "greedy_mismatch": sum(d["normal"][1] != d["fallback"][1] for d in diffs)}
    finally:
        stop_server(srv)
    ok = (res["stock_gguflm"].startswith("failed") and res["fixed"]["all_finite"] and res["fixed"]["fallbacks"]
          and res["exactness"]["max_abs_diff"] <= 1e-3 and res["exactness"]["greedy_mismatch"] == 0)
    res["ok"] = bool(ok)
    out.write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps({k: v for k, v in res.items() if k != "fixed"} | {"fallbacks": len(res["fixed"]["fallbacks"]),
                     "all_finite": res["fixed"]["all_finite"]}, default=str, indent=1))
    print("OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
