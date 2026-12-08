"""Estimate the T4 time of the GGUF benchmarks (Q4_K_M in llama-server + lm-eval) for several slot
counts and two schedulers, without a GPU (2026-12-08, before Step 6).

1. `count` (lm-eval venv): builds the full MMLU (1140, 5-shot) and HellaSwag (1000, 0-shot) requests
   with lm-eval @ ad8737ae and splits each (context, continuation) pair into token ids exactly as
   `GGUFLM._loglikelihood_one` does (HF tokenizer of the 8B; identical to llama-server's, Step 5b).
   GGUFLM sends one request per continuation token, so every request is known in advance.
2. `sim`: replays the requests against N slots, each with llama-server's prompt cache (new tokens of
   a request = prompt length - common prefix with the slot's previous prompt, at least 1), with
     - "lm-eval": lm-eval's scheduling (pair-level thread pool, slot = question index mod N), or
     - "group-per-slot": `GGUFChatLM(group_slots=True)`: worker w owns slot w, takes whole questions.
   Cost of one request on the T4 = piecewise fit to the Step 5b server log (q4km_llama_server.log):
   ~31 ms for 1 new token, 460 ms for 433 tokens. Aggregate speed-up when B slots run together is
   an ASSUMPTION (memory-bound decode batches well): F below; B=1 -> 1x ... B=8 -> 5x.
   `--validate` replays the 10 HellaSwag items of the 5b smoke test (2 slots, lm-eval scheduling)
   for comparison with that log (measured: 575 requests, 24.7 s compute, 23.8 s wall).

Usage: <lm-eval venv>/bin/python tools/gguf_sched_sim.py count --tokenizer <8B tokenizer dir> --out reqs.pkl
       python tools/gguf_sched_sim.py sim --reqs reqs.pkl [--validate]
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
# (new prompt tokens, seconds) measured on the T4 in Step 5b; linear 1.27 ms/token beyond 433
KX = [1, 2, 4, 10.6, 28.7, 433, 4096]
KY = [0.0306, 0.0318, 0.0453, 0.0543, 0.0713, 0.4606, 0.4606 + (4096 - 433) * 0.00127]
F = {1: 1.0, 2: 1.85, 3: 2.6, 4: 3.3, 5: 3.8, 6: 4.3, 7: 4.7, 8: 5.0}   # assumption, see docstring


def count(tokenizer: str, out: str) -> None:
    import lm_eval  # noqa: PLC0415
    from lm_eval.api.model import LM  # noqa: PLC0415
    from transformers import AutoTokenizer  # noqa: PLC0415

    tok = AutoTokenizer.from_pretrained(tokenizer)
    rec: list = []

    class Rec(LM):
        task = ""

        def loglikelihood(self, requests, disable_tqdm=False):
            for r in requests:
                context, continuation = r.args
                n = len(context) - len(context.rstrip())
                if n > 0:
                    continuation, context = context[-n:] + continuation, context[:-n]
                whole = tok(context + continuation, add_special_tokens=True)["input_ids"]
                ctx = tok(context, add_special_tokens=True)["input_ids"]
                rec.append((self.task, ctx, whole[len(ctx):]))
            return [(0.0, False)] * len(requests)

        def generate_until(self, requests, disable_tqdm=False):
            raise NotImplementedError

        def loglikelihood_rolling(self, requests, disable_tqdm=False):
            raise NotImplementedError

    samples = json.loads((REPO / "data" / "manifests" / "lm_eval_samples.json").read_text())
    mmlu = {k: v for k, v in samples.items() if k.startswith("mmlu_")}
    lm = Rec()
    for task, tasks, smp, extra in (("mmlu", list(mmlu), mmlu, dict(num_fewshot=5)),
                                    ("hellaswag", ["hellaswag"], {"hellaswag": samples["hellaswag"]},
                                     dict(num_fewshot=0))):
        lm.task = task
        lm_eval.simple_evaluate(model=lm, tasks=tasks, samples=smp, random_seed=1234, numpy_random_seed=1234,
                                torch_random_seed=1234, fewshot_random_seed=1234, **extra)
    with open(out, "wb") as f:
        pickle.dump(rec, f)
    print(len(rec), "pairs")


def cost(k: int) -> float:
    import numpy as np  # noqa: PLC0415
    return float(np.interp(k, KX, KY))


def f(b: int) -> float:
    return F.get(b, 5.0 + 0.2 * (b - 8))


def lcp(a: list, b: list) -> int:
    n, i = min(len(a), len(b)), 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def simulate(pairs: list, n_slots: int, scheme: str) -> dict:
    groups: list = []
    prev = None
    for c, k in pairs:
        if c != prev:
            groups.append([])
            prev = c
        groups[-1].append((c, k))

    def reqs(c, k):
        return [c + k[:j] for j in range(len(k))]
    if scheme == "lm-eval":
        units = [(gi % n_slots, reqs(c, k)) for gi, g in enumerate(groups) for c, k in g]
    else:
        units = [(None, [p for c, k in g for p in reqs(c, k)]) for g in groups]
    cache = {s: [] for s in range(n_slots)}
    queue = {s: [] for s in range(n_slots)}
    busy: dict = {}
    work: dict = {}
    st = {"next": 0, "t": 0.0, "serial": 0.0, "tok": 0, "req": 0}

    def take(w):
        if st["next"] >= len(units):
            work.pop(w, None)
            return
        s, ps = units[st["next"]]
        st["next"] += 1
        work[w] = [w if s is None else s, list(ps)]
        submit(w)

    def submit(w):
        s, ps = work[w]
        if not ps:
            take(w)
            return
        queue[s].append((w, ps.pop(0)))

    def start(s):
        if s in busy or not queue[s]:
            return
        w, p = queue[s].pop(0)
        k = max(1, len(p) - lcp(p, cache[s]))
        cache[s] = p
        c = cost(k)
        st["serial"] += c
        st["tok"] += k
        st["req"] += 1
        busy[s] = [c, w]

    for w in range(n_slots):
        take(w)
    for s in range(n_slots):
        start(s)
    while busy:
        rate = f(len(busy)) / len(busy)
        dt = min(v[0] for v in busy.values()) / rate
        st["t"] += dt
        for v in busy.values():
            v[0] -= dt * rate
        for s in [s for s, v in busy.items() if v[0] <= 1e-12]:
            submit(busy.pop(s)[1])
        for s in range(n_slots):
            start(s)
    return {"slots": n_slots, "scheduler": scheme, "requests": st["req"], "new_prompt_tokens": st["tok"],
            "serial_min": round(st["serial"] / 60, 2), "wall_min": round(st["t"] / 60, 2)}


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("count")
    c.add_argument("--tokenizer", required=True)
    c.add_argument("--out", required=True)
    s = sub.add_parser("sim")
    s.add_argument("--reqs", required=True)
    s.add_argument("--validate", action="store_true")
    s.add_argument("--json-out")
    a = ap.parse_args()
    if a.cmd == "count":
        count(a.tokenizer, a.out)
        return 0
    with open(a.reqs, "rb") as fh:
        rec = pickle.load(fh)
    res = []
    if a.validate:
        hs = [(c_, k) for t, c_, k in rec if t == "hellaswag"][:40]
        r = simulate(hs, 2, "lm-eval")
        r.update(task="hellaswag_10_smoke", measured={"requests": 575, "compute_s": 24.7, "wall_s": 23.8})
        res.append(r)
    for task in ("mmlu", "hellaswag"):
        pairs = [(c_, k) for t, c_, k in rec if t == task]
        for n in (1, 2, 4, 8, 16):
            for sch in ("lm-eval", "group-per-slot"):
                if n == 1 and sch != "lm-eval":
                    continue
                r = simulate(pairs, n, sch)
                r["task"] = task
                res.append(r)
    for r in res:
        print(json.dumps(r))
    if a.json_out:
        Path(a.json_out).write_text(json.dumps({"cost_model": {"new_tokens": KX, "seconds": KY},
                                                "batch_speedup_assumed": F, "results": res}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
