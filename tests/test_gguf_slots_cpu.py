"""CPU check of the slot scheduling of `GGUFChatLM` (group_slots, 2026-12-08), before Step 6.

Runs in the agent container with the 3B stand-in (a tooling test, not a project result).
The same HellaSwag (0-shot) and MMLU (5-shot) items are scored with llama-server at several slot
counts, once with lm-eval's own scheduling (group_slots=False) and once with the new one, and
compared with the 1-slot run:
  1. every per-choice log-likelihood and the chosen answer of every item;
  2. wall time of the scoring call and the overlap of slots, from the server log
     (sum of per-request slot time / wall time).
CPU speed-ups do not transfer to the T4 one to one (4 CPU cores are compute-bound, the GPU
is memory-bound at batch 1); the T4 estimate is in tools/gguf_sched_sim.py.

Usage: python tests/test_gguf_slots_cpu.py --hf <3B dir> --q4 <q4km.gguf> --server <llama-server>
       --out <result.json> [--hellaswag-n 16] [--mmlu-subjects 4]
Exit 0 = every chosen answer is the same as with 1 slot. Small log-likelihood differences are
accepted (owner, 2026-12-08): they appear whenever llama-server computes several sequences in one
batch (other kernels for larger batches), with lm-eval's scheduling too; reported as max_abs_diff.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import requests

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
PORT = 8092
BASE = f"http://127.0.0.1:{PORT}"


def start_server(binary: str, model: str, slots: int, log: Path) -> subprocess.Popen:
    p = subprocess.Popen([binary, "-m", model, "--host", "127.0.0.1", "--port", str(PORT),
                          "-c", str(4096 * slots), "--parallel", str(slots), "-t", "4", "--seed", "1234"],
                         stdout=open(log, "w"), stderr=subprocess.STDOUT)
    for _ in range(600):
        try:
            if requests.get(BASE + "/health", timeout=2).status_code == 200:
                return p
        except requests.RequestException:
            pass
        if p.poll() is not None:
            raise RuntimeError(f"llama-server exited: {log.read_text()[-2000:]}")
        time.sleep(1)
    raise RuntimeError("llama-server did not become healthy")


def slot_busy_seconds(log: Path) -> float:
    """Sum over requests of launch -> release time (timestamps m.s.ms.us of the server log)."""
    def ts(s: str) -> float:
        m, s_, ms, us = s.split(".")
        return int(m) * 60 + int(s_) + int(ms) / 1e3 + int(us) / 1e6
    launch, busy = {}, 0.0
    for line in log.read_text().splitlines():
        m = re.match(r"(\d+\.\d+\.\d+\.\d+) I slot\s+(\S+): id\s+\d+ \| task (\d+) \|", line)
        if not m:
            continue
        if m[2] == "launch_slot_":
            launch[m[3]] = ts(m[1])
        elif m[2] == "release" and m[3] in launch:
            busy += ts(m[1]) - launch.pop(m[3])
    return busy


def score(hf: str, samples: dict, group_slots: bool) -> tuple[dict, float]:
    import lm_eval  # noqa: PLC0415

    from quantlab.gguf_lm import GGUFChatLM  # noqa: PLC0415

    lm = GGUFChatLM(base_url=BASE, tokenizer=hf, group_slots=group_slots)
    mmlu = {k: v for k, v in samples.items() if k.startswith("mmlu_")}
    out, wall = {}, 0.0
    for tasks, smp, extra in ((list(mmlu), mmlu, dict(num_fewshot=5)),
                              (["hellaswag"], {"hellaswag": samples["hellaswag"]}, dict(num_fewshot=0))):
        # time only the scoring call (lm-eval builds the requests before it)
        orig = lm.loglikelihood
        t = {}

        def timed(reqs, disable_tqdm=False, _o=orig, _t=t):
            t0 = time.time()
            r = _o(reqs, disable_tqdm)
            _t["s"] = time.time() - t0
            return r
        lm.loglikelihood = timed
        r = lm_eval.simple_evaluate(model=lm, tasks=tasks, samples=smp, log_samples=True, random_seed=1234,
                                    numpy_random_seed=1234, torch_random_seed=1234, fewshot_random_seed=1234,
                                    **extra)
        lm.loglikelihood = orig
        wall += t["s"]
        for task in tasks:
            for s in r["samples"][task]:
                lls = [float(x[0][0]) for x in s["resps"]]
                out[f"{task}/{s['doc_id']}"] = {"lls": lls, "pick": max(range(len(lls)), key=lls.__getitem__)}
    return out, wall


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", required=True)
    ap.add_argument("--q4", required=True)
    ap.add_argument("--server", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hellaswag-n", type=int, default=16)
    ap.add_argument("--mmlu-subjects", type=int, default=4)
    ap.add_argument("--configs", default="1g,2l,2g,4l,4g", help="slots + l(m-eval) / g(roup_slots)")
    a = ap.parse_args()
    full = json.loads((REPO / "data" / "manifests" / "lm_eval_samples.json").read_text())
    samples = {k: v[:1] for k, v in full.items() if k.startswith("mmlu_")}
    samples = dict(list(samples.items())[:a.mmlu_subjects])
    samples["hellaswag"] = full["hellaswag"][:a.hellaswag_n]
    out = Path(a.out)
    configs = [(int(c[:-1]), c[-1] == "g") for c in a.configs.split(",")]
    res: dict = {"configs": [], "hellaswag_n": a.hellaswag_n, "mmlu_subjects": a.mmlu_subjects}
    ref = None
    ok = True
    for slots, group in configs:
        log = out.with_name(f"{out.stem}_server_s{slots}_{'group' if group else 'lmeval'}.log")
        p = start_server(a.server, a.q4, slots, log)
        try:
            scores, wall = score(a.hf, samples, group)
        finally:
            p.terminate()
            p.wait(30)
        busy = slot_busy_seconds(log)
        c = {"slots": slots, "scheduler": "group_slots" if group else "lm-eval", "wall_s": round(wall, 1),
             "slot_busy_s": round(busy, 1), "overlap": round(busy / wall, 2)}
        if ref is None:
            ref = scores
            c["max_abs_diff_vs_1slot"] = 0.0
        else:
            c["max_abs_diff_vs_1slot"] = max(abs(x - y) for k in ref for x, y in zip(ref[k]["lls"], scores[k]["lls"]))
            c["picks_differ"] = [k for k in ref if ref[k]["pick"] != scores[k]["pick"]]
            ok &= not c["picks_differ"]
        c["scores"] = scores
        res["configs"].append(c)
        print(json.dumps({k: v for k, v in c.items() if k != "scores"}), flush=True)
        out.write_text(json.dumps(res, indent=2))
    res["reference_1slot"] = ref
    res["ok"] = ok
    out.write_text(json.dumps(res, indent=2))
    print("OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
