"""Per-token log-prob of forced tokens: alone vs 4 concurrent sequences (llama-server CPU, 3B Q4_K_M)."""
import json, pickle, subprocess, sys, time, threading, statistics
import requests
S = "/tmp/claude-0/s/667719908794/scratchpad"
PORT = 8093; BASE = f"http://127.0.0.1:{PORT}"
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(f"{S}/g3b")
# 4 HellaSwag-like pairs: reuse the 8B-tokenized requests? use 3B tokenizer on WikiText text instead
text = open("/tmp/wiki.test.raw").read() if __import__("os").path.exists("/tmp/wiki.test.raw") else None
rec = pickle.load(open(f"{S}/speed/reqs.pkl", "rb"))
hs = [r for r in rec if r[0] == "hellaswag"]
pairs = [hs[i] for i in (0, 4, 8, 12)]   # different questions
pairs = [(c, k) for _, c, k in pairs]
def score(prompt, target, slot):
    r = requests.post(BASE + "/v1/completions", json={"prompt": prompt, "temperature": 0, "max_tokens": 1,
        "logprobs": 2, "logit_bias": [[target, 100]], "id_slot": slot}, timeout=600).json()
    e = r["choices"][0]["logprobs"]["content"][0]; assert e["id"] == target
    return e["logprob"]
def run_pair(c, k, slot, out):
    out[slot] = [score(c + k[:j], k[j], slot) for j in range(len(k))]
def phase(concurrent):
    out = {}
    if concurrent:
        th = [threading.Thread(target=run_pair, args=(c, k, i, out)) for i, (c, k) in enumerate(pairs)]
        [t.start() for t in th]; [t.join() for t in th]
    else:
        for i, (c, k) in enumerate(pairs): run_pair(c, k, i, out)
    return out
srv = subprocess.Popen([f"{S}/llama.cpp/build-cpu/bin/llama-server", "-m", f"{S}/g3b-q4km.gguf", "--port", str(PORT),
    "-c", "16384", "--parallel", "4", "-t", "4", "--seed", "1234"] + sys.argv[1:], stdout=open(f"{S}/batchdiag/srv.log", "w"), stderr=subprocess.STDOUT)
try:
    for _ in range(300):
        try:
            if requests.get(BASE + "/health", timeout=2).status_code == 200: break
        except Exception: pass
        time.sleep(1)
    A = phase(False); A2 = phase(False); B = phase(True); B2 = phase(True)
    def cmp(X, Y):
        d = [abs(x - y) for i in X for x, y in zip(X[i], Y[i])]
        return {"n_tokens": len(d), "max": max(d), "mean": statistics.mean(d), "n_nonzero": sum(v > 0 for v in d),
                "pair_sum_diff": [round(sum(X[i]) - sum(Y[i]), 4) for i in X]}
    res = {"extra_args": sys.argv[1:], "alone_vs_alone": cmp(A, A2), "alone_vs_concurrent": cmp(A, B), "concurrent_vs_concurrent": cmp(B, B2),
           "pair_lens": [len(k) for _, k in pairs], "pair_sums_alone": [round(sum(A[i]), 4) for i in A]}
    # largest per-token differences with values
    big = sorted(((abs(A[i][j] - B[i][j]), i, j, A[i][j], B[i][j]) for i in A for j in range(len(A[i]))), reverse=True)[:5]
    res["largest"] = [dict(diff=round(d, 4), pair=i, pos=j, alone=round(a, 4), conc=round(b, 4)) for d, i, j, a, b in big]
    print(json.dumps(res, indent=1))
finally:
    srv.terminate(); srv.wait(30)
