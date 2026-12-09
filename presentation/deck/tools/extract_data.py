"""Extract every measured value used by the section 3-5 diagrams from the public project repo
(github.com/Jint3x/Quantization_Coursework, folder analysis_pack/) into data/experiment.json.

python3 tools/extract_data.py /path/to/Quantization_Coursework
Needs: pandas + pyarrow (per-token parquet files).
"""
import csv, json, math, os, re, sys
import pandas as pd

repo = sys.argv[1]
pack = os.path.join(repo, "analysis_pack")
T = lambda *p: os.path.join(pack, "tables", *p)
D = lambda *p: os.path.join(pack, "data", *p)
out = {"source": "github.com/Jint3x/Quantization_Coursework analysis_pack/",
       "source_commit": os.popen(f"git -C {repo} rev-parse HEAD").read().strip()}

# --- per-window perplexity ratios, positions 1025-2047 (tables/ppl_kld_per_window.csv)
rows = list(csv.DictReader(open(T("ppl_kld_per_window.csv"))))
out["ppl_ratio_awq"] = [float(r["hf_awq_ppl_2nd_half"]) / float(r["hf_bf16_ppl_2nd_half"]) for r in rows]
out["ppl_ratio_q4km"] = [float(r["llama_q4km_ppl_2nd_half"]) / float(r["llama_f16_ppl_2nd_half"]) for r in rows]

# --- headline metrics (tables/headline_metrics.csv)
H = {(r["model"], r["metric"]): r for r in csv.DictReader(open(T("headline_metrics.csv")))}
hv = lambda m, k: float(H[(m, k)]["value"])
out["ppl_ratio_q4km_total"] = hv("q4km", "ppl_ratio_vs_f16_perplexity_run")
out["kld_q4km"] = hv("q4km", "kld_mean_vs_f16")
out["top1_q4km"] = hv("q4km", "top1_agreement_vs_f16")
bench = {}
for m in ("bf16", "awq", "q4km"):
    for k, key in (("mmlu", "mmlu_acc"), ("hellaswag", "hellaswag_acc_norm"), ("gsm8k", "gsm8k_strict")):
        bench.setdefault(m, {})[k] = [float(H[(m, key)]["value"]), float(H[(m, key)]["se_binomial"])]
out["bench"] = bench

# --- per-token AWQ vs BF16 (data/ppl_kld/hf/awq_hf_tokens.parquet), positions 1025-2047
tok = pd.read_parquet(D("ppl_kld", "hf", "awq_hf_tokens.parquet"))
sec = tok[tok["pos"] >= 1025]
out["kld_awq"] = float(sec["kld"].mean())
out["top1_awq"] = float(sec["top1_match"].mean())
out["ppl_ratio_awq_total"] = math.exp(sec["nll"].mean() - sec["nll_ref"].mean())

# KLD strip: the first run of 26 consecutive second-half tokens (window order) whose statistics look like
# the whole set: 4-6 top-1 changes, mean KLD within 0.1 of the overall mean, largest KLD below 4.
N = 26
strip = None
for w, g in sec.groupby("window", sort=True):
    g = g.sort_values("pos")
    k, f, m = g["kld"].to_numpy(), (~g["top1_match"]).to_numpy(), None
    for i in range(0, len(g) - N, N):
        kk, ff = k[i:i + N], f[i:i + N]
        if 4 <= ff.sum() <= 6 and abs(kk.mean() - out["kld_awq"]) < 0.1 and kk.max() < 4:
            strip = dict(window=int(w), pos0=int(g["pos"].iloc[i]), kld=kk.tolist(), flip=ff.tolist())
            break
    if strip:
        break
out["kld_strip_awq"] = strip

# Perplexity strip: 14 consecutive second-half tokens where the quantized model gives the correct token a
# visibly higher probability on some positions and a lower one on others (>= 4 each, difference > 0.05).
N2 = 14
pstrip = None
for w, g in sec.groupby("window", sort=True):
    g = g.sort_values("pos")
    a, b = g["p_correct_ref"].to_numpy(), g["p_correct_q"].to_numpy()
    for i in range(0, len(g) - N2, N2):
        d = b[i:i + N2] - a[i:i + N2]
        if (d > 0.05).sum() >= 4 and (d < -0.05).sum() >= 4:
            pstrip = dict(window=int(w), pos0=int(g["pos"].iloc[i]), p_ref=a[i:i + N2].tolist(), p_q=b[i:i + N2].tolist())
            break
    if pstrip:
        break
out["ppl_strip_awq"] = pstrip

# --- AWQ: output error left after the scale search, worst of the 3 groups per layer
q = json.load(open(D("quantization", "awq", "awq_quantize.json")))
le = {}
for m in q["error_metrics"]:
    i = int(m["layer_name"].split(".")[2])
    le[i] = max(le.get(i, 0), m["best_error"])
out["awq_layer_mse_max"] = [le[i] for i in range(len(le))]
out["awq_quant_s"] = q["oneshot_s"]

# --- Q4_K_M: type of every tensor (data/quantization/q4km/q4km_gguf_info.json)
g = json.load(open(D("quantization", "q4km", "q4km_gguf_info.json")))
tens = []
def walk(o):
    if isinstance(o, dict):
        if "name" in o and "type" in o:
            tens.append(o)
        for v in o.values():
            walk(v)
    elif isinstance(o, list):
        for v in o:
            walk(v)
walk(g)
six = [False] * 40
for t in tens:
    mm = re.match(r"blk\.(\d+)\.(attn_v|ffn_down)\.weight", t["name"])
    if mm and t["type"] == "Q6_K":
        six[int(mm.group(1))] = True
out["q4km_layer_q6k"] = six
out["q4km_output_type"] = next(t["type"] for t in tens if t["name"] == "output.weight")
log = open(D("quantization", "q4km", "quantize_q4km.log")).read()
out["q4km_quant_s"] = float(re.search(r"quantize time = ([\d.]+) ms", log).group(1)) / 1000

# --- sizes by component (tables/storage_by_component.csv)
sz = {}
for r in csv.DictReader(open(T("storage_by_component.csv"))):
    if r["component"] == "TOTAL":
        sz.setdefault(r["model"], {})["total"] = int(float(r["bytes"]))
        continue
    part = "emb" if r["component"] in ("token_embd", "output_head") else ("norms" if r["component"] == "norms" else "linear")
    sz.setdefault(r["model"], {}).setdefault(part, 0)
    sz[r["model"]][part] += int(r["bytes"])
out["size_bytes"] = sz

# --- GPU quota used (02_history.md: Kaggle timeUsed)
hist = open(os.path.join(pack, "02_history.md")).read()
out["quota_used_s"] = int(re.search(r"timeUsed` was ([\d,]+) s", hist).group(1).replace(",", ""))

dst = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "experiment.json")
json.dump(out, open(dst, "w"), indent=1)
print("written", dst)
for k, v in out.items():
    if not isinstance(v, list):
        print(k, str(v)[:160])
