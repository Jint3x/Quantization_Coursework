"""Build analysis_pack/data (raw copies) and analysis_pack/tables (derived, aligned tables) from runs/.

Run from the repository root (needs pandas + pyarrow, e.g. the agent venv of tools/requirements-agent.txt):
    python analysis_pack/build_pack.py
Re-running is safe: it rewrites data/ and tables/ from the run folders. Missing inputs (e.g. the AWQ
benchmarks while their session is still running) are skipped and listed in tables/pack_status.json.
"""
from __future__ import annotations

import gzip
import json
import math
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
PACK = REPO / "analysis_pack"
DATA = PACK / "data"
TABLES = PACK / "tables"
R = REPO / "runs"

RUN = {  # the runs whose outputs are the final data (all others are history, see 02_history.md)
    "prep": "2026-12-07_03_prep_cpu_1",
    "awq_quant": "2026-12-08_05a_quantize_awq_4",
    "gguf_quant": "2026-12-08_05b_quantize_gguf_1",
    "q4km_eval": "2026-12-08_06_eval_q4km_1",
    "q4km_hellaswag": "2026-12-08_06_eval_hellaswag_2",
    "hf_ppl": "2026-12-08_06_eval_hfppl_4",
    "bf16_bench": "2026-12-08_06_eval_vllmbf16_4",
    "awq_bench": "2026-12-08_06_eval_vllmawq_2",
}
BENCHES = ("mmlu_5shot", "hellaswag_0shot", "gsm8k_cot_chat")
missing: list[str] = []


def small(key: str) -> Path:
    return R / RUN[key] / "output" / "small"


def cp(src: Path, dst: Path) -> bool:
    if not src.exists():
        missing.append(str(src.relative_to(REPO)))
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def bench_src(model: str, bench: str) -> Path:
    if model == "q4km":
        key = "q4km_hellaswag" if bench == "hellaswag_0shot" else "q4km_eval"
        return small(key) / "q4km"
    return small(f"{model}_bench") / "vllm"


# ------------------------------------------------------------------ 1. raw copies
def copy_raw() -> None:
    shutil.rmtree(DATA, ignore_errors=True)
    d = DATA / "inputs"
    for f in ("manifests/mmlu_subset.jsonl", "manifests/mmlu_dev_fewshot.jsonl", "manifests/hellaswag_subset.jsonl",
              "manifests/gsm8k_subset.jsonl", "manifests/lm_eval_samples.json", "manifests/manifest.json",
              "wikitext/wikitext2_manifest.json", "wikitext/wikitext2_test_tokens.npy",
              "calibration/calibration.jsonl", "calibration/stats.json", "calibration/overlap_report.json"):
        cp(REPO / "data" / f, d / f)
    cp(REPO / "config" / "experiment.yaml", DATA / "config" / "experiment.yaml")
    cp(REPO / "config" / "versions.yaml", DATA / "config" / "versions.yaml")
    # models / quantization
    m = DATA / "quantization"
    cp(REPO / "models" / "bf16" / "files.json", m / "bf16" / "bf16_hf_files.json")
    a = small("awq_quant") / "awq"
    for f in ("awq_quantize.json", "awq_layers.jsonl", "awq_memory.csv", "awq_files.json"):
        cp(a / f, m / "awq" / f)
    g = small("gguf_quant") / "gguf"
    for f in ("q4km_gguf_info.json", "bf16_gguf_info.json", "f16_gguf_info.json", "gguf_files.json"):
        cp(g / f, m / "q4km" / f)
    for f in ("quantize_q4km.log",):
        cp(small("gguf_quant") / "logs" / f, m / "q4km" / f)
    # perplexity / KLD
    h = small("hf_ppl") / "hf_ppl"
    for f in ("bf16_hf_ppl.json", "bf16_hf_tokens.parquet", "awq_hf_ppl.json", "awq_hf_tokens.parquet"):
        cp(h / f, DATA / "ppl_kld" / "hf" / f)
    q = small("q4km_eval")
    cp(q / "q4km" / "f16_llama_ppl.json", DATA / "ppl_kld" / "llamacpp" / "f16_llama_ppl.json")
    cp(q / "q4km" / "q4km_llama_ppl_kld.json", DATA / "ppl_kld" / "llamacpp" / "q4km_llama_ppl_kld.json")
    cp(q / "logs" / "ppl_f16_base.log", DATA / "ppl_kld" / "llamacpp" / "ppl_f16_base.log")
    cp(q / "logs" / "ppl_q4km_kld.log", DATA / "ppl_kld" / "llamacpp" / "ppl_q4km_kld.log")
    # benchmarks
    for model in ("bf16", "awq", "q4km"):
        for b in BENCHES:
            src = bench_src(model, b)
            for suf in ("results.json", "samples.json.gz", "summary.json", "vram.csv"):
                cp(src / f"{model}_{b}_{suf}", DATA / "benchmarks" / model / f"{b}_{suf}")
    cp(R / "2026-12-08_06_eval_vllm_1" / "owner_console_log.txt",
       DATA / "benchmarks" / "awq" / "run1_partial_console_log.txt")
    # sessions: status.json + run.json of every run (small; the full history)
    for rd in sorted(R.iterdir()):
        if not rd.is_dir():
            continue
        for f, name in ((rd / "run.json", "run.json"), (rd / "output" / "small" / "status.json", "status.json")):
            if f.exists():
                cp(f, DATA / "sessions" / rd.name / name)


# ------------------------------------------------------------------ 2. derived tables
def load_samples(model: str, bench: str) -> dict | None:
    p = DATA / "benchmarks" / model / f"{bench}_samples.json.gz"
    return json.load(gzip.open(p)) if p.exists() else None


def load_summary(model: str, bench: str) -> dict | None:
    p = DATA / "benchmarks" / model / f"{bench}_summary.json"
    return json.loads(p.read_text()) if p.exists() else None


def benchmark_items() -> pd.DataFrame:
    rows = []
    for model in ("bf16", "awq", "q4km"):
        s = load_samples(model, "mmlu_5shot")
        if s:
            for task, items in s.items():
                for it in items:
                    ll = [r[0][0] for r in it["resps"]]
                    rows.append({"model": model, "bench": "mmlu", "task": task, "doc_id": int(it["doc_id"]),
                                 "gold": int(it["target"]), "pred": int(np.argmax(ll)), "correct": float(it["acc"]),
                                 "loglik": json.dumps([round(x, 5) for x in ll]), "prompt_hash": it["prompt_hash"]})
        s = load_samples(model, "hellaswag_0shot")
        if s:
            for it in s["hellaswag"]:
                ll = [r[0][0] for r in it["resps"]]
                lens = [len(c) for c in it["doc"]["choices"]]
                pn = int(np.argmax([x / n for x, n in zip(ll, lens)]))
                rows.append({"model": model, "bench": "hellaswag", "task": "hellaswag", "doc_id": int(it["doc_id"]),
                             "gold": int(it["doc"]["gold"]), "pred": int(np.argmax(ll)), "pred_norm": pn,
                             "correct": float(it["acc"]), "correct_norm": float(it["acc_norm"]),
                             "loglik": json.dumps([round(x, 5) for x in ll]), "prompt_hash": it["prompt_hash"]})
        s = load_samples(model, "gsm8k_cot_chat")
        if s:
            summ = load_summary(model, "gsm8k_cot_chat") or {}
            gen = {g["doc_id"]: g for g in (summ.get("generation") or {}).get("items", [])}
            by_doc: dict[int, dict] = {}
            for it in s["gsm8k_cot"]:
                doc = int(it["doc_id"])
                r = by_doc.setdefault(doc, {"model": model, "bench": "gsm8k", "task": "gsm8k_cot", "doc_id": doc,
                                            "gold_answer": it["target"], "response": it["resps"][0][0],
                                            "prompt_hash": it["prompt_hash"]})
                tag = "strict" if it["filter"] == "strict-match" else "flexible"
                r[f"extracted_{tag}"] = it["filtered_resps"][0]
                r[f"correct_{tag}"] = float(it["exact_match"])
            for doc, r in by_doc.items():
                g = gen.get(doc, {})
                r.update({"truncated": g.get("truncated"), "finish_reason": g.get("finish_reason"),
                          "completion_tokens": g.get("completion_tokens"), "prompt_tokens": g.get("prompt_tokens")})
                rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(TABLES / "benchmark_items.csv.gz", index=False)
    return df


def se(p: float, n: int) -> float:
    return math.sqrt(p * (1 - p) / n) if n else float("nan")


def mmlu_by_subject(items: pd.DataFrame) -> None:
    m = items[items.bench == "mmlu"]
    if m.empty:
        return
    t = m.pivot_table(index="task", columns="model", values="correct", aggfunc="mean")
    t.index = [x.removeprefix("mmlu_") for x in t.index]
    t.index.name = "subject"
    t["n"] = 20
    t.to_csv(TABLES / "mmlu_by_subject.csv", float_format="%.4f")


def headline(items: pd.DataFrame) -> None:
    rows = []
    engine = {"bf16": "vLLM 0.34, FP16, TP=2", "awq": "vLLM 0.34, Marlin W4A16, TP=1",
              "q4km": "llama.cpp llama-server (1 T4), lm-eval GGUFChatLM"}
    for model in ("bf16", "awq", "q4km"):
        sub = items[items.model == model] if not items.empty else items
        for bench, col, metric in (("mmlu", "correct", "mmlu_acc"), ("hellaswag", "correct_norm", "hellaswag_acc_norm"),
                                   ("hellaswag", "correct", "hellaswag_acc"), ("gsm8k", "correct_strict", "gsm8k_strict"),
                                   ("gsm8k", "correct_flexible", "gsm8k_flexible"), ("gsm8k", "truncated", "gsm8k_truncation_rate")):
            x = sub[sub.bench == bench][col].dropna().astype(float) if not sub.empty else pd.Series(dtype=float)
            if len(x):
                rows.append({"model": model, "metric": metric, "value": x.mean(), "se_binomial": se(x.mean(), len(x)),
                             "n": len(x), "engine": engine[model], "source": f"data/benchmarks/{model}/"})
    # perplexity / KLD
    hb = json.loads((DATA / "ppl_kld/hf/bf16_hf_ppl.json").read_text())
    ha = json.loads((DATA / "ppl_kld/hf/awq_hf_ppl.json").read_text())
    ql = json.loads((DATA / "ppl_kld/llamacpp/q4km_llama_ppl_kld.json").read_text())
    fl = json.loads((DATA / "ppl_kld/llamacpp/f16_llama_ppl.json").read_text())
    hf = "HF transformers 5.21, FP16, all 2047 positions/window"
    lc = "llama.cpp llama-perplexity, positions 1025-2047/window"
    for model, metric, v, sev, src, eng in (
        ("bf16", "ppl_wikitext2", hb["ppl"], hb["ppl_se_windows"], "data/ppl_kld/hf/bf16_hf_ppl.json", hf),
        ("awq", "ppl_wikitext2", ha["ppl"], ha["ppl_se_windows"], "data/ppl_kld/hf/awq_hf_ppl.json", hf),
        ("awq", "ppl_ratio_vs_bf16", ha["ppl_ratio"], None, "data/ppl_kld/hf/awq_hf_ppl.json", hf),
        ("awq", "kld_mean_vs_bf16", ha["kld"]["mean"], None, "data/ppl_kld/hf/awq_hf_ppl.json", hf),
        ("awq", "kld_median_vs_bf16", ha["kld"]["median"], None, "data/ppl_kld/hf/awq_hf_ppl.json", hf),
        ("awq", "kld_p99_vs_bf16", ha["kld"]["p99"], None, "data/ppl_kld/hf/awq_hf_ppl.json", hf),
        ("awq", "top1_agreement_vs_bf16", ha["top1_agreement"], None, "data/ppl_kld/hf/awq_hf_ppl.json", hf),
        ("f16gguf", "ppl_wikitext2_second_halves", fl["final"]["ppl"], fl["final"]["err"],
         "data/ppl_kld/llamacpp/f16_llama_ppl.json", lc),
        ("q4km", "ppl_wikitext2_second_halves", ql["ppl"]["Mean PPL(Q)"]["value"], ql["ppl"]["Mean PPL(Q)"]["err"],
         "data/ppl_kld/llamacpp/q4km_llama_ppl_kld.json", lc),
        ("q4km", "ppl_ratio_vs_f16_as_reported_by_llamacpp", ql["ppl"]["Mean PPL(Q)/PPL(base)"]["value"],
         ql["ppl"]["Mean PPL(Q)/PPL(base)"]["err"], "data/ppl_kld/llamacpp/q4km_llama_ppl_kld.json",
         lc + " (base PPL from clipped uint16 log-probs, see 03_caveats.md)"),
        ("q4km", "ppl_ratio_vs_f16_perplexity_run", ql["ppl"]["Mean PPL(Q)"]["value"] / fl["final"]["ppl"], None,
         "q4km_llama_ppl_kld.json / f16_llama_ppl.json", lc),
        ("q4km", "kld_mean_vs_f16", ql["kld"]["Mean KLD"]["value"], ql["kld"]["Mean KLD"]["err"],
         "data/ppl_kld/llamacpp/q4km_llama_ppl_kld.json", lc),
        ("q4km", "kld_median_vs_f16", ql["kld"]["Median KLD"]["value"], None, "data/ppl_kld/llamacpp/q4km_llama_ppl_kld.json", lc),
        ("q4km", "kld_p99_vs_f16", ql["kld"]["99.0% KLD"]["value"], None, "data/ppl_kld/llamacpp/q4km_llama_ppl_kld.json", lc),
        ("q4km", "top1_agreement_vs_f16", ql["token_probability"]["Same top p"]["value"] / 100,
         ql["token_probability"]["Same top p"]["err"] / 100, "data/ppl_kld/llamacpp/q4km_llama_ppl_kld.json", lc),
    ):
        rows.append({"model": model, "metric": metric, "value": v, "se_binomial": sev, "n": None, "engine": eng,
                     "source": src})
    pd.DataFrame(rows).to_csv(TABLES / "headline_metrics.csv", index=False, float_format="%.6g")


LINE = re.compile(r"^\s*(\d+)\s+([\d.]+) ±\s+[\d.]+\s+(-?[\d.]+) ±\s+[\d.]+\s+(-?[\d.]+) ±\s+[\d.]+\s+([\d.]+) ±\s+[\d.]+ %"
                  r"\s+([\d.]+) ±\s+[\d.]+ %")


def per_window() -> pd.DataFrame:
    """One row per WikiText-2 window (= llama.cpp chunk): HF values computed from the per-token parquet,
    llama.cpp values de-accumulated from its running averages (printed with 4-5 decimals: the
    per-chunk values carry rounding errors up to ~k*1e-5, see 04_data_dictionary.md)."""
    b = pd.read_parquet(DATA / "ppl_kld/hf/bf16_hf_tokens.parquet")
    a = pd.read_parquet(DATA / "ppl_kld/hf/awq_hf_tokens.parquet")
    a["nll_bf16"] = b["nll"].values
    sh = a[a.pos >= 1025]  # llama.cpp scores targets 1025..2047 of each 2048-token chunk
    g, g2 = a.groupby("window"), sh.groupby("window")
    df = pd.DataFrame({
        "hf_bf16_ppl": np.exp(g.nll_bf16.mean()), "hf_awq_ppl": np.exp(g.nll.mean()),
        "hf_awq_kld_mean": g.kld.mean(), "hf_awq_kld_median": g.kld.median(), "hf_awq_top1_agreement": g.top1_match.mean(),
        "hf_bf16_ppl_2nd_half": np.exp(g2.nll_bf16.mean()), "hf_awq_ppl_2nd_half": np.exp(g2.nll.mean()),
        "hf_awq_kld_mean_2nd_half": g2.kld.mean(), "hf_awq_top1_agreement_2nd_half": g2.top1_match.mean()})
    df.index.name = "window"
    fl = json.loads((DATA / "ppl_kld/llamacpp/f16_llama_ppl.json").read_text())["chunk_running_ppl"]
    run = []
    for line in (DATA / "ppl_kld/llamacpp/ppl_q4km_kld.log").read_text().splitlines():
        mm = LINE.match(line)
        if mm:
            run.append([float(x) for x in mm.groups()])
    run = np.array(run)
    k = run[:, 0]

    def deacc(m: np.ndarray) -> np.ndarray:
        prev = np.concatenate([[0.0], m[:-1]])
        return k * m - (k - 1) * prev

    df["llama_f16_ppl_2nd_half"] = np.exp(deacc(np.log(np.array(fl))))
    df["llama_q4km_ppl_2nd_half"] = np.exp(deacc(np.log(run[:, 1])))
    df["llama_q4km_ln_ppl_ratio_vs_clipped_base"] = deacc(run[:, 2])
    df["llama_q4km_kld_mean"] = deacc(run[:, 3])
    df["llama_q4km_rms_dp_pct"] = np.sqrt(np.clip(deacc(run[:, 4] ** 2), 0, None))
    df["llama_q4km_same_top_pct"] = deacc(run[:, 5])
    df.to_csv(TABLES / "ppl_kld_per_window.csv", float_format="%.6g")
    # position profile (64-token bins) for the HF AWQ-vs-BF16 data
    a["bin"] = (a.pos // 64) * 64
    p = a.groupby("bin").agg(n=("kld", "size"), kld_mean=("kld", "mean"), kld_median=("kld", "median"),
                             top1_agreement=("top1_match", "mean"), nll_awq=("nll", "mean"), nll_bf16=("nll_bf16", "mean"))
    p.index.name = "pos_bin_start"
    p.to_csv(TABLES / "hf_awq_kld_by_position.csv", float_format="%.6g")
    return df


def storage() -> None:
    """Bytes and bits per weight per component, all three models."""
    rows = []
    hid, kv, mlp, L, V = 4096, 1024, 12800, 40, 100352
    shapes = {"attn_q": (hid, hid), "attn_k": (kv, hid), "attn_v": (kv, hid), "attn_output": (hid, hid),
              "ffn_gate": (mlp, hid), "ffn_up": (mlp, hid), "ffn_down": (hid, mlp)}
    for comp, (o, i) in shapes.items():
        n = o * i * L
        rows.append({"model": "bf16", "component": comp, "params": n, "bytes": 2 * n, "source": "theory (BF16)"})
        # compressed-tensors pack-quantized asym, group 128: int4 packed in int32, FP16 scale and int4 zero point
        # per group (zero points packed 8 per int32 along the output dim), int64 shape (2 values) per tensor
        byt = (o * i // 2 + (o * i // 128) * 2 + (o // 8) * (i // 128) * 4 + 16) * L
        rows.append({"model": "awq", "component": comp, "params": n, "bytes": byt,
                     "source": "theory (compressed-tensors layout), total checked against model.safetensors"})
    for comp, n in (("token_embd", V * hid), ("output_head", V * hid), ("norms", (2 * L + 1) * hid)):
        for model in ("bf16", "awq"):
            rows.append({"model": model, "component": comp, "params": n, "bytes": 2 * n, "source": "theory (16-bit)"})
    g = json.loads((DATA / "quantization/q4km/q4km_gguf_info.json").read_text())
    for comp, v in g["by_component"].items():
        rows.append({"model": "q4km", "component": comp, "params": v["elements"], "bytes": v["bytes"],
                     "source": "q4km_gguf_info.json", "types": json.dumps(g["types_per_component"].get(comp, {}))})
    df = pd.DataFrame(rows)
    df["bpw"] = df.bytes * 8 / df.params
    tot = df.groupby("model")[["params", "bytes"]].sum().reset_index()
    tot["component"], tot["bpw"] = "TOTAL", tot.bytes * 8 / tot.params
    awq_file = json.loads((DATA / "quantization/awq/awq_files.json").read_text())
    real = {f["file"]: f["bytes"] for f in awq_file["files"]}
    bf16_files = json.loads((DATA / "quantization/bf16/bf16_hf_files.json").read_text())["files"]
    real_bf16 = sum(f["size"] for f in bf16_files if f["file"].endswith(".safetensors"))
    tot["file_bytes_real"] = tot.model.map({"bf16": real_bf16, "awq": real["model.safetensors"],
                                            "q4km": g["file_bytes"]})
    tot["source"] = "sum of components; file_bytes_real = weight files on disk (headers + metadata included)"
    pd.concat([df, tot]).to_csv(TABLES / "storage_by_component.csv", index=False, float_format="%.6g")


def sessions() -> None:
    rows, tasks = [], []
    for rd in sorted((DATA / "sessions").iterdir()):
        rj = json.loads((rd / "run.json").read_text()) if (rd / "run.json").exists() else {}
        st = json.loads((rd / "status.json").read_text()) if (rd / "status.json").exists() else {}
        ends = [t.get("end_utc") for t in st.get("tasks", {}).values() if t.get("end_utc")]
        start = st.get("started_utc")
        wall = (pd.Timestamp(max(ends)) - pd.Timestamp(start)).total_seconds() if ends and start else None
        rows.append({"run": rd.name, "step": rj.get("step"), "kernel": rj.get("kernel_id"),
                     "kernel_version": rj.get("kernel_version"), "code_commit": (rj.get("code_commit") or "")[:10],
                     "accelerator": rj.get("accelerator") or "CPU", "overall": st.get("overall"),
                     "outcome_note": rj.get("outcome", ""), "started_utc": start, "wall_s": wall,
                     "used_for_final_data": rd.name in RUN.values()})
        for name, t in st.get("tasks", {}).items():
            tasks.append({"run": rd.name, "task": name, "state": t.get("state"), "seconds": t.get("seconds"),
                          "error": (t.get("error") or "")[:300].replace("\n", " ")})
    pd.DataFrame(rows).to_csv(TABLES / "sessions.csv", index=False)
    pd.DataFrame(tasks).to_csv(TABLES / "session_tasks.csv", index=False)


def runtime() -> None:
    """Load time and VRAM per (model, job)."""
    rows = []
    for model in ("bf16", "awq", "q4km"):
        for b in BENCHES:
            s = load_summary(model, b)
            if not s:
                continue
            after = s.get("gpu_mem_after_load") or {}
            pk = s.get("vram_peak_mib") or {}
            rows.append({"model": model, "job": b, "engine": "llama-server" if model == "q4km" else "vLLM",
                         "gpus_used": 1 if model != "bf16" else 2,
                         "load_s": s.get("load_s", s.get("server_start_s")), "lm_eval_s": s.get("seconds"),
                         "gpu0_after_load_mib": (after.get("gpu0") or {}).get("used_mib"),
                         "gpu1_after_load_mib": (after.get("gpu1") or {}).get("used_mib"),
                         "gpu0_peak_mib": pk.get("0"), "gpu1_peak_mib": pk.get("1")})
    for name in ("bf16", "awq"):
        h = json.loads((DATA / f"ppl_kld/hf/{name}_hf_ppl.json").read_text())
        rows.append({"model": name, "job": "hf_ppl", "engine": "HF transformers (layers split 20/20 over 2 GPUs)",
                     "gpus_used": 2, "load_s": h.get("load_s"), "lm_eval_s": h.get("forward_s"),
                     "gpu0_peak_mib": h["vram_peak_mib"]["gpu0"], "gpu1_peak_mib": h["vram_peak_mib"]["gpu1"]})
    pd.DataFrame(rows).to_csv(TABLES / "runtime_vram.csv", index=False)


def answer_agreement(items: pd.DataFrame) -> None:
    """Pairwise per-item agreement between models (same items, same prompts)."""
    rows = []
    for bench, col in (("mmlu", "correct"), ("hellaswag", "correct_norm"), ("gsm8k", "correct_strict")):
        w = items[items.bench == bench].pivot_table(index=["task", "doc_id"], columns="model", values=col)
        ms = [m for m in ("bf16", "awq", "q4km") if m in w.columns]
        for i, x in enumerate(ms):
            for y in ms[i + 1:]:
                p = w[[x, y]].dropna()
                rows.append({"bench": bench, "model_a": x, "model_b": y, "n": len(p),
                             "both_correct": int(((p[x] == 1) & (p[y] == 1)).sum()),
                             "a_only": int(((p[x] == 1) & (p[y] == 0)).sum()),
                             "b_only": int(((p[x] == 0) & (p[y] == 1)).sum()),
                             "both_wrong": int(((p[x] == 0) & (p[y] == 0)).sum())})
    pd.DataFrame(rows).to_csv(TABLES / "answer_agreement.csv", index=False)


def prompt_identity(items: pd.DataFrame) -> dict:
    """Same prompt text for every model? (lm-eval prompt_hash per item)."""
    out = {}
    for bench in ("mmlu", "hellaswag", "gsm8k"):
        w = items[items.bench == bench].pivot_table(index=["task", "doc_id"], columns="model", values="prompt_hash",
                                                    aggfunc="first")
        ms = list(w.columns)
        out[bench] = {"models": ms, "items": len(w),
                      "identical_prompt_hash_all_models": int((w.nunique(axis=1) == 1).sum())}
    return out


def main() -> None:
    copy_raw()
    TABLES.mkdir(parents=True, exist_ok=True)
    items = benchmark_items()
    mmlu_by_subject(items)
    headline(items)
    per_window()
    storage()
    sessions()
    runtime()
    answer_agreement(items)
    st = {"missing_inputs": missing, "prompt_identity": prompt_identity(items),
          "models_with_benchmarks": sorted(items.model.unique().tolist()), "runs_used": RUN}
    (TABLES / "pack_status.json").write_text(json.dumps(st, indent=1))
    print(json.dumps(st, indent=1))


if __name__ == "__main__":
    main()
