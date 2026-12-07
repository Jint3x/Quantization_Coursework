"""Step 3: build every fixed input of the experiment.

- WikiText-2 test token IDs + window layout (perplexity / KL divergence)
- frozen benchmark subsets (MMLU, HellaSwag, GSM8K) with indices for lm-eval
- AWQ calibration mix with a 13-gram contamination check against all eval sets

All randomness comes from `project.seed`; all sources are pinned revisions.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import statistics
from pathlib import Path

import numpy as np

from .hfdata import list_files, read_rows

log = logging.getLogger("quantlab")
WORD_RE = re.compile(r"\w+", re.UNICODE)


# ----------------------------------------------------------------- helpers
def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_jsonl(path: Path, rows: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return sha256_file(path)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    w = WORD_RE.findall(text.lower())
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def load_tokenizer(cfg: dict):
    from transformers import AutoTokenizer  # noqa: PLC0415

    m = cfg["model"]
    return AutoTokenizer.from_pretrained(m["hf_id"], revision=m["revision"])


# ----------------------------------------------------------------- WikiText
def build_wikitext(cfg: dict, tok, out: Path) -> dict:
    p = cfg["evaluation"]["perplexity"]
    rows = read_rows(p["dataset"], p["revision"], p["file"])
    text = p["join"].join(r["text"] for r in rows)
    ids = tok(text, add_special_tokens=False)["input_ids"]
    arr = np.asarray(ids, dtype=np.uint32)
    w = int(p["window"])
    n_windows = len(arr) // w
    np.save(out / "wikitext2_test_tokens.npy", arr)
    manifest = {
        "dataset": p["dataset"], "revision": p["revision"], "file": p["file"],
        "rows": len(rows), "characters": len(text), "text_sha256": sha256_bytes(text.encode("utf-8")),
        "tokenizer": cfg["model"]["hf_id"], "tokenizer_revision": cfg["model"]["revision"],
        "n_tokens": int(len(arr)), "window": w, "n_windows": int(n_windows),
        "prepend_bos": p["prepend_bos"],
        "scored_tokens": int(n_windows * (w - 1)),
        "dropped_tail_tokens": int(len(arr) - n_windows * w),
        "window_layout": "window k = tokens[k*window:(k+1)*window]; token 0 of each window is context only",
        "tokens_file": "wikitext2_test_tokens.npy", "tokens_sha256": sha256_bytes(arr.tobytes()),
    }
    write_json(out / "wikitext2_manifest.json", manifest)
    return {k: manifest[k] for k in ("n_tokens", "n_windows", "scored_tokens")}


# ----------------------------------------------------------------- benchmarks
def build_benchmarks(cfg: dict, out: Path) -> dict:
    b = cfg["evaluation"]["benchmarks"]
    rng = np.random.default_rng(cfg["project"]["seed"])
    samples: dict[str, list[int]] = {}
    files: dict[str, str] = {}

    # MMLU: per subject, `per_subject` random test questions; 5-shot examples = dev split
    mm = b["mmlu"]
    subjects = sorted({f.split("/")[0] for f in list_files(mm["dataset"], mm["revision"])
                       if f.endswith("test-00000-of-00001.parquet") and not f.startswith(("all/", "auxiliary"))})
    items, dev_items = [], []
    for s in subjects:
        test = read_rows(mm["dataset"], mm["revision"], f"{s}/test-00000-of-00001.parquet")
        idx = sorted(rng.choice(len(test), size=min(mm["per_subject"], len(test)), replace=False).tolist())
        samples[f"mmlu_{s}"] = idx
        for i in idx:
            r = test[i]
            items.append({"task": f"mmlu_{s}", "subject": s, "index": i, "question": r["question"],
                          "choices": r["choices"], "answer": r["answer"]})
        for r in read_rows(mm["dataset"], mm["revision"], f"{s}/dev-00000-of-00001.parquet"):
            dev_items.append({"subject": s, "index": r["_row"], "question": r["question"],
                              "choices": r["choices"], "answer": r["answer"]})
    files["mmlu_subset.jsonl"] = write_jsonl(out / "mmlu_subset.jsonl", items)
    files["mmlu_dev_fewshot.jsonl"] = write_jsonl(out / "mmlu_dev_fewshot.jsonl", dev_items)

    # HellaSwag: validation split
    hs = b["hellaswag"]
    val = read_rows(hs["dataset"], hs["revision"], "data/validation-00000-of-00001.parquet")
    idx = sorted(rng.choice(len(val), size=hs["limit"], replace=False).tolist())
    samples["hellaswag"] = idx
    files["hellaswag_subset.jsonl"] = write_jsonl(out / "hellaswag_subset.jsonl", [
        {"task": "hellaswag", "index": i, "ind": val[i]["ind"], "activity_label": val[i]["activity_label"],
         "ctx": val[i]["ctx"], "endings": val[i]["endings"], "label": val[i]["label"]} for i in idx])

    # GSM8K: test split
    gs = b["gsm8k"]
    test = read_rows(gs["dataset"], gs["revision"], "main/test-00000-of-00001.parquet")
    idx = sorted(rng.choice(len(test), size=gs["limit"], replace=False).tolist())
    samples["gsm8k"] = idx
    files["gsm8k_subset.jsonl"] = write_jsonl(out / "gsm8k_subset.jsonl", [
        {"task": "gsm8k", "index": i, "question": test[i]["question"], "answer": test[i]["answer"]} for i in idx])

    write_json(out / "lm_eval_samples.json", samples)
    files["lm_eval_samples.json"] = sha256_file(out / "lm_eval_samples.json")
    summary = {"mmlu_subjects": len(subjects), "mmlu_questions": len(items),
               "mmlu_dev_examples": len(dev_items), "hellaswag": len(samples["hellaswag"]),
               "gsm8k": len(samples["gsm8k"]), "seed": cfg["project"]["seed"]}
    write_json(out / "manifest.json", {"summary": summary, "files_sha256": files,
                                       "revisions": {k: b[k]["revision"] for k in ("mmlu", "hellaswag", "gsm8k")},
                                       "note": "indices are row positions in the pinned parquet files "
                                               "(per-subject test file for MMLU)"})
    return summary


# ----------------------------------------------------------------- eval n-grams
def eval_ngrams(cfg: dict, n: int) -> dict[str, set]:
    """13-gram sets of every full evaluation split (not only our subsets)."""
    e = cfg["evaluation"]
    b = e["benchmarks"]
    sets: dict[str, set] = {}
    p = e["perplexity"]
    sets["wikitext2_test"] = ngrams("\n\n".join(r["text"] for r in read_rows(p["dataset"], p["revision"], p["file"])), n)
    mm = b["mmlu"]
    s = set()
    for split in ("all/test-00000-of-00001.parquet", "all/dev-00000-of-00001.parquet"):
        for r in read_rows(mm["dataset"], mm["revision"], split):
            s |= ngrams(r["question"] + " " + " ".join(r["choices"]), n)
    sets["mmlu_test_dev"] = s
    s = set()
    for r in read_rows(b["hellaswag"]["dataset"], b["hellaswag"]["revision"], "data/validation-00000-of-00001.parquet"):
        s |= ngrams(r["ctx"] + " " + " ".join(r["endings"]), n)
    sets["hellaswag_validation"] = s
    s = set()
    for r in read_rows(b["gsm8k"]["dataset"], b["gsm8k"]["revision"], "main/test-00000-of-00001.parquet"):
        s |= ngrams(r["question"] + " " + r["answer"], n)
    sets["gsm8k_test"] = s
    log.info("eval n-gram sets: %s", {k: len(v) for k, v in sets.items()})
    return sets


# ----------------------------------------------------------------- calibration
def _candidates(src: dict) -> list[tuple[dict, str, list[dict] | None, str]]:
    """Return (row, plain_text_for_overlap, messages_or_None, language) tuples."""
    name = src["name"]
    out = []
    if name == "multilingual_web":
        return out  # handled per language
    rows = read_rows(src["dataset"], src["revision"], src["file"], src["row_groups"])
    for r in rows:
        if name == "chat":
            msgs = [{"role": m["role"], "content": m["content"]} for m in r["messages"]]
        elif name == "math_reasoning":
            if r["source"] in src.get("exclude_sources", []):
                continue
            msgs = [{"role": "user", "content": r["problem"]}, {"role": "assistant", "content": r["solution"]}]
        elif name == "code":
            msgs = [{"role": "user", "content": r["instruction"]}, {"role": "assistant", "content": r["response"]}]
        elif name == "english_web":
            out.append((r, r["text"], None, "en"))
            continue
        else:
            raise ValueError(name)
        out.append((r, "\n".join(m["content"] for m in msgs), msgs, "en"))
    return out


def build_calibration(cfg: dict, tok, out: Path, eval_sets: dict[str, set]) -> dict:
    c = cfg["quantization"]["awq"]["calibration"]
    n = int(c["overlap_ngram_words"])
    max_len, min_tok = int(c["max_seq_len"]), int(c["min_tokens"])
    seed = int(c["shuffle_seed"])
    samples, report = [], {}

    def take(src_name, dataset, revision, file, cands, count, fmt, sub_seed):
        rng = np.random.default_rng(sub_seed)
        order = rng.permutation(len(cands))
        rep = {"candidates": len(cands), "too_short": 0, "overlap": [], "taken": 0}
        for k in order:
            if rep["taken"] >= count:
                break
            row, plain, msgs, lang = cands[k]
            hits = {name: len(ngrams(plain, n) & s) for name, s in eval_sets.items()}
            if any(hits.values()):
                rep["overlap"].append({"row": row["_row"], "hits": {k2: v for k2, v in hits.items() if v}})
                continue
            text = tok.apply_chat_template(msgs, tokenize=False, enable_thinking=False) if fmt == "chat_template" else plain
            ids = tok(text, add_special_tokens=False)["input_ids"]
            if len(ids) < min_tok:
                rep["too_short"] += 1
                continue
            used = ids[:max_len]
            samples.append({
                "id": f"{src_name}-{len(samples):03d}", "source": src_name, "language": lang,
                "dataset": dataset, "revision": revision, "file": file, "row": row["_row"],
                "format": fmt, "n_tokens_full": len(ids), "n_tokens_used": len(used),
                "truncated": len(ids) > max_len, "text": tok.decode(used), "input_ids": used,
            })
            rep["taken"] += 1
        if rep["taken"] < count:
            raise RuntimeError(f"{src_name}: only {rep['taken']} of {count} samples available")
        return rep

    for i, src in enumerate(c["mix"]):
        if src["name"] == "multilingual_web":
            for j, (lang, spec) in enumerate(src["files"].items()):
                rows = read_rows(src["dataset"], src["revision"], spec["file"], src["row_groups"])
                cands = [(r, r["text"], None, lang) for r in rows]
                report[f"multilingual_web/{lang}"] = take(
                    "multilingual_web", src["dataset"], src["revision"], spec["file"], cands,
                    spec["count"], "raw", seed + 100 * (i + 1) + j)
        else:
            report[src["name"]] = take(src["name"], src["dataset"], src["revision"], src["file"],
                                       _candidates(src), src["count"], src["format"], seed + 100 * (i + 1))

    sha = write_jsonl(out / "calibration.jsonl", samples)
    lens = [s["n_tokens_used"] for s in samples]
    by_src = {}
    for s in samples:
        d = by_src.setdefault(s["source"], {"count": 0, "tokens": 0, "truncated": 0})
        d["count"] += 1
        d["tokens"] += s["n_tokens_used"]
        d["truncated"] += int(s["truncated"])
    stats = {
        "num_samples": len(samples), "max_seq_len": max_len, "total_tokens": int(sum(lens)),
        "tokens_mean": round(statistics.mean(lens), 1), "tokens_median": statistics.median(lens),
        "tokens_min": min(lens), "tokens_max": max(lens), "truncated": sum(s["truncated"] for s in samples),
        "by_source": by_src, "calibration_sha256": sha,
    }
    write_json(out / "stats.json", stats)
    write_json(out / "overlap_report.json", {
        "ngram_words": n, "eval_ngram_set_sizes": {k: len(v) for k, v in eval_sets.items()},
        "per_source": report,
        "note": "candidates sharing any 13-word sequence with an evaluation split were skipped",
    })
    return {k: stats[k] for k in ("num_samples", "total_tokens", "tokens_mean", "truncated")}
