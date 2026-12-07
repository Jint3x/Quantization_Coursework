"""Step 3 entry point: Kaggle CPU preparation session.

Output layout (kernel output = /kaggle/working):
  small/  -> copied into the GitHub repo (data/, runs/<...>/output/)
  cache/  -> stays on Kaggle; mounted by later notebooks via kernel_sources
"""
from __future__ import annotations

import logging
from pathlib import Path

from .. import artifacts, data_prep, env
from ..config import load_config
from ..runlog import Runner, setup_logging

log = logging.getLogger("quantlab")


def main(out_root: Path, repo_dir: Path) -> None:
    small, cache = out_root / "small", out_root / "cache"
    for d in (small / "data" / "manifests", small / "data" / "calibration", small / "data" / "wikitext", cache):
        d.mkdir(parents=True, exist_ok=True)
    setup_logging(small)
    cfg = load_config()
    (small / "experiment.yaml").write_text((repo_dir / "config" / "experiment.yaml").read_text())
    r = Runner(small, "03_prep_cpu")

    r.task("environment", env.snapshot, small / "env", repo_dir)
    tok = r.task("tokenizer", data_prep.load_tokenizer, cfg, required=True)
    r.task("wikitext", data_prep.build_wikitext, cfg, tok, small / "data" / "wikitext")
    r.task("benchmarks", data_prep.build_benchmarks, cfg, small / "data" / "manifests")
    ev = r.task("eval_ngrams", data_prep.eval_ngrams, cfg,
                int(cfg["quantization"]["awq"]["calibration"]["overlap_ngram_words"]))
    if ev is not None:
        r.task("calibration", data_prep.build_calibration, cfg, tok, small / "data" / "calibration", ev)
    if cfg["prep"]["cache_bf16_weights"]:
        r.task("bf16_weights", artifacts.cache_bf16_weights, cfg, cache, small)
    r.task("llama_cpp", artifacts.build_llama_cpp, cfg, cache, small)
    r.finish()
    log.info("done: %s", r.status.get("overall"))
