# Analysis pack: Granite 4.2 8B, BF16 vs AWQ W4A16 vs GGUF Q4_K_M

This folder is the **self-contained hand-off** for the analysis of the project: every final measurement
(raw files copied from the Kaggle run folders), aligned tables derived from them, and the context needed
to interpret them. An agent should be able to do the analysis, build the diagrams and explain what happened
**from this folder alone**; the rest of the repository (`runs/`, `src/`, `JOURNAL.md`, `docs/`) is the full
record behind it and is referenced only for provenance.

## Read in this order

| File | What it gives you |
|---|---|
| `README.md` (this) | goal, status, headline numbers, folder map, writing rules |
| `01_setup_and_methods.md` | the model, the two quantizations, hardware, software, every evaluation protocol, metric formulas |
| `02_history.md` | condensed timeline of everything that was run, what failed and why, what each failure shows |
| `03_caveats.md` | **what may and may not be compared**, known biases, open questions. Read before drawing any conclusion |
| `04_data_dictionary.md` | every file in `data/` and `tables/`: meaning, columns, units, source run |
| `05_replication.md` | how the data were produced and how to reproduce them (Kaggle kernels, commits, commands) |
| `build_pack.py` | regenerates `data/` and `tables/` from `runs/` (re-run after the AWQ benchmarks arrive) |

## Published models

- AWQ: https://huggingface.co/Jint3x/granite-4.2-8b-AWQ-W4A16
- Q4_K_M: https://huggingface.co/Jint3x/granite-4.2-8b-Q4_K_M-GGUF

The uploaded files are byte-identical (SHA-256) to the ones evaluated here (`models/*/hf_upload.json` in the repo root).

## The experiment in one paragraph

`ibm-granite/granite-4.2-8b` (dense 8.8 B-parameter decoder, revision `a704214`) is compared in three forms:
**`bf16`** the original weights (run as FP16 because the T4 has no BF16), **`awq`** AWQ W4A16, group 128,
asymmetric, calibrated on 256 × ≤1024-token diverse mix (llm-compressor, compressed-tensors format),
and **`q4km`** GGUF Q4_K_M made by llama.cpp **without any calibration data** (no imatrix). All quantization
and evaluation ran on Kaggle, 2× NVIDIA T4. Metrics: WikiText-2 perplexity, exact full-vocabulary KL divergence
against the original, MMLU (1140 questions, 5-shot), HellaSwag (1000, 0-shot), GSM8K (250, 8-shot CoT, greedy,
≤ 500 tokens), plus storage, bits per weight, VRAM, load time and the cost of quantizing. **No speed or power
benchmarks** (owner decision D27).

## Status (2026-12-08, ~16:30 UTC): all measurements complete

| Part | bf16 | awq | q4km |
|---|---|---|---|
| Quantization artifacts + storage stats | done | done | done |
| Perplexity / KLD | done (HF) | done (HF) | done (llama.cpp) |
| MMLU / HellaSwag / GSM8K | done | done | done |

No inputs are missing (`tables/pack_status.json`). The AWQ HellaSwag and GSM8K scores repeat those of the
cancelled run 1 exactly (deterministic greedy / log-likelihood scoring in vLLM).

## Headline numbers (from `tables/headline_metrics.csv`)

| | bf16 | awq | q4km |
|---|---|---|---|
| MMLU 5-shot acc (n=1140, SE ≈ 1.4 pp) | 69.82 % | 67.81 % | 68.25 % |
| HellaSwag acc_norm (n=1000, SE ≈ 1.4 pp) | 74.6 % | 74.0 % | 73.9 % |
| GSM8K strict / flexible (n=250, SE ≈ 2.6 pp) | 80.0 / 79.6 % | 73.6 / 76.8 % | 75.6 / 77.6 % |
| GSM8K answers cut at 500 tokens | 22.0 % | 25.6 % | 24.0 % |
| WikiText-2 PPL, HF, all positions | 20.754 | 21.355 (×1.029) | n/a (no HF loader) |
| WikiText-2 PPL, positions 1025–2047 only | 22.21 (HF) / 22.15 (llama.cpp F16 GGUF) | 22.40 (HF, ×1.009) | 21.28 (llama.cpp, ×0.961 vs F16) |
| Mean KLD vs original (nats/token) | – | 0.319 all positions, 0.399 on 1025–2047 | 0.324 (1025–2047) |
| Median / p99 KLD | – | 0.062 / 6.47 | 0.041 / 8.15 |
| Top-1 token agreement with original | – | 81.7 % | 84.2 % |
| Weight file size | 17.58 GB | 5.79 GB (32.9 %) | 5.35 GB (30.4 %) |
| Bits per weight (all parameters) | 16 | 5.26 | 4.86 |
| GPUs needed (T4, 15 GiB) | 2 | 1 | 1 |

The two KLD columns come from **different engines and references**; the Q4_K_M PPL ratio printed by llama.cpp
(1.002) is biased by its 16-bit clipped reference, so use ×0.961 (see `03_caveats.md` §2).

## Folder map

```
analysis_pack/
  data/                      raw copies (unchanged files from runs/; source run named in 04_data_dictionary.md)
    inputs/                  exact evaluation items, WikiText-2 token ids, AWQ calibration set + overlap check
    config/                  experiment.yaml (all settings), versions.yaml (every pinned version and hash)
    quantization/{bf16,awq,q4km}/   checkpoints' files/hashes, AWQ run log data, GGUF per-tensor info
    ppl_kld/hf/              HF perplexity + KLD summaries and PER-TOKEN parquet (288,627 rows each)
    ppl_kld/llamacpp/        llama-perplexity summaries + logs (Q4_K_M vs F16 GGUF)
    benchmarks/{bf16,awq,q4km}/     lm-eval results, every logged sample, summaries, VRAM traces
    sessions/<run>/          run.json + status.json of EVERY Kaggle session (including failed/cancelled)
  tables/                    derived, aligned tables (made by build_pack.py; see 04_data_dictionary.md)
```

## Rules for whoever writes the analysis

- The coursework prose is **Bulgarian**; all text inside diagrams (titles, axes, legends) is **English**.
  Formulas in LaTeX.
- Benchmark subsets are small: state the standard error, and do not call a difference significant unless a
  paired test on the per-item data (`tables/benchmark_items.csv.gz`, `tables/answer_agreement.csv`) says so.
- Perplexity and KLD are the sensitive metrics; but each number is tied to an engine and a set of scored
  positions. Always say which (see `03_caveats.md`).
- The coursework theory sections this data should illustrate (owner's draft): §2.1 why quantize (size, VRAM,
  KV cache), §2.2.3–2.2.6 scale / zero point / asymmetric / group granularity, §2.2.9 calibration (AWQ vs
  data-free Q4_K_M), §2.2.10 mixed precision (Q4_K_M's Q4_K/Q6_K recipe), §2.2.12 memory- vs compute-bound
  (only qualitatively: no speed data), §2.2.13 formats (GGUF vs compressed-tensors), §2.2.1 FP16 range limits
  (the AWQ FP16 overflow, D21).
