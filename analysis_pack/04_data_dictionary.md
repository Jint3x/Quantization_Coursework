# 04 — Data dictionary

`data/` holds unchanged copies of files written by the Kaggle sessions (source run in brackets).
`tables/` holds tables derived from them by `build_pack.py`.

Conventions:
- Log-likelihoods, NLL and KLD are in **nats** (natural log).
- Accuracies are fractions in 0..1.
- Sizes are in bytes. MiB = 2^20 B; GB = 10^9 B.
- Model ids are `bf16` (the original, run in FP16), `awq` and `q4km`; `f16gguf` is the llama.cpp F16 reference.

## tables/ (derived)

### headline_metrics.csv
One row per (model, metric).

| Column | Meaning |
|---|---|
| model | model id |
| metric | the metric (list below) |
| value | the value |
| se_binomial | for accuracies $\sqrt{p(1-p)/n}$; for PPL the reported error (HF: standard error over windows; llama.cpp: its own ±) |
| n | number of items |
| engine | the engine that produced the number |
| source | the file it comes from |

Metrics:
- `mmlu_acc`, `hellaswag_acc_norm`, `hellaswag_acc`, `gsm8k_strict`, `gsm8k_flexible`, `gsm8k_truncation_rate`;
- `ppl_wikitext2` (HF, all positions), `ppl_wikitext2_second_halves` (llama.cpp);
- `ppl_ratio_vs_bf16`;
- `ppl_ratio_vs_f16_as_reported_by_llamacpp` (biased, see 03 §2), `ppl_ratio_vs_f16_perplexity_run` (use this one);
- `kld_mean_*`, `kld_median_*`, `kld_p99_*`, `top1_agreement_*`.

### benchmark_items.csv.gz
One row per (model, item); the items are the same for every model. Key: `(model, task, doc_id)`.

| Column | Meaning |
|---|---|
| bench | `mmlu`, `hellaswag` or `gsm8k` |
| task | lm-eval task (`mmlu_<subject>`, `hellaswag`, `gsm8k_cot`) |
| doc_id | row index in the pinned dataset file (same as `data/inputs/manifests/*_subset.jsonl` → `index`) |
| gold | correct choice index (MMLU / HellaSwag) |
| pred | argmax of the raw log-likelihoods |
| correct | 1 if `pred == gold` (MMLU accuracy, HellaSwag `acc`) |
| pred_norm, correct_norm | HellaSwag only: argmax of log-likelihood ÷ length of the ending in characters, and its correctness (`acc_norm`, the headline HellaSwag metric) |
| loglik | JSON list of the log-likelihood of each choice (5 decimals) |
| prompt_hash | lm-eval's hash of the prompt (identical across models) |
| gold_answer, response | GSM8K: reference number; the full generated text |
| extracted_strict, extracted_flexible | GSM8K: answer extracted by the "The answer is N" regex and by the last number in the response |
| correct_strict, correct_flexible | GSM8K: exact match of each extraction |
| truncated, finish_reason | GSM8K: `truncated=True` when generation stopped at 500 tokens (`finish_reason="length"`) |
| completion_tokens, prompt_tokens | GSM8K: generated and prompt length in tokens |

The per-item lm-eval scores agree with the lm-eval aggregates exactly; `build_pack.py` checks
`pred == gold ⇔ correct`.

### mmlu_by_subject.csv
Accuracy per MMLU subject (rows) and model (columns), with n = 20 per subject.

### answer_agreement.csv
For every pair of models and every benchmark: how many items both got right, only A got right, only B got
right, or both got wrong. The discordant pair (`a_only`, `b_only`) is what McNemar's test needs.
HellaSwag uses acc_norm; GSM8K uses strict.

### ppl_kld_per_window.csv
One row per WikiText-2 window, 0..140. Window k is tokens [2048k, 2048k+2048) of
`wikitext2_test_tokens.npy`. llama.cpp's "chunk k+1" is the same token range.

| Column | Meaning |
|---|---|
| hf_bf16_ppl, hf_awq_ppl | HF PPL of the window, positions 1–2047 |
| hf_awq_kld_mean / _median | KL(P_bf16 ‖ P_awq) over the window's positions |
| hf_awq_top1_agreement | share of positions where both models' top-1 token is the same |
| *_2nd_half | the same, restricted to targets 1025–2047, the positions llama.cpp scores |
| llama_f16_ppl_2nd_half | F16 GGUF PPL of the chunk, from `f16_llama_ppl.json` |
| llama_q4km_ppl_2nd_half | Q4_K_M PPL of the chunk |
| llama_q4km_kld_mean | mean KL(P_f16 ‖ P_q4km) of the chunk |
| llama_q4km_same_top_pct | top-1 agreement, % |
| llama_q4km_rms_dp_pct | RMS of the change in the correct token's probability, % |
| llama_q4km_ln_ppl_ratio_vs_clipped_base | ln PPL(Q)/PPL(base) as llama.cpp computes it (biased base, 03 §2) |

How the llama.cpp per-chunk values are obtained: llama.cpp prints only running averages over chunks
1..k. Since every chunk has the same number of tokens, the per-chunk value is

$$x_k = k\,m_k-(k-1)\,m_{k-1}$$

applied to the logarithm for the PPL columns and to the mean square for RMS. The printed values have 4–5
decimals, so the error of $x_k$ grows up to about $k\cdot10^{-4}$ for the KLD columns (≤ 0.014 at
k = 141) and is about $k\cdot10^{-4}/\mathrm{PPL}$ in ln PPL. The averages over all chunks are exact
(they equal llama.cpp's final values).

### hf_awq_kld_by_position.csv
AWQ vs BF16 (HF), grouped by position in the window in bins of 64.

| Column | Meaning |
|---|---|
| n | tokens in the bin |
| kld_mean, kld_median | KLD statistics of the bin |
| top1_agreement | top-1 agreement in the bin |
| nll_awq, nll_bf16 | mean NLL of each model in the bin |

### storage_by_component.csv
Rows: `model × component`, plus one `TOTAL` row per model.

| Column | Meaning |
|---|---|
| params | elements in the component |
| bytes | storage bytes of the component |
| bpw | `bytes·8/params` |
| types | Q4_K_M only: GGUF tensor types used in the component |
| file_bytes_real | TOTAL rows: real size of the weight files |

- **Components:** `attn_q`, `attn_k`, `attn_v`, `attn_output`, `ffn_gate`, `ffn_up`, `ffn_down`
  (×40 layers), `token_embd`, `output_head` (lm_head), `norms`.
- **bf16:** 2 bytes per parameter.
- **awq:** the compressed-tensors pack-quantized layout per Linear:
  - `weight_packed` int32 [out, in/8];
  - `weight_scale` FP16 [out, in/128];
  - `weight_zero_point` int32 [out/8, in/128];
  - `weight_shape` int64 [2].

  Embeddings, lm_head and norms are FP16. The sum is 139,592 B below the real `model.safetensors`
  (the JSON header).
- **q4km:** taken from the GGUF itself (`q4km_gguf_info.json`); the sum is 3,571,872 B below the file
  size (GGUF metadata, tokenizer and alignment).

### runtime_vram.csv
One row per (model, job).

| Column | Meaning |
|---|---|
| engine, gpus_used | where the job ran |
| load_s | engine start incl. model load (vLLM includes torch.compile and CUDA graphs) |
| lm_eval_s | time of the lm-eval call (for `hf_ppl`: the forward passes) |
| gpu*_after_load_mib | used VRAM per GPU after load |
| gpu*_peak_mib | peak used VRAM per GPU, from `nvidia-smi` sampling |

See 03 §8 on what these include.

### sessions.csv, session_tasks.csv
- `sessions.csv`: every Kaggle session of the project (including cancelled and failed ones).
  Columns: step, kernel and version, code commit, overall state, the note written at the time
  (`outcome_note`), wall time, and whether its outputs are part of the final data.
- `session_tasks.csv`: every task of every session, with state, seconds and the first 300 characters
  of the error.

### pack_status.json
- Inputs still missing (the AWQ benchmarks until fetched).
- The prompt-identity check.
- The run folders used for the final data.

## data/inputs/

| File | Content |
|---|---|
| `manifests/mmlu_subset.jsonl` | 1140 MMLU test questions: `task`, `subject`, `index` (row in the pinned parquet), `question`, `choices`, `answer` (0–3) |
| `manifests/mmlu_dev_fewshot.jsonl` | the 285 dev examples used as 5-shot context |
| `manifests/hellaswag_subset.jsonl` | 1000 HellaSwag validation items |
| `manifests/gsm8k_subset.jsonl` | 250 GSM8K test problems with reference solutions |
| `manifests/lm_eval_samples.json` | `{lm-eval task: [row indices]}`, passed to lm-eval as `samples=` |
| `manifests/manifest.json` | counts, seed, SHA-256 of the files, dataset revisions |
| `wikitext/wikitext2_test_tokens.npy` | int array of 289,409 token ids (Granite tokenizer, no BOS) |
| `wikitext/wikitext2_manifest.json` | how the ids were made and windowed, with checksums |
| `calibration/calibration.jsonl` | the 256 AWQ calibration samples: source, dataset, revision, row, format (chat template / plain), token counts, truncation, `text` |
| `calibration/stats.json` | token counts by source |
| `calibration/overlap_report.json` | 13-gram overlap check against every evaluation set (0 overlaps) |

## data/quantization/

| File | Content |
|---|---|
| `bf16/bf16_hf_files.json` | files and sizes of the original checkpoint (revision pinned, LFS verified) |
| `awq/awq_files.json` | every file of the AWQ checkpoint with bytes and SHA-256 |
| `awq/awq_quantize.json` | the AWQ job's record (keys below) |
| `awq/awq_layers.jsonl` | one line per subgraph (1 = embeddings, 2..41 = decoder layers 0..39), keys below |
| `awq/awq_memory.csv` | every 15 s: RSS, available RAM, allocated / reserved VRAM per GPU (GiB) |
| `q4km/q4km_gguf_info.json` | file bytes, tensor count, overall bpw, `by_component`, `by_type`, `types_per_component`, GGUF `metadata`, and `tensors` (name, type, shape, elements, bytes, bpw for each of the 363 tensors) |
| `q4km/bf16_gguf_info.json`, `f16_gguf_info.json` | the same for the intermediate BF16 GGUF (input to `llama-quantize`) and the F16 reference |
| `q4km/gguf_files.json` | SHA-256 of the Q4_K_M and the intermediates |
| `q4km/quantize_q4km.log` | `llama-quantize` output: per-tensor type decisions and timing |

`awq_quantize.json` keys:
- `versions`, `args`, `recipe`, `quantization_config` (as saved in config.json), `patch` (the FP32 loss);
- `calibration` (counts by source);
- `load_s`, `oneshot_s`, `save_s`, `job_s`;
- `vram_peak_gib`, `max_rss_gib`, `min_mem_available_gib`;
- `loss_stats` (2400 loss calls, non-finite counts, max |activation|);
- `projection` (time forecast after 5 subgraphs);
- `error_metrics`: 120 entries, one per (layer, AWQ mapping), with `layer_name` (the smoothed norm or
  linear), `parent_name`, `initial_error`, `best_error` and `reduction = best/initial`. The mappings are
  input_layernorm→q/k/v, post_attention_layernorm→gate/up and up→down; v→o is skipped for GQA.
  - Both errors are the MSE of the parent module's output on the calibration data with the
    4-bit-quantized weights, against the FP16 output.
  - `initial_error` is the **first of the 20 grid candidates**: ratio 0. With `duo_scaling=True` that is
    $s\propto 1/\overline{|W|}$, not plain round-to-nearest (llm-compressor 0.15.0 source,
    `modifiers/transform/awq/base.py`).
  - `best_error` is the best candidate of the grid $s=\overline{|x|}^{\alpha}/\overline{|W|}^{1-\alpha}$,
    $\alpha\in\{0,\tfrac1{19},\dots,1\}$.
  - So `reduction` is measured relative to that first candidate, not to RTN. No plain-RTN error was recorded.

`awq_layers.jsonl` keys: `subgraph`, `smoothing_s`, `subgraph_s`, `elapsed_s`, `rss_gib`,
`mem_available_gib`, `vram{cuda0,cuda1}{alloc,reserved,peak}_gib`, `loss_calls_so_far`,
`nonfinite_ref_so_far`.

## data/ppl_kld/

### hf/bf16_hf_ppl.json, hf/awq_hf_ppl.json (run `2026-12-08_06_eval_hfppl_4`)

Summary fields:
- `ppl`, `nll_mean`, `scored_tokens` (288,627), `ppl_per_window` (141 values);
- `ppl_se_windows`, `top1_accuracy` (top-1 token = target);
- `load_s`, `forward_s`, `io_s`, `vram_peak_mib`, `nonfinite_logits`;
- `device_of`, `param_dtypes`, `versions`.

Only in the BF16 file: `self_check` (2 windows recomputed: KL 0), `ref_bytes` (57.9 GB of stored logits).

Only in the AWQ file:
- `ppl_ref`, `ppl_ratio`;
- `kld{mean, median, p90, p99, p99.9, max}`, `top1_agreement`, `kld_by_position` (6 bins);
- `delta_p_correct` (distribution of $p_{awq}(x)-p_{bf16}(x)$ for the correct token);
- `kld_negative_min` (float32 rounding, ≈ −7e-8).

### Per-token parquets (one row per scored token, 288,627 rows)

`hf/bf16_hf_tokens.parquet`: `window`, `pos` (target position 1..2047), `target` (token id), `nll`, `top1`
(argmax token id).

`hf/awq_hf_tokens.parquet` has the same columns, plus:

| Column | Meaning |
|---|---|
| kld | KL(P_bf16 ‖ P_awq) at this position, exact over 100,352 tokens |
| top1_match | whether the two models' top-1 token is the same |
| p_correct_ref, p_correct_q | probability of the correct token under BF16 and under AWQ |
| nll_ref | BF16 NLL |

The rows of the two files are aligned 1:1 (same order).

### llamacpp/ (run `2026-12-08_06_eval_q4km_1`)

| File | Content |
|---|---|
| `f16_llama_ppl.json` | `chunk_running_ppl` (running PPL after chunk 1..141), `final` {ppl 22.1506, err} |
| `q4km_llama_ppl_kld.json` | llama.cpp's final statistics: `ppl` block (PPL(Q), PPL(base) (biased), ratios, correlation), `kld` block (mean ± err, percentiles 0.1–99.9, min, max), `token_probability` block (Δp percentiles, RMS Δp, "Same top p") |
| `ppl_f16_base.log`, `ppl_q4km_kld.log` | full llama-perplexity output, including the running per-chunk table parsed into `ppl_kld_per_window.csv` |

## data/benchmarks/{bf16,awq,q4km}/

For each `<bench>` in `mmlu_5shot`, `hellaswag_0shot`, `gsm8k_cot_chat`:

| File | Content |
|---|---|
| `<bench>_results.json` | lm-eval `simple_evaluate` output: `results` (per task: acc / acc_norm / exact_match with stderr), `configs` (full task config: prompts, few-shot, filters), `n-samples`, `config` (seeds, gen_kwargs), versions, tokenizer info |
| `<bench>_samples.json.gz` | every logged sample: `{task: [ {doc_id, doc, target, arguments (exact prompt + continuation), resps (raw log-likelihoods or generated text), filtered_resps, filter, acc / acc_norm / exact_match, doc_hash, prompt_hash} ]}`. GSM8K has two entries per doc, one per filter (strict-match, flexible-extract) |
| `<bench>_summary.json` | our job's record: model path, engine settings (`tp` or `gpus` / `parallel`), `load_s` or `server_start_s`, `seconds`, `n`, `results`, `gpu_mem_after_load`, `gpu_mem_end`, `vram_peak_mib`. GSM8K also has `generation` (items with prompt/completion tokens, finish_reason, truncated; summary: truncation_rate, mean / median / max tokens). Q4_K_M HellaSwag also has `score_fallbacks` (the 8 incomplete-UTF-8 positions) |
| `<bench>_vram.csv` | `t_s, gpu, used_mib, util_pct` sampled during the job |

`awq/run1_partial_console_log.txt` is the owner's copy of the console of the cancelled first vLLM session.
It is the only record of AWQ HellaSwag 0.740 and GSM8K 0.736 / 0.768 from that run.

## data/sessions/<run>/

- `run.json`: written by our tooling when the session was pushed and fetched: kernel id and version,
  code commit, push time, Kaggle GPU quota before and after (`gpuQuota.timeUsed`, formatted like
  `"41575.377203.0s"`, i.e. 41,575.38 s), and an `outcome` note for cancelled or failed sessions.
- `status.json`: every task of the session with start / end, state (ok / failed / skipped), result dict
  and error text. Flattened into `tables/session_tasks.csv`.

## data/config/

- `experiment.yaml`: every setting of the project (datasets, subsets, calibration, AWQ and GGUF recipes,
  evaluation parameters).
- `versions.yaml`: every pinned version, hash and artifact checksum.
