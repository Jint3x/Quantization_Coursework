# 01 — Setup and methods

Everything here was actually used for the final data. Exact versions and hashes: `data/config/versions.yaml`;
all settings: `data/config/experiment.yaml`; reasons for each choice: decisions D1–D28 in `docs/decisions.md`
(Bulgarian).

## 1. Model

`ibm-granite/granite-4.2-8b`, revision `a7042144125ce5ae64f89610e8289647fc000b9a`, Apache-2.0.

- Dense `GraniteForCausalLM`: 40 layers, hidden 4096, 32 query heads / 8 KV heads (GQA, head dim 128),
  SwiGLU MLP 12,800, RMSNorm, RoPE θ = 1e7, vocabulary 100,352, **untied** input embedding and `lm_head`.
- 8,791,592,960 parameters (sum over tensors), BF16 safetensors 17.58 GB (4 shards).
- Reasoning model: `<think>…</think>` is on by default in the chat template. It was switched off everywhere
  (`enable_thinking=False`, the prompt ends with `<|im_start|>assistant\n<think></think>`).
- Tokenizer adds **no BOS**, and neither does the chat template, so nothing in the project adds a BOS (D16).
  Checked for llama.cpp too: the GGUF tokenizes to identical ids, without BOS.
- Granite has **massive activations**: |x| up to ~12,400 in the last layers (FP16 max is 65,504). This
  matters for FP16 sums (the AWQ overflow, D21) and probably for activation-quantizing kernels (see `03_caveats.md`).

## 2. Hardware and platform

Kaggle notebooks, accelerator "T4 ×2":
- 2× Tesla T4: 15,360 MiB each, compute capability 7.5, **no native BF16**, 70 W cap;
- 4 vCPU, ~32 GB RAM, driver 580, CUDA 13.0.

The original model therefore ran as **FP16 split over both GPUs**. The quantized models fit on one GPU.
Free CPU sessions prepared the data and built llama.cpp with CUDA; the CPU sessions used no GPU quota.

## 3. Quantization

### 3.1 AWQ W4A16 (`awq`), Step 5a, run `runs/2026-12-08_05a_quantize_awq_4`

- **Tool:** llm-compressor 0.15.0 (compressed-tensors 0.20.1, transformers 5.21, torch 2.13 cu129).
- **Recipe:**
  - `AWQModifier(duo_scaling=True, offload_device=cuda:1)`;
  - `QuantizationModifier(scheme="W4A16_ASYM", targets=["Linear"], ignore=["lm_head"])`;
  - weights: 4 bits, groups of 128 along the input dimension, asymmetric (scale + zero point per group),
    memoryless min-max observer; activations stay 16-bit;
  - embeddings, `lm_head` and norms stay 16-bit (FP16 in the saved file).
- **Calibration:** 256 samples, at most 1024 tokens each, 161,606 tokens in total (73 samples cut at 1024).
  Sources: chat 77 (UltraChat), maths 51 (NuminaMath-CoT, GSM8K removed), code 38 (self-oss-instruct),
  English web 51 (FineWeb-Edu), multilingual web 39 (FineWeb-2, 6 languages including Bulgarian).
  Samples sharing a 13-word n-gram with any evaluation set were excluded; none were found.
  Files: `data/inputs/calibration/`.
- **Project patch (D21):** AWQ's scale-search loss (an MSE) is accumulated in FP32. With stock FP16
  accumulation, the last layer's sum overflowed to `inf` for every candidate and AWQ aborted (pilot 2).
  Result in the final run: 2400 loss evaluations, 0 non-finite values, max |reference activation| 12,368.
- **How it ran:**
  - model in FP16 on the CPU;
  - layer by layer on cuda:0 (sequential pipeline, 41 subgraphs = embeddings + 40 layers);
  - the AWQ per-layer input cache on cuda:1 (~10.3 GiB);
  - activations between layers on the CPU.
- **Cost:** `oneshot` 6,848 s (1.90 h), about 171 s per decoder layer; whole job 6,951 s.
  Peak RAM 23.2 GiB; VRAM peak 3.92 GiB (cuda:0) and 6.53 GiB (cuda:1).
- **Output:** `granite-4.2-8b-AWQ-W4A16`, 5,792,381,928 B (model.safetensors 5,785,211,592 B),
  format `pack-quantized` (eight int4 values per int32).
  Per-mapping AWQ output errors (first and best candidate of the scale grid) are in
  `data/quantization/awq/awq_quantize.json` under `error_metrics`; see `04_data_dictionary.md`.

### 3.2 GGUF Q4_K_M (`q4km`), Step 5b, run `runs/2026-12-08_05b_quantize_gguf_1`

- **Tool:** llama.cpp tag v1.1.1 (commit `1579b02`).
- **Pipeline:**
  - `convert_hf_to_gguf.py --outtype bf16`, a lossless BF16 GGUF (240 s);
  - `llama-quantize <bf16.gguf> <out> Q4_K_M 4`: 4 CPU threads, **no imatrix, no data** (490 s).
- **Result:** 5,347,917,984 B, 4.863 bits per weight overall. The mixed-precision recipe:

  | Type | bpw | Tensors |
  |---|---|---|
  | Q4_K | 4.5 | 241: q/k/o, gate/up, token_embd, and half of attn_v and ffn_down |
  | Q6_K | 6.5625 | 41: `output` (lm_head), and the other half of attn_v and ffn_down |
  | F32 | 32 | 81 norm vectors |

  Q4_K and Q6_K are "k-quants": super-blocks of 256 weights with sub-block scales (and mins for Q4_K),
  themselves quantized. Per-tensor list: `data/quantization/q4km/q4km_gguf_info.json`.
- **F16 GGUF:** also made, with `--outtype f16`. It is only the llama.cpp reference for PPL/KLD and was not kept.
  BF16→F16 is not bit-exact: values below the FP16 normal range lose precision.

### 3.3 Original (`bf16`)

The pinned HF checkpoint, cached once by the CPU prep session (Step 3) and SHA-verified. File list:
`data/quantization/bf16/bf16_hf_files.json`.

## 4. Evaluation

### 4.1 Items, identical for every model

`data/inputs/manifests/` holds the items; `lm_eval_samples.json` maps each lm-eval task to row indices;
the seed is 1234.

| Benchmark | Items | Setting | Metric |
|---|---|---|---|
| MMLU (cais/mmlu test) | 57 subjects × 20 = 1140 | 5-shot from dev (lm-eval default `first_n`), plain text, log-likelihood of " A".." D" | accuracy |
| HellaSwag (validation) | 1000 | 0-shot, log-likelihood of each ending | acc_norm (log-likelihood ÷ ending length in characters); acc also stored |
| GSM8K (main test) | 250 | `gsm8k_cot`: 8-shot chain of thought, **chat template** with few-shot as multi-turn, thinking off, **greedy**, `max_gen_toks=500`, stop at `Q:`, `</s>`, `<|im_end|>` | exact match, "strict" (answer after "The answer is") and "flexible" (last number) |

- **Harness:** lm-eval at commit `ad8737ae` (main after v0.4.13, D25), the same call for all models
  (`src/quantlab/bench.py`). All four seeds are 1234; samples are logged.
- **Prompt check:** the lm-eval `prompt_hash` of every item is identical across models. `build_pack.py`
  checks this; see `tables/pack_status.json`.
- **Truncation (D11):** a GSM8K answer that reaches 500 tokens counts as truncated
  (`finish_reason = "length"`). The answer extraction still runs on it, and the truncation rate is a
  metric of its own. Prompts are at most 941 tokens, so no prompt was ever cut.

### 4.2 Engines per model

| Model | Benchmarks engine | Settings |
|---|---|---|
| bf16 | vLLM 0.34.0 (eval venv: torch 2.14 cu130, transformers 5.22.2) | `dtype=half`, tensor parallel 2, `max_model_len 4096`, `gpu_memory_utilization 0.9`, prefix caching off, `batch_size=auto`, seed 1234; TRITON_ATTN backend (no FlashAttention 2 on sm75) |
| awq | vLLM 0.34.0, same venv | same, tensor parallel 1; compressed-tensors W4A16 → **Marlin** kernels (`MarlinLinearKernel`, works on sm75) |
| q4km | llama.cpp `llama-server` (CUDA sm75 build) + lm-eval client `GGUFChatLM` (`src/quantlab/gguf_lm.py`) | 1 GPU, `-ngl 99`, `--parallel 8 -c 32768` (4096 tokens per slot, like vLLM), seed 1234; log-likelihoods scored one continuation token per request with logit bias (lm-eval PR #4012); chat prompts rendered with the HF chat template exactly like vLLM's |

Why not one engine for everything: vLLM's GGUF plugin produced garbage for this model (pilot 16, D22), and
transformers 5.22 cannot load a Granite GGUF.

The same Q4_K_M file was checked against HF on a 3B stand-in:
- tokens identical;
- per-choice log-likelihood within 0.007 nats;
- the same chosen answer.

### 4.3 Perplexity and KL divergence

**Text:** WikiText-2 raw test. The rows are joined with `"\n\n"`, the Granite tokenizer gives 289,409 tokens,
and they are cut into **141 non-overlapping windows of 2048 tokens**; the last 641 tokens are dropped.
There is no BOS. The ids are in `data/inputs/wikitext/wikitext2_test_tokens.npy`.

**Definitions.** $N$ is the number of scored tokens; $P$ is the original model; $Q$ is the quantized one.

$$\mathrm{PPL}=\exp\Big(-\frac1N\sum_{i=1}^{N}\log Q(x_i\mid x_{<i})\Big),\qquad
D_{\mathrm{KL}}^{(i)}=\sum_{v=1}^{|V|}P(v\mid x_{<i})\,\log\frac{P(v\mid x_{<i})}{Q(v\mid x_{<i})}$$

Both the per-token $D_{\mathrm{KL}}^{(i)}$ and its distribution are reported. Top-1 agreement is
$\mathbb 1[\arg\max P=\arg\max Q]$.

| | HF path (bf16, awq), run `runs/2026-12-08_06_eval_hfppl_4` | llama.cpp path (q4km), run `runs/2026-12-08_06_eval_q4km_1` |
|---|---|---|
| Engine | transformers 5.21 (+ compressed-tensors 0.20.1), FP16, layers split 20/20 over 2 GPUs | `llama-perplexity -c 2048 -ngl 99 --seed 1234` (llama.cpp v1.1.1, CUDA) |
| Reference $P$ | BF16 checkpoint run in FP16: full logits of all windows stored on disk (57.9 GB, D23), then the AWQ compared token by token | F16 GGUF on 2 GPUs: `--kl-divergence-base` file, then Q4_K_M on 1 GPU with `--kl-divergence` |
| Scored positions | targets 1…2047 of each window: **N = 288,627** | targets 1025…2047 of each window (llama.cpp scores only the second half): **N = 144,243** |
| KL computation | exact over all 100,352 tokens, float32 log-softmax in chunks | exact over the vocabulary, but $P$ read from **16-bit quantized log-probs clipped at max−16** |
| AWQ in HF | packed checkpoint decompressed on the CPU to dense FP16 = the W4A16 weights (`decompress_model`), then placed on the GPUs; so the HF numbers measure the AWQ *weights*, run through FP16 kernels, not Marlin | – |
| Per-token output | yes (`*_hf_tokens.parquet`) | no (summary + per-chunk running averages in the log) |

HF determinism check: the BF16 reference was run 3 times in separate sessions (runs 2, 3, 4), with
identical PPL each time. A self-check on 2 windows gave KL exactly 0.

### 4.4 Systems data kept (no speed, D27)

- Storage and bits per weight per component: `tables/storage_by_component.csv`.
  AWQ is computed from the compressed-tensors layout and checked against the real file (139,592 B difference
  = the safetensors header); Q4_K_M comes from the GGUF itself.
- Load time and VRAM after load and at peak, per job: `tables/runtime_vram.csv`. vLLM's number includes its
  KV-cache pool (it takes `gpu_memory_utilization` = 90 % of the card), so the vLLM VRAM figures are not
  "what the model needs".
- Quantization time and memory: §3 above and `data/quantization/awq/awq_layers.jsonl`, `awq_memory.csv`.
- KV-cache size is theory only. Per token: $2 \cdot L \cdot n_{kv} \cdot d_{head} \cdot 2\,\text{B} =
  2\cdot40\cdot8\cdot128\cdot2 = 163{,}840$ B (160 KiB) in FP16, the same for all three models, because none
  quantizes the KV cache.
