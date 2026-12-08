---
license: apache-2.0
base_model: ibm-granite/granite-4.2-8b
base_model_relation: quantized
library_name: gguf
pipeline_tag: text-generation
tags:
  - granite
  - gguf
  - llama.cpp
  - q4_k_m
  - 4-bit
---

# granite-4.2-8b-Q4_K_M-GGUF

GGUF **Q4_K_M** quantization of [`ibm-granite/granite-4.2-8b`](https://huggingface.co/ibm-granite/granite-4.2-8b)
(revision `a7042144125ce5ae64f89610e8289647fc000b9a`). It was made for a university coursework project that compares
it with AWQ W4A16 ([`Jint3x/granite-4.2-8b-AWQ-W4A16`](https://huggingface.co/Jint3x/granite-4.2-8b-AWQ-W4A16))
and the original. All code, logs and raw results are public:
[github.com/Jint3x/Quantization_Coursework](https://github.com/Jint3x/Quantization_Coursework).

## Quantization

| Setting | Value |
|---|---|
| Tool | llama.cpp tag v1.1.1 (commit `1579b02`) |
| Steps | `convert_hf_to_gguf.py --outtype bf16` (lossless), then `llama-quantize … Q4_K_M` |
| Calibration | **none**: no imatrix, data-free |
| Tensor types | Q4_K (4.5 bpw): q/k/o, gate/up, token_embd, half of attn_v and ffn_down. Q6_K (6.56 bpw): output head, the other half of attn_v and ffn_down. F32: norms |
| Size | 5,347,917,984 B (30.4 % of BF16), **4.86 bits/weight** overall |
| SHA-256 | `f2d471d91f19da0ee319d144209b7aa8352464bb343291ca8aa36a52a3ff0616` |

The GGUF tokenizer gives the same token ids as the HF tokenizer. Like the original, it adds no BOS token.

## Results (Kaggle T4, greedy, thinking disabled)

Benchmark settings, the same for all three models (lm-eval `ad8737ae`, seed 1234):
- MMLU: 57 subjects × 20 questions, 5-shot;
- HellaSwag: 1000 items, 0-shot;
- GSM8K: 250 problems, 8-shot chain of thought with the chat template, `enable_thinking=False`, at most
  500 new tokens.

This model was served by `llama-server` (CUDA, 1 GPU); the original and the AWQ model by vLLM.

| | Original (FP16) | AWQ W4A16 | **This model** |
|---|---|---|---|
| MMLU 5-shot | 69.82 % | 67.81 % | **68.25 %** |
| HellaSwag acc_norm | 74.6 % | 74.0 % | **73.9 %** |
| GSM8K strict / flexible | 80.0 / 79.6 % | 73.6 / 76.8 % | **75.6 / 77.6 %** |

**WikiText-2, `llama-perplexity -c 2048`, 141 chunks, compared with an F16 GGUF of the original:**

| Metric | Value |
|---|---|
| PPL | 21.28 vs 22.15 for F16 (× 0.961) |
| Mean KL divergence | 0.324 nats/token (median 0.041, p99 8.1) |
| Top-1 token agreement | 84.2 % |

- llama-perplexity scores only the second half of each chunk.
- It reports a ratio of 1.002, but that ratio uses the reference PPL rebuilt from its 16-bit clipped
  log-probs (21.23), not the actual F16 run (22.15).

The subsets are small: the standard error is about 1.4 points for MMLU and HellaSwag and about 2.7 for
GSM8K. In paired tests this model does not differ significantly from the AWQ model on any benchmark.

## Use

```bash
llama-server -m granite-4.2-8b-Q4_K_M.gguf -ngl 99 -c 8192
```

The file fits on one 16 GB GPU. Granite 4.2 is a reasoning model and thinking is on by default in its chat
template; to turn it off, render prompts with `enable_thinking=False`. The license and intended use are
those of the base model.
