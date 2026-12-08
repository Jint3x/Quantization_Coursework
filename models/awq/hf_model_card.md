---
license: apache-2.0
base_model: ibm-granite/granite-4.2-8b
base_model_relation: quantized
library_name: transformers
pipeline_tag: text-generation
tags:
  - granite
  - awq
  - w4a16
  - compressed-tensors
  - llm-compressor
  - 4-bit
---

# granite-4.2-8b-AWQ-W4A16

AWQ 4-bit weight quantization of [`ibm-granite/granite-4.2-8b`](https://huggingface.co/ibm-granite/granite-4.2-8b)
(revision `a7042144125ce5ae64f89610e8289647fc000b9a`). It was made for a university coursework project that compares
this AWQ model with GGUF Q4_K_M ([`Jint3x/granite-4.2-8b-Q4_K_M-GGUF`](https://huggingface.co/Jint3x/granite-4.2-8b-Q4_K_M-GGUF))
and the original. All code, logs and raw results are public:
[github.com/Jint3x/Quantization_Coursework](https://github.com/Jint3x/Quantization_Coursework).

## Quantization

| Setting | Value |
|---|---|
| Method | AWQ (activation-aware weight scaling) + 4-bit round-to-nearest, `duo_scaling=True` |
| Scheme | **W4A16, asymmetric** (FP16 scale + 4-bit zero point), **group size 128** |
| Quantized | all `Linear` layers of the 40 decoder layers (q, k, v, o, gate, up, down) |
| Kept in FP16 | `embed_tokens`, `lm_head`, all RMSNorm weights |
| Tool | llm-compressor 0.15.0, compressed-tensors 0.20.1 (`pack-quantized` format), transformers 5.21, torch 2.13 |
| Calibration | 256 samples, at most 1024 tokens each (161,606 tokens): chat (UltraChat), maths (NuminaMath-CoT without GSM8K), code (self-oss-instruct-sc2), English web (FineWeb-Edu), 6-language web (FineWeb-2). No 13-word n-gram overlap with WikiText-2, MMLU, HellaSwag or GSM8K |
| Patch | AWQ's scale-search loss accumulated in FP32. In FP16 it overflowed (> 65,504) on this model's last layers, which have activations up to about 12,400 |
| Hardware / cost | Kaggle 2× T4; AWQ search 1.90 h, peak RAM 23 GiB |
| Size | 5.79 GB (32.9 % of the 17.58 GB BF16 checkpoint); linear layers 4.16 bits/weight, whole model 5.26 bits/weight |

## Results (Kaggle T4, greedy, thinking disabled)

Benchmark settings, the same for all three models (lm-eval `ad8737ae`, seed 1234):
- MMLU: 57 subjects × 20 questions, 5-shot;
- HellaSwag: 1000 items, 0-shot;
- GSM8K: 250 problems, 8-shot chain of thought with the chat template, `enable_thinking=False`, at most
  500 new tokens.

The original runs in FP16, because the T4 has no BF16.

| | Original (FP16) | **This model** | Q4_K_M GGUF |
|---|---|---|---|
| MMLU 5-shot | 69.82 % | **67.81 %** | 68.25 % |
| HellaSwag acc_norm | 74.6 % | **74.0 %** | 73.9 % |
| GSM8K strict / flexible | 80.0 / 79.6 % | **73.6 / 76.8 %** | 75.6 / 77.6 % |
| WikiText-2 PPL (HF, 141 × 2048 tokens) | 20.754 | **21.355** (× 1.029) | – |
| Mean KL divergence vs original (nats/token) | – | **0.319** (median 0.062) | – |
| Top-1 token agreement with original | – | **81.7 %** | – |

The subsets are small: the standard error is about 1.4 points for MMLU and HellaSwag and about 2.7 for
GSM8K. In paired tests this model and Q4_K_M do not differ significantly on any benchmark. Against the
original, the GSM8K drop is significant (McNemar p = 0.004).

## Use

vLLM (tested with 0.34.0; on a T4 it uses the Marlin W4A16 kernels and fits on one 16 GB GPU):

```python
from vllm import LLM, SamplingParams
llm = LLM("Jint3x/granite-4.2-8b-AWQ-W4A16", max_model_len=4096)
msgs = [{"role": "user", "content": "What is 17 * 23?"}]
out = llm.chat(msgs, SamplingParams(max_tokens=256), chat_template_kwargs={"enable_thinking": False})
print(out[0].outputs[0].text)
```

Transformers loads it as well, with `compressed-tensors` installed. Granite 4.2 is a reasoning model and
thinking is on by default in its chat template; pass `enable_thinking=False` to turn it off. The license and
intended use are those of the base model.
