# 03 — Comparability and caveats (read before concluding anything)

Every caveat names the evidence in this folder. "Source-read" means the conclusion comes from reading the
code of the tool rather than from a dedicated experiment.

## 1. Two engines, two references for perplexity and KLD

| | AWQ vs original | Q4_K_M vs original |
|---|---|---|
| Engine | HF transformers, FP16 | llama.cpp `llama-perplexity`, CUDA |
| Reference | BF16 checkpoint run in FP16 (HF) | F16 GGUF (llama.cpp) |
| Positions scored | 1–2047 of each window | 1025–2047 of each window |

- **Like-for-like positions.** `tables/ppl_kld_per_window.csv` recomputes the AWQ numbers on positions
  1025–2047 only (`*_2nd_half` columns):

  | Positions 1025–2047 | Mean KLD | Top-1 agreement |
  |---|---|---|
  | AWQ | 0.399 | 81.1 % |
  | Q4_K_M | 0.324 | 84.2 % |

  On all positions AWQ's mean KLD is 0.319, because the early positions have low KLD (§4). Comparing
  0.319 with 0.324 is therefore misleading.
- **The two references agree.** Per window, llama.cpp's F16 PPL and HF's BF16-as-FP16 PPL on the same
  positions have correlation 0.9996 and a mean ratio of 0.9975.
- **Both models struggle on the same text.** Per-window mean KLD of AWQ and Q4_K_M correlates at 0.93.
- **The kernels still differ, so the KLD includes engine effects.**
  - The HF AWQ numbers use the AWQ weights decompressed to FP16 with ordinary FP16 GEMMs. In the
    benchmarks, vLLM uses Marlin W4A16 kernels.
  - llama.cpp's quantized matmul on CUDA most likely quantizes activations to 8 bit (q8_1) on the fly
    (source-read, not measured), and Granite has activation outliers of about 12,000.
- **Bottom line:** the comparison is "AWQ as run by HF" against "Q4_K_M as run by llama.cpp". It is close
  to, but not exactly, a weights-only comparison. Say so.

## 2. llama.cpp's PPL ratio for Q4_K_M (1.002) is biased; use 0.961

- **What llama.cpp printed:** `Mean PPL(Q)/PPL(base) = 1.0020 ± 0.0034`, with PPL(Q) = 21.278 and
  PPL(base) = 21.235.
- **The problem:** the separate F16 perplexity run over the same 141 chunks gives **22.151**, and HF BF16
  on the same positions gives 22.21. The "PPL(base)" inside the KLD run is therefore 4.2 % too low. This
  holds in every window: the mean per-window difference of the two log-ratios is −0.042.
- **Cause (source-read, `tools/perplexity/perplexity.cpp`, commit `1579b02`):** the KLD base file stores
  each reference log-prob as uint16 over the range [max − 16, max]. Lower values are clipped to the bottom
  of the range. The base NLL of very unlikely target tokens is therefore capped, so the base PPL is
  underestimated. PPL(Q) is computed from unclipped logits and is fine.
- **Corrected numbers (positions 1025–2047):**

  $$\mathrm{PPL}_{Q4\_K\_M}/\mathrm{PPL}_{F16} = 21.278 / 22.151 = 0.961, \qquad
  \mathrm{PPL}_{AWQ}/\mathrm{PPL}_{BF16} = 22.40 / 22.21 = 1.009$$

  On all positions the HF ratio for AWQ is 1.029.
- **The same clipping may slightly bias llama.cpp's KLD.** Tokens below max − 16 get a small floor
  probability in $P$. The effect is probably ≤ 0.01–0.02 nats in the mean (rough estimate, not measured).
- **Q4_K_M has lower perplexity than F16 (−3.9 %) yet a KLD of 0.32 and worse benchmark scores.**
  - A lower PPL does not mean a better model. PPL rewards probability mass on the observed token, and a
    quantized model that is less sharply confident can score better on hard tokens while differing a lot
    from the original. KLD and top-1 agreement measure the *difference* from the original; that is what
    quantization quality is about.
  - This is an observation, not investigated further (owner: no deep dives). Present it as such.

## 3. Perplexity numbers depend on which positions are scored

- **Which positions:** all positions gives BF16 PPL 20.75; positions 1025–2047 give 22.21. Never compare
  PPL values across different position sets or engines.
- **How to average:** corpus PPL is $\exp(\overline{\mathrm{NLL}})$ over all scored tokens. The mean of
  per-window PPLs is a different (larger) number. The `ppl_se_windows` field is the standard error from the
  spread of the per-window mean NLL.

## 4. AWQ's KLD grows with position in the window

The mean KLD per position bin (`tables/hf_awq_kld_by_position.csv`) rises from 0.117 (positions 1–63) to
0.42 (1536–2047). Top-1 agreement falls with it. The cause was not investigated. Q4_K_M has data only for
1025–2047, so the same profile cannot be shown for it.

## 5. "bf16" ran in FP16

T4 has no BF16 compute, so every "bf16" number is the BF16 checkpoint computed in FP16. No overflow appeared:
0 non-finite logits in 141 windows, max activation 12,272 against the FP16 maximum of 65,504. The llama.cpp
reference is an F16 GGUF, a BF16→F16 conversion that is not bit-exact.

## 6. Benchmarks: small samples, slightly different engines

- **Standard errors:** about 1.4 pp for MMLU (n = 1140) and HellaSwag (n = 1000), about 2.6 pp for GSM8K
  (n = 250).
  - BF16 vs Q4_K_M differ by 1.6 pp (MMLU), 0.7 pp (HellaSwag) and 4.4 pp (GSM8K strict).
  - Use **paired** tests on the same items (McNemar on the discordant counts in
    `tables/answer_agreement.csv`), not unpaired SEs.
  - Exact two-sided McNemar p-values (binomial on the discordant pairs), for orientation:

    | Pair | MMLU | HellaSwag (acc_norm) | GSM8K (strict) |
    |---|---|---|---|
    | BF16 vs AWQ | 61 vs 38, p = 0.027 | 24 vs 18, p = 0.44 | 22 vs 6, p = 0.004 |
    | BF16 vs Q4_K_M | 60 vs 42, p = 0.092 | 16 vs 9, p = 0.23 | 19 vs 8, p = 0.052 |
    | AWQ vs Q4_K_M | 60 vs 65, p = 0.72 | 26 vs 25, p = 1.0 | 15 vs 20, p = 0.50 |

    Nine tests at once: correct for multiple comparisons before calling anything significant. AWQ and
    Q4_K_M are statistically indistinguishable on all three benchmarks.
- **Engine differences inside the benchmark numbers:**
  - Q4_K_M log-likelihoods come from llama-server, one forced token per request, with 8 parallel slots.
    Batching changes log-likelihoods slightly and deterministically: up to 0.9 nats on single MMLU choices
    on a 3B, without a changed answer there (D28).
  - vLLM batches too (`batch_size=auto`).
  - In HellaSwag, 8 positions of Q4_K_M were scored by the fallback path (incomplete UTF-8 token,
    `02_history.md` §6).
- **Prompts are identical:** the per-item `prompt_hash` matches across models
  (`tables/pack_status.json` → `prompt_identity`).
- **GSM8K deviates from IBM's recommendation on purpose:**
  - thinking off, greedy decoding, a 500-token cap (D10);
  - IBM recommends temperature 1.0 and top-p 0.95 with thinking on.
- **GSM8K truncation:** 22 % (BF16) and 24 % (Q4_K_M) of answers hit the 500-token cap. The model often
  writes "The answer is N." and then keeps going ("But let's double-check…"). A truncated answer can still
  be scored correct. Use `truncated`, `completion_tokens` and `correct_*` in `benchmark_items.csv.gz` to
  show how truncation relates to correctness.

## 7. Bits per weight are not the same budget

`tables/storage_by_component.csv` shows where the bytes go:

| | AWQ | Q4_K_M |
|---|---|---|
| Overall bpw | 5.26 | 4.86 |
| Linear layers (average) | 4.16 bpw (4-bit + FP16 scale + 4-bit zero point per 128 weights) | 4.79 bpw: Q4_K (4.5 bpw) for most, Q6_K (6.56 bpw) for half of attn_v / ffn_down |
| Embedding and lm_head | FP16 (1.64 GB) | Q4_K embedding, Q6_K output head |

So "which 4-bit method is better" also has to say "at which size". The two methods spend their extra bits
in different places: calibration-based scaling (AWQ) vs a data-free mixed-precision recipe (Q4_K_M).

## 8. VRAM figures include caches, not just weights

- vLLM reserves 90 % of each card for weights + KV-cache pool, so its "after load" VRAM (12.9 GB per GPU
  for BF16, 12.6 GB for AWQ) reflects the setting, not the model.
- llama-server's 10.2 GB for Q4_K_M includes the KV cache of 8 slots × 4096 tokens (≈ 5 GiB).
- HF numbers (`hf_ppl` rows) are closer to weights + activations: about 10 GiB on each of the two GPUs for
  both models, because AWQ was decompressed to FP16.
- The fair "does it fit" statement is from the file sizes: 17.6 GB needs two T4s; 5.3–5.8 GB fits one.
- KV cache per token is the same for all three models (160 KiB FP16, theory).

## 9. Not measured

- All planned measurements are complete. The AWQ benchmark session (`runs/2026-12-08_06_eval_vllmawq_2`)
  reproduced the cancelled run 1's HellaSwag and GSM8K scores exactly.
- **No HF numbers for Q4_K_M:** transformers 5.22 has no Granite GGUF loader. **No speed or power data**
  (D27).
