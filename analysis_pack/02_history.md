# 02 — What happened (condensed history)

Two days, 2026-12-07 and 2026-12-08, on Kaggle. Each row of `tables/sessions.csv` is one Kaggle session;
the full Bulgarian narrative is `JOURNAL.md`, the full English fact base `docs/verified_facts.md`.
Only the events that matter for understanding the data or that illustrate the theory are kept here.

## Timeline

| Step | Sessions (runs/…) | Outcome | Worth telling because |
|---|---|---|---|
| 3 Data prep, CPU | `2026-12-07_03_prep_cpu_1` | ok, 934 s | Fixed items, calibration mix (0 overlaps with eval sets), WikiText tokens, BF16 weights cached once for all later sessions |
| 4 Pilot, T4×2 | `04_pilot_gpu_1`…`_16` (16 attempts, 9 never left the queue) | ok at attempt 16 | Found every blocker before the real runs (below) |
| 4b llama.cpp CUDA build, CPU | `04b_llamacpp_cuda_1` | ok, 1952 s | CUDA sm_75 binaries compiled without a GPU (PyPI CUDA toolkit); a GPU session was too slow (52 % after 33 min) |
| 5a AWQ | `05a_quantize_awq_1`…`_4` | ok at run 4 (7594 s) | 1.90 h of AWQ scale search for 40 layers |
| 5b GGUF Q4_K_M | `05b_quantize_gguf_1` | ok, 1729 s | 490 s of CPU quantization, no data needed |
| 6 Q4_K_M eval (llama.cpp) | `06_eval_q4km_1`, `06_eval_hellaswag_1/_2` | MMLU, GSM8K, PPL/KLD ok; HellaSwag crashed, rerun ok | the UTF-8 token crash (below) |
| 6c HF PPL/KLD (bf16, awq) | `06_eval_hfppl_1`…`_4` | ok at run 4 | three loader problems with compressed-tensors (below) |
| 6b vLLM benchmarks (bf16, awq) | `06_eval_vllm_1` (cancelled), `06_eval_vllmbf16_1`…`_4`, `06_eval_vllmawq_1`/`_2` | BF16 ok (run 4, 61 min); AWQ ok (run 2, 95 min) | AWQ MMLU killed by a time limit in run 1 (below) |

GPU quota used in total: Kaggle's `timeUsed` was 44,070 s ≈ 12.2 h after the last session (2026-12-08
16:02 UTC), against the owner's budget of 10–15 h. Sessions often overlapped
(at most 2 GPU sessions at a time), so the before/after quota of one session is not that session's cost;
use `wall_s` in `tables/sessions.csv`.

## Problems found and what they show

1. **FP16 overflow in AWQ (pilot 2, decision D21).** llm-compressor computes the AWQ scale-search loss
   in the model dtype. Granite's last layers have activations up to ~12,400, and the sum of squared errors
   passed 65,504 (the FP16 maximum): `inf` for all 20 candidate scales, "No finite loss", abort.
   - Reproduced on a tiny model on the CPU; fixed by accumulating the same MSE in FP32.
   - A clean example of FP16's narrow range (theory §2.2.1). It also explains why the original model on a
     T4 (FP16) is borderline. FP16 inference still worked: max activation 12,272 against the 65,504 limit,
     about 5× margin, and 0 non-finite logits.
2. **Lazy reads of weights from the Kaggle input mount** were about 727 s per 5 GB shard in vLLM.
   Fix: copy the weights to local disk first (17.6 GB in about 2 min).
3. **vLLM's GGUF plugin gave degenerate text** (pilot 16), while the same file was fine in llama.cpp.
   Hence Q4_K_M is evaluated in llama.cpp (D22). This is the root of the "two engines" caveat.
4. **lm-eval's GGUF client did not work with the current llama-server.** The server rejected `echo`, and
   the client did not cap the GSM8K length. lm-eval was pinned to `ad8737ae` (PR #4012) for **all** models,
   and the vLLM path stayed byte-identical. Verified on CPU with a 3B stand-in: identical tokens,
   ≤ 0.007 nats from HF.
5. **AWQ memory plan (5a).** AWQ caches the inputs of every parent module of a layer: about 10.3 GiB for
   256×1024 tokens. That does not fit next to the layer on one T4, so the cache went to the second GPU.
   - Run 2 crashed on a diagnostic call (`reset_peak_memory_stats` on a GPU not yet used).
   - Runs 1 and 3 were replaced or cancelled before starting.
   - Run 4: 6,848 s, peak RAM 23.2 GiB.
6. **HellaSwag on Q4_K_M crashed at pair 3,972/4,000.**
   - Cause: one forced continuation token (id 2188 = " " + byte 0xC2, the first half of "¼"/"¾") is an
     incomplete UTF-8 character. llama-server holds it back and returns `logprobs: null`.
   - Fix: for those 8 positions, read the target's log-prob from the full unbiased distribution.
     The value matches the normal path within 1.3e-4 nats on the 3B.
   - The rerun logged exactly 8 fallbacks.
7. **HF loading of the compressed-tensors AWQ (6c runs 2 and 3).**
   - Run 2: the decompression hook of compressed-tensors 0.20 clashed with accelerate's device map.
   - Run 3: the modules' parameters lived in a compressed-tensors offload cache, so `.to(cuda)` was a no-op.
   - Fix (run 4): decompress on the CPU, call `remove_dispatch`, then place the layers by hand.
   - The BF16 reference was identical in runs 2, 3 and 4 (deterministic).
8. **AWQ MMLU killed by a per-benchmark time limit (6b run 1, operator error).** 5-shot MMLU is about
   3.3 M prompt tokens; AWQ on one T4 prefilled about 720 tok/s, so it needs about 65 min, and the limit
   was 60 min.
   - All time limits were then removed.
   - The benchmarks were rerun as two parallel sessions: one for BF16, one for AWQ.
   - AWQ HellaSwag and GSM8K had finished in run 1, but only the console log survived (a cancelled
     Kaggle session saves no files). The rerun (AWQ run 2) gave exactly the same scores, now with per-item data.
9. **Queue:** many T4×2 sessions stayed queued; the owner cancelled and re-pushed them. These are the
   `outcome: cancelled` rows in `tables/sessions.csv`. They hold no data.

## Things measured on the way that are not in the final tables

- **Pilot speed numbers** (vLLM, llama-bench on a 3B; `docs/verified_facts.md` §4) were exploratory only.
  Speed was later dropped from the project (D27). Do not present them as results.
- **5b KLD check on 8 windows:** Q4_K_M mean KLD 0.267, and a PPL ratio of 0.963 vs the clipped base.
  The full 141-window run supersedes it.
- **Smoke tests** on a few items each, run right after quantization (5a, 5b) to check the files load and
  answer sensibly. Not results.
