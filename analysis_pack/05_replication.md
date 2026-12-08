# 05 — How the data were produced and how to reproduce them

## Principle

- **Every number comes from a headless Kaggle session.** Each session runs this repository's code at a
  pinned git commit.
- **Each session has a folder `runs/<date>_<step>_<n>/` with:**
  - `kernel/`: the exact notebook pushed, with the commit filled in;
  - `run.json`: kernel id and version, commit, quota before and after;
  - `output/small/`: everything the session wrote that is small enough for git, including logs,
    `status.json`, an environment snapshot (`env/`: pip freezes of every venv, `nvidia-smi`, CPU, disk)
    and the results.
- **Big artifacts stay in the Kaggle kernel outputs:** model weights and the 58 GB of reference logits.
  Later sessions mount them through `kernel_sources`.
- **Heavy packages go into uv virtual environments made inside the session**, with pinned versions
  (`src/quantlab/kaggle_tasks.py` → `VENVS`). The Kaggle image's own packages are not used for the work.

## Chain of sessions behind the final data

| Order | Kaggle kernel (version) | Step module (`src/quantlab/steps/`) | Mounts | Produces | Run folder |
|---|---|---|---|---|---|
| 1 | `jint3x/qc-03-prep-cpu` (v1, CPU) | `prep_cpu.py` | – | data manifests, calibration set, WikiText tokens, cached BF16 weights (17.6 GB), llama.cpp CPU tools | `2026-12-07_03_prep_cpu_1` |
| 2 | `jint3x/qc-04b-llamacpp-cuda` (v1, CPU) | `build_llamacpp_cuda.py` | – | llama.cpp CUDA sm_75 binaries (tar) | `2026-12-07_04b_llamacpp_cuda_1` |
| 3a | `jint3x/qc-05a-quantize-awq` (v4) | `quantize_awq.py` → job `jobs/awq_quantize.py` | 1 | AWQ checkpoint (5.79 GB) | `2026-12-08_05a_quantize_awq_4` |
| 3b | `jint3x/qc-05b-quantize-gguf` (v1) | `quantize_gguf.py` | 1, 2 | Q4_K_M GGUF (5.35 GB), GGUF info | `2026-12-08_05b_quantize_gguf_1` |
| 4 | `jint3x/qc-06-eval-q4km` (v1) | `eval_q4km.py` → `jobs/gguf_bench.py` | 1, 2, 3b | Q4_K_M MMLU, GSM8K; F16 GGUF + llama-perplexity PPL/KLD | `2026-12-08_06_eval_q4km_1` |
| 5 | `jint3x/qc-06-eval-hellaswag` (v2) | `eval_hellaswag.py` | 1, 2, 3b | Q4_K_M HellaSwag (rerun with the UTF-8 fix) | `2026-12-08_06_eval_hellaswag_2` |
| 6 | `jint3x/qc-06-eval-hfppl` (v4) | `eval_hfppl.py` → `jobs/hf_ppl.py` | 1, 3a | BF16 reference logits (on /tmp) → AWQ PPL/KLD | `2026-12-08_06_eval_hfppl_4` |
| 7 | `jint3x/qc-06-eval-vllmbf16` (v4) | `eval_vllmbf16.py` → `jobs/vllm_bench.py` | 1 | BF16 MMLU, HellaSwag, GSM8K | `2026-12-08_06_eval_vllmbf16_4` |
| 8 | `jint3x/qc-06-eval-vllmawq` (v2) | `eval_vllmawq.py` → `jobs/vllm_bench.py` | 1, 3a | AWQ MMLU, HellaSwag, GSM8K | `2026-12-08_06_eval_vllmawq_2` |

The exact commit for each row is in `tables/sessions.csv` (`code_commit`) and in
`runs/<run>/kernel/run.py`.

Expected durations on 2× T4 (wall time):

| Session | Wall time |
|---|---|
| prep (CPU) | 15 min |
| CUDA build (CPU) | 33 min |
| AWQ | 2.1 h |
| GGUF | 29 min |
| Q4_K_M eval | 1.6 h, plus 34 min HellaSwag |
| HF PPL/KLD | 29 min |
| BF16 benchmarks | 61 min |
| AWQ benchmarks | ≈ 1.5 h |

## Reproduce

1. **Accounts and tokens.** You need a Kaggle account with phone verification (for internet in
   notebooks) and an API token. The repository is public, and the HF model and datasets are not gated.
2. **Agent-side tools:**

   ```bash
   python3 -m venv venv
   ```

   ```bash
   venv/bin/pip install -r tools/requirements-agent.txt
   ```

3. **For each row above, in order:**

   ```bash
   venv/bin/python -I tools/kaggle_run.py prepare <step>
   ```

   `prepare` creates a new `runs/` folder, pins the current commit and runs the preflight
   (pyflakes + a dry run of the step).

   ```bash
   venv/bin/python -I tools/kaggle_run.py push runs/<new run> --accelerator NvidiaTeslaT4
   ```

   Omit `--accelerator` for the CPU sessions (1, 2).

   ```bash
   venv/bin/python -I tools/kaggle_run.py fetch runs/<new run> --pattern '^(small/|<kernel-slug>\.log)'
   ```

   - The kernel names are hard-coded for the owner's account (`jint3x/...` in `kaggle/*/kernel-metadata.json`
     and the `kernel_sources` lists). On another account, change them and the mount names in
     `config/versions.yaml` → `artifacts`.
   - Do not re-run kernels 1, 2, 3a or 3b casually: downstream sessions mount the **latest** version of
     their output.
4. **Rebuild this folder:**

   ```bash
   python analysis_pack/build_pack.py
   ```

   It needs pandas and pyarrow.

## Expected reproducibility

- **Deterministic:**
  - data prep: re-runs gave byte-identical files;
  - the GGUF conversion and quantization;
  - the HF FP16 reference: identical PPL in three sessions; KL 0 on recomputation;
  - greedy generation.
- **Not bit-exact:**
  - AWQ (GPU floating-point order in the scale search);
  - vLLM log-likelihoods (batch composition, `batch_size=auto`);
  - llama-server log-likelihoods (slot batching).

  Expect accuracy differences of at most a few items and log-likelihood differences ≪ 0.01 nats on average.
- **Hardware matters:** another GPU (sm80+) would use different attention backends and kernels
  (FlashAttention, BF16), so it would not reproduce the T4 numbers bit-for-bit.

## Where the code for each metric lives

| Metric | Code |
|---|---|
| Benchmark definitions (same for all models) | `src/quantlab/bench.py` |
| vLLM runner + GSM8K truncation capture | `src/quantlab/jobs/vllm_bench.py` |
| llama-server runner, lm-eval client for GGUF | `src/quantlab/jobs/gguf_bench.py`, `src/quantlab/gguf_lm.py` |
| HF PPL + exact KLD | `src/quantlab/jobs/hf_ppl.py` |
| llama.cpp PPL/KLD | `src/quantlab/steps/eval_q4km.py` (calls `llama-perplexity`) |
| AWQ job + FP32 loss patch | `src/quantlab/jobs/awq_quantize.py`, `src/quantlab/awq_patches.py` |
| GGUF per-tensor info | `src/quantlab/jobs/gguf_info.py` |
| Local CPU tests that validated each path before Kaggle | `tests/`, records in `runs/2026-12-08_local_*` |
