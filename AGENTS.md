# AGENTS.md — briefing for AI agents / future sessions

This file records everything agreed with the project owner so that a new session
can continue without re-asking. **Read it fully before doing anything.** Keep it
up to date: when a decision changes or a step finishes, update this file and
`JOURNAL.md` in the same commit.

---

## 1. What this project is

University coursework (practical part) on **LLM quantization**. The owner
(GitHub `Jint3x`, Hugging Face `Jint3x`, Kaggle `jint3x`) has already written
the theory part in Bulgarian (`LLM_Quantization_Coursework_Draft_BG_Checkpoint_2.docx`,
not in this repo): §1 inference and resource costs, §2.1 why quantize (size, VRAM,
speed, KV cache, cost), §2.2.1–2.2.13 number formats, scale/zero-point, symmetric vs
asymmetric, granularity, uniform vs non-uniform, W×A× notation, static vs dynamic,
PTQ/QAT/QAD, **calibration (§2.2.9)**, mixed precision (Q4_K_M recipes, §2.2.10),
KV-cache quantization, hardware vs software quantization (Marlin, memory- vs
compute-bound, Fig. 15), format names (GGUF, safetensors/compressed-tensors).
The practical part should produce data that illustrates those sections.

**Goal:** compare three versions of `ibm-granite/granite-4.2-8b`:

| ID | Model | How produced |
|---|---|---|
| `bf16` | Original BF16 weights from Hugging Face | downloaded (run in FP16 on T4, see §4) |
| `awq` | AWQ W4A16, group 128, asymmetric | llm-compressor, calibration mix (b) |
| `q4km` | GGUF Q4_K_M | llama.cpp, **no imatrix / no calibration data** |

Every model gets: **perplexity, KL divergence (vs BF16), MMLU, HellaSwag, GSM8K**
plus a **very detailed systems comparison** — the owner explicitly asked to analyse
*all* aspects (tokens/s, storage, VRAM, etc.) so that many differences between the
three models can be shown: storage and bits/weight per component, load time, VRAM per
GPU (idle/prefill/decode), KV cache, max context/batch, TTFT/TPOT/prefill/decode at
batch 1/8/32 and prompt 128/512/2048, offline throughput, power and J/token, 1×T4 vs
2×T4, quantization cost. Full list: `config/experiment.yaml` → `evaluation.performance` (D20).

Workflow: **get model → quantize → evaluate → save everything**.

## 2. Hard requirements from the owner

- **All quantization and evaluation runs on Kaggle, 2× NVIDIA T4** (`machine_shape:
  NvidiaTeslaT4` = T4×2). Not locally, not in the agent container.
- **This GitHub repo is the complete record**: all code, settings, data manifests,
  logs, raw and processed results, environment snapshots, failures included.
  It must be enough to replicate or follow the project and is the main
  source for diagrams and the write-up afterwards.
- **Track every tool and version used** (`config/versions.yaml`, per-run snapshots).
- **Log as much as possible**, especially things that illustrate §2 of the coursework.
- **Language: all prose in Bulgarian, all diagram text in English.** Code,
  identifiers and comments are in English. (This AGENTS.md is English because it is
  for agents.)
- **Step-by-step working mode:** before each step, the agent describes what it
  will do and **waits for the owner's explicit go-ahead**. One step at a time, then report.
- Owner preference: write math formulas in LaTeX.

## 3. Agreed decisions (with reasons in `docs/decisions.md`)

- Model: `ibm-granite/granite-4.2-8b`, **revision pinned to
  `a7042144125ce5ae64f89610e8289647fc000b9a`** (last modified 2026-10-20). Apache-2.0, not gated.
- K-quant: **Q4_K_M** (the owner first wrote "k4_m_0"; confirmed Q4_K_M), no imatrix.
- AWQ: **W4A16, group_size 128, asymmetric (zero-point)**, made with **llm-compressor**
  (AutoAWQ is deprecated). Embeddings and `lm_head` stay 16-bit.
- AWQ calibration: **option (b), diverse mix, 256 samples × 1024 tokens**
  (chat, maths/reasoning, code, English web, multilingual), no overlap with any eval set.
  Mix details in `config/experiment.yaml`.
- Perplexity + KLD: WikiText-2 (raw) test, 2048-token non-overlapping windows,
  identical token IDs for all models. **KLD is exact over the full vocabulary**:
  the FP16 reference is loaded in the same session as the quantized model and
  per-token values are saved (no on-disk reference logits, ~58 GB would be needed).
- Benchmarks (fixed subsets, same items for all models, seed 1234; sizes are
  provisional and may be enlarged after the pilot measures throughput):
  - MMLU 5-shot, 20 questions × 57 subjects = 1140, log-likelihood scoring.
  - HellaSwag 0-shot, 1000 items, acc_norm.
  - GSM8K: 250 items, 8-shot CoT, chat template with **thinking disabled**
    (`enable_thinking=False`), **greedy**, **max 500 new tokens**. Responses hitting the
    limit are flagged (`truncated=true`), answer extraction is still attempted; no
    answer = wrong; the truncation rate per model is reported as a metric.
  - IBM recommends temperature 1.0 / top_p 0.95; we deliberately use greedy for
    reproducibility (documented deviation).
- Statistical caveat to report: with n≈1000, accuracy SE ≈ 1.5 pp, so benchmark
  differences may be insignificant; PPL/KLD are the sensitive metrics.
- Model weights go to **Hugging Face (public)**: `Jint3x/granite-4.2-8b-AWQ-W4A16`
  and `Jint3x/granite-4.2-8b-Q4_K_M-GGUF`. GitHub stores checksums, sizes and links,
  never weights. Upload is done **from the agent container** (Kaggle output → container
  → HF), so no HF secret is needed on Kaggle. Repos are created via API.

## 4. Technical facts discovered

- Architecture: **dense `GraniteForCausalLM`** (model_type `granite`), *not* the hybrid
  Mamba of Granite 4.0-H. 40 layers, hidden 4096, 32 heads / 8 KV heads (GQA),
  MLP 12800 (SwiGLU), RMSNorm, RoPE θ=1e7, vocab 100352, **untied** embeddings,
  ~8.8B params, BF16 safetensors = 17.58 GB (4 shards).
- Reasoning model: `<think>…</think>`, thinking **on by default** in the chat template;
  disabled by `enable_thinking=False` (prompt ends with `<|im_start|>assistant\n<think></think>`).
  Base model: Granite-4.1-8B-Base. Card recommends vLLM ≥ 0.20.
- Tokenizer: GPT2Tokenizer, BOS `<s>` (id 100283), EOS/PAD `<|im_end|>` (id 100257).
  Neither the tokenizer nor the chat template adds BOS (template output starts with an
  empty system turn `<|im_start|>system\n<|im_end|>\n`), so **no BOS anywhere** (D16).
- **T4 has no native BF16** (compute capability 7.5) and 17.6 GB does not fit in one
  T4 (~15 GB usable) → the original runs in **FP16 split over both GPUs**. Must be stated
  in the methodology. vLLM 0.34 builds Marlin for sm75 (see §10), so AWQ may use Marlin on T4.
- Kaggle limits: 12 h max per session, `/kaggle/working` output ≤ 20 GB (use `/tmp`
  for big intermediates, e.g. the BF16 GGUF), ~29 GB RAM, 4 CPU cores.

## 5. Kaggle access and quota

- Kaggle user: **`jint3x`**. Account is phone-verified (internet in notebooks OK).
- **GPU quota: 30 h/week** (owner's Kaggle dashboard, screenshot 2026-12-07: "Kaggle GPU
  00:35 / 30 hrs", TPU 0 / 20 hrs). Refresh Saturdays 00:00 UTC (API `quotaRefreshTime`).
  The API field `gpuQuota.totalTimeAllowed` = 21600 s is **not** the weekly limit (meaning
  unknown; an earlier note wrongly read it as 6 h/week). `gpuQuota.timeUsed` does match the
  dashboard (2104 s = 00:35), so use it for before/after accounting.
  **A T4×2 session counts 1× wall time** (pilot attempt 2: 2086 s run → 2104 s quota).
  **Project budget set by the owner: 10–15 GPU session-hours in total**, finish soon.
- The Kaggle API token lives in the agent environment as a **proxy-injected
  secret for `api.kaggle.com`** (Bearer). No env var holds it. The official CLI checks
  the token by sending it in a request body (introspection), which the proxy cannot
  fill, so use **`tools/kaggle_cli.py`** (skips introspection, sets username) — e.g.
  `python -I tools/kaggle_cli.py kernels list --mine`. The owner's tokens expire in
  ~24 h; if calls return 401, ask the owner to save a fresh token via the credential form.
  **Never ask for or paste keys in chat; never commit them.**
- Quota check: `kagglesdk` → `kernels_api_client.get_accelerator_quota_statistics`.
- Caching plan (to save GPU quota and time):
  1. Free **CPU sessions** do all non-GPU work: dataset subsets, calibration mix,
     tokenized WikiText, wheelhouse of pinned packages, BF16 weight cache; chained into
     later notebooks via `kernel_sources` (kernel outputs mounted under `/kaggle/input`).
  2. llama.cpp CUDA build (sm_75 only) compiled once and reused (try in a CPU session if
     `nvcc` exists there).
  3. GGUF conversion + Q4_K_M quantization run on CPU **in parallel with AWQ** inside the
     T4×2 quantization session (satisfies "on Kaggle T4×2", costs no extra GPU time).
  4. Notebooks pushed and run headless via the API (no idle editor time); results are
     written incrementally and sessions can resume.
  5. If the account allows two concurrent GPU sessions, run independent steps in parallel.
- Session-hour estimate: pilot ~0.5, quantization ~1.5, eval bf16 ~1 / awq ~1.25 /
  q4km ~1.5, reserve ~2 → ~8 h; the 10–15 h budget leaves room for the D20 systems grid.
  The weekly quota (30 h) is not the constraint; the owner's budget is.

## 6. Other access

- Hugging Face: proxy-injected fine-grained token for `huggingface.co` (user `Jint3x`,
  has repo write). Libraries that need a token variable: set a placeholder
  (`HF_TOKEN=hf_proxy_injected`), the proxy overwrites the header.
- Network hosts allowed in the agent environment: kaggle.com, www.kaggle.com,
  api.kaggle.com, storage.googleapis.com, huggingface.co and HF CDN/xet hosts.
- GitHub: repo `Jint3x/Quantization_Coursework` (public, default branch `main`). Push
  access works since 2026-12-07 (remote URL uses the mixed-case name). Push only as part
  of a step the owner approved.
- **Lesson:** in shell commands, chain `git commit` after validation with `&&` (a broken
  YAML was once committed because the commit ran on its own line; fixed in the next commit).
- Agent environment also allows `us.aws.cdn.hf.co` (HF file CDN) for local testing.

## 7. Planned steps and status

| # | Step | Status |
|---|---|---|
| 1 | Repo skeleton, configs, AGENTS/JOURNAL/docs drafts | done (local commit) |
| 2 | Push to GitHub | done (3845196) |
| 3 | Kaggle CPU preparation session (data, calibration, weight cache, llama.cpp build) | done (runs/2026-12-07_03_prep_cpu_1) |
| 4 | Pilot on T4×2 (≤60 min cap): toolchain, engines, throughput, quota accounting | **in progress** — attempts 1–10 done/failed/cancelled (see JOURNAL); attempt 11 + Step 4b prepared, waiting for owner's go (§10) |
| 5 | Quantization session (AWQ on GPU ‖ GGUF on CPU) | pending |
| 6 | Evaluations: bf16, awq, q4km | pending |
| 7 | HF upload, collect results, tidy tables | pending |
| 8 | Analysis/diagrams (later, with the owner) | pending |

Open technical risks to check in the pilot: vLLM support on T4 (sm75) for this model;
running the GGUF model under the same benchmark harness (try vLLM GGUF loader first,
fallback llama.cpp / llama-cpp-python); AWQ runtime on T4; Kaggle image versions.

## 8. Data facts (Step 3, verified locally and deterministic)

- WikiText-2 test: 289,409 tokens → 141 windows of 2048, 288,627 scored tokens.
- Benchmarks: MMLU 57 subjects × 20 = 1140 (+285 dev few-shot), HellaSwag 1000, GSM8K 250.
  `data/manifests/lm_eval_samples.json` maps lm-eval task names → row indices
  (GSM8K stored under key `gsm8k`; the lm-eval task variant is chosen in the pilot).
- Calibration: 256 samples, 161,606 tokens (73 truncated at 1024), 0 overlaps.
  Sources/decisions D16–D19 in `docs/decisions.md`.
- llama.cpp pinned to tag v1.1.1 = commit 1579b02545274244eb159d204218d8dfab37baf0.
- Prep code: `src/quantlab/{data_prep,hfdata,artifacts,env,runlog,config}.py`,
  `src/quantlab/steps/prep_cpu.py`; Kaggle run tooling: `tools/kaggle_run.py`
  (`prepare` → `push` → `wait` → `fetch --pattern`), `tools/kaggle_cli.py`.

- **Step 3 result (Kaggle):** all data files byte-identical to the local test; copied to
  `data/`. Kaggle cache = output of kernel `jint3x/qc-03-prep-cpu` **version 1**:
  `cache/granite-4.2-8b-bf16/` (17.59 GB, SHA-256 verified) and `cache/llama.cpp/`
  (`cpu/bin/*` static CPU tools, `src/` convert_hf_to_gguf.py + gguf-py). Mount it in later
  notebooks with `"kernel_sources": ["jint3x/qc-03-prep-cpu"]` (appears under
  `/kaggle/input/qc-03-prep-cpu/` — verify the exact path in the pilot).
- Kaggle CPU image has **no nvcc** → llama.cpp CUDA build must happen in a GPU session.
- Kaggle base image ships newer transformers/huggingface_hub (hub ≥1.x); pinning
  transformers 4.57.1 downgrades hub to 0.36.2 (harmless conflicts with gradio/diffusers).
- CPU sessions consume **no GPU quota** (verified: 0 s before/after).
- Fetching kernel outputs needs host `www.kaggleusercontent.com` (now allowed). Always
  fetch with `--pattern '^(small/|<slug>\.log)'` so the big cache is not downloaded.

## 9. Repository conventions

- `config/experiment.yaml` is the single source of truth for settings; code reads it.
- Each Kaggle run → `runs/<YYYY-MM-DD>_<step>_<n>/` with logs, environment snapshot
  (pip freeze, nvidia-smi, CPU/RAM, image), timings, quota before/after, Kaggle
  kernel ref + version, git commit of the code used. **Runs are immutable**; reruns get a
  new folder; failed runs are kept and explained in `JOURNAL.md`.
- Raw outputs: `results/raw/<model_id>/`; combined tidy CSVs: `results/tables/`.
- Per-token data as compressed Parquet; no file > ~50 MB in git.
- Kaggle notebooks run code from this public repo **at a pinned commit** (recorded in the run folder).
- Commits end with the attribution trailer required by the session.

## 10. Step 4 (pilot) — state for resuming after context compression

**Approved by the owner: "Go with step 4" (2026-12-07).** Pilot = one Kaggle T4×2 run,
hard cap `--timeout 3600`, internal deadline ~52 min, purpose: verify toolchain and measure
real speeds/timings to fix the final plan & GPU budget. Then report + propose Step 5.

### Research findings (verified from sources, 2026-12-07)
- **vLLM 0.34.0** (2026-11-16; docs cloned from GitHub tag v0.34.0 because docs.vllm.ai is
  blocked): supports **compute capability ≥ 7.5 (T4)**; CUDA arch list includes 7.5;
  Marlin built for sm75 (`MARLIN_SM75_ARCHS`; Turing lacks only Marlin MXFP4). Hardware
  table: AWQ ✅ Turing, GGUF ✅ Turing. Default wheel variant **cu129**:
  `pip install vllm --extra-index-url https://download.pytorch.org/whl/cu129` or
  `uv pip install vllm --torch-backend=cu129`. Pins: torch==2.14.0,
  transformers>=5.16.1,<5.23, compressed-tensors==0.17.0, flashinfer-python==0.7.3.
  PyPI torch 2.14.0 default = **CUDA 13 (needs driver R580+)** → use cu129 index.
- **GGUF in vLLM moved to plugin** `vllm-gguf-plugin==0.0.5` ("highly experimental");
  use base-model tokenizer (`tokenizer=`) and if needed `hf_config_path=`.
- **llmcompressor 0.15.0**: torch>=2.10,<=2.14.1, transformers>=5.15,<=5.21,
  compressed-tensors==0.20.1, datasets>=4.8.4, accelerate>=1.15 → **conflicts with vLLM**
  (compressed-tensors 0.17 vs 0.20.1) → **two separate venvs** (quant / eval), built with
  `uv` 0.13.13. Must verify vLLM (ct 0.17) loads an AWQ checkpoint written with ct 0.20.1.
  New API: `from llmcompressor.modifiers.transform.awq import AWQModifier`;
  `from llmcompressor.modifiers.quantization import QuantizationModifier`;
  recipe `[AWQModifier(duo_scaling=True), QuantizationModifier(ignore=["lm_head"],
  scheme="W4A16_ASYM", targets=["Linear"])]`; `GraniteForCausalLM` is in the default AWQ
  mapping registry. `oneshot(model=..., dataset=HF Dataset with input_ids, recipe=...,
  max_seq_length=..., num_calibration_samples=..., pipeline="independent")`.
- **lm-eval 0.4.13**: `lm_eval.models.vllm_causallms.VLLM(pretrained=..., dtype="half",
  tensor_parallel_size=2, enable_thinking=False, ...)` (model is `lm.model`, a vllm.LLM);
  `lm_eval.simple_evaluate(model=<LM instance>, tasks=[...], num_fewshot=..., samples={task:
  [idx]}, apply_chat_template=..., fewshot_as_multiturn=..., gen_kwargs=..., log_samples=True)`
  — load the model once, call per task group. `samples` and `limit` are exclusive.
  Tasks: `mmlu_<subject>` (cais/mmlu, test, 5-shot from dev with first_n),
  `hellaswag` (Rowan/hellaswag validation), `gsm8k_cot` (openai/gsm8k main test,
  8-shot, until ["Q:", "</s>", "<|im_end|>"], greedy). Our manifest indices match these.
- **ibm-granite/granite-4.2-3b** exists, rev `4e9c275e232f10211ec88644d106a1f6a1b60e06`,
  same arch (granite, 40 layers, hidden 2560, MLP 8192, vocab 100352, untied) → used as a
  cheap stand-in in the pilot for AWQ / GGUF / vLLM-quant tests.
- llama.cpp `convert_hf_to_gguf.py` requirements: transformers==4.57.6, torch (CPU ok),
  numpy, sentencepiece, protobuf<5, gguf (from `gguf-py`).

### Finding 2026-12-07: vLLM CUDA variants (checked before the pilot)
- vLLM **0.33+ PyPI wheels are built with CUDA 13.0 only** (release pipeline; docs still say 12.9),
  and torch 2.14.0 has **no cu129 wheels** (only cu126/cu130) → vLLM 0.34.0 needs torch 2.14.0+cu130
  and a **driver ≥ 580**. vLLM **0.32.0** has a `+cu129` wheel on GitHub releases
  (torch 2.13.0+cu129, transformers 5.19.0, ct 0.17.0, sm75 in arch list).
- The pilot reads the driver (`nvidia-smi`) and picks: ≥580 → vLLM 0.34.0/cu130, else
  vLLM 0.32.0+cu129 (`pilot_gpu.EVAL_VARIANTS`, result in `status.json` → `eval_variant`).
  The same variant must then be used for every model in Step 6.
- Both variants and the quant venv (llmcompressor 0.15.0 → torch 2.13.0+cu129, transformers 5.21.0,
  ct 0.20.1) and the convert venv (transformers 4.57.6, torch 2.11.0+cpu) resolve with `uv pip compile`.
- llm-compressor: default pipeline "independent" → sequential onloading; model is loaded on CPU and
  layers go to cuda:0. For the 8B run consider `sequential_offload_device="cuda:1"`.
- uv is called as `python -m uv` (pip-installed into the Kaggle Python).

### Pilot attempt 2 results (runs/2026-12-07_04_pilot_gpu_2) and fixes for attempt 3
- Kaggle GPU image: driver 580.178.04, CUDA 13.0.3, Python 3.13.16, 32 GB RAM, 4 vCPU →
  eval variant **cu130 / vLLM 0.34.0** chosen. Venv installs: eval 128 s, quant 43 s, convert 5 s.
- Cache mount path: `/kaggle/input/notebooks/jint3x/qc-03-prep-cpu/cache/...` (GCS FUSE,
  sequential read 240 MB/s). **vLLM lazy/mmap loading from it is ~727 s per 5 GB shard** →
  copy weights to `/tmp` first (`copy_bf16_local`). vLLM's "Available RAM" (cgroup incl. page
  cache) showed 3.2 GiB — misleading, not real pressure.
- `subprocess.run(timeout=)` left vLLM workers alive (8.5 GB VRAM) → probes now in own process
  group (`killpg`), plus `free_gpus()` after each.
- AWQ FP16 loss overflow in last layer → `quantlab.awq_patches.apply()` (D21), validated by
  `tests/test_awq_patch_cpu.py` (needs a dir with the granite tokenizer files). Use it in Step 5.
- `convert_hf_to_gguf.py` (v1.1.1) imports package `conversion/` → Step 3 cache is incomplete;
  pilot clones full llama.cpp to `/tmp/llama.cpp-src` (also used for the CUDA build).
- CUDA build: CMake lacked `CUDA::cuda_driver` → pass `-DCUDA_cuda_driver_LIBRARY=<libcuda>`.
- vLLM on T4: attention backend TRITON_ATTN (FA2 needs sm80), symm-mem/flashinfer all-reduce
  unavailable → custom all-reduce + PyNCCL. Default compile mode + CUDA graphs enabled.
- `hf_ppl_probe` now also logs max |activation| per layer / MLP output vs FP16 limit 65,504.
- kaggle_run quota `timeUsed` is formatted oddly ("2104.315.0s"); `gpu_quota_used_s` added by hand.

### Fail-fast policy (owner request 2026-12-07) — applies to every future Kaggle run
- `Runner(..., fail_fast=True)` for GPU sessions: the first failed task aborts the session
  (`RunAborted`), status/logs saved first. Failed runs are still fetched and committed.
- `pilot_gpu.run_logged(..., timeout, milestones=[(marker, deadline_s)])` kills the process
  group on: fatal log pattern (`FATAL_PATTERNS`, incl. `QL_FATAL`), missed milestone
  (probes print `QL_STAGE loaded`, `QL_STAGE speed_done`), or hard timeout; then `free_gpus()`.
  Move this helper to a shared module when writing Step 5/6 orchestrators.
- Probes exit non-zero at their first internal error (`stop_if_errors`, non-finite logits).
- Things confirmed in earlier attempts and not needed as inputs are skipped on reruns
  (`pilot_gpu.CONFIRMED`, status state "confirmed"). Owner wants this reuse generally.
- Attempt 3 (runs/2026-12-07_04_pilot_gpu_3) waited ~30 min in the queue (no T4x2 free) and
  was cancelled by the owner — 0 s quota. Queue waits are free but can be long.
- **Preflight before every push:** `kaggle_run.py prepare` runs `pyflakes` on src/tools/kaggle/tests
  and `tools/dryrun_<name>.py` (stubbed full control-flow run) if present; write a dry-run
  script for every new step orchestrator (Step 5/6). Attempt 4 died on a NameError after 4 s
  (13 s quota) — that is what this prevents.
- **Queue pattern (2026-12-07):** pilot attempts 2, 4, 6 got a T4×2 within ~10–20 s of the push;
  attempts 1, 3, 5 stayed QUEUED (4, 30, 5 min) until the owner cancelled them. Each run pushed
  right after a cancel started at once; runs pushed after a finished/errored session hung.
  Attempts 7, 8, 9 then also queued right after a cancel → hypothesis rejected; most likely
  simply no free T4×2 machines at that time (~16:20–16:31 UTC). Practical rule: if a push is still QUEUED after ~3 min, tell the
  owner (they have been cancelling and asking for a re-push, which then started promptly).
- Note: `kernel_sources` mounts the **latest** version's output of a kernel; a later failed
  version of the same kernel would replace what downstream notebooks see.

### RESUME HERE (state at 2026-12-07 ~17:30 UTC)
- Attempt 10 (runs/2026-12-07_04_pilot_gpu_10, 2019 s GPU) confirmed vLLM BF16 TP2, HF FP16 PPL,
  AWQ 3B with patch, GGUF F16 convert; failed at `llama-quantize` (exec bit lost in kernel output).
  GPU used so far: 4463 s (≈1.24 h).
- New **Step 4b** (free CPU session): `kaggle/04b_llamacpp_cuda/`, `src/quantlab/steps/build_llamacpp_cuda.py`,
  CUDA 13.0 toolkit from PyPI (`prep.llama_cpp.cuda_cpu_build` in experiment.yaml, incl.
  `nvidia-nvml-dev` for `nvml.h`), output `cache/llama.cpp-cuda.tar.gz` (tar keeps exec bit).
  Dry run: `tools/dryrun_llamacpp.py`.
- **Attempt 11** of the pilot: kernel_sources = qc-03-prep-cpu + qc-04b-llamacpp-cuda; no GPU build;
  CPU tools copied+chmod to /tmp; 8B checks in CONFIRMED; order: llama bins → GGUF 3B → llama.cpp
  CUDA tests (bench 1/2 GPU, perplexity + KLD) → venvs → AWQ 3B → vLLM AWQ 3B → vLLM GGUF 3B.
- Order of pushes once the owner says go: 4b first (`prepare 04b_llamacpp_cuda`, push without
  accelerator, `--timeout 10800`), wait until COMPLETE, then the pilot (`--accelerator NvidiaTeslaT4
  --timeout 3600`). Pending owner decision: AWQ 8B calibration size (full 161,606 tokens ≈ 2.8 h est.).

### Open design issue (to decide with the owner after the pilot)
KLD "exact over full vocab with reference co-loaded" (D7) does not fit if the quantized
model is dequantized to FP16 in HF (17.6 + 17.6 GB > 30 GB). Plan: compute PPL/KLD for
all three models with the **same engine (HF transformers, FP16 compute, dequantized
weights)** in one session: reference pass writes FP16 logits to local disk (~58 GB for
288,627 tokens × 100,352) → quantized passes read them. Needs enough disk; the pilot
measures free disk and write speed. Fallback: store top-K reference log-probs + tail mass
(K≈1024, near-exact, bounded error). Also run llama.cpp `llama-perplexity` (with its own
`--kl-divergence`) on F16/Q4_K_M GGUF as an engine-level cross-check.

### Pilot design (files being written)
- `src/quantlab/gpumon.py` (done): nvidia-smi sampler at 10 Hz → CSV + marks + energy.
- `src/quantlab/probes/` (to write): `vllm_probe.py` (venv-eval: load via lm-eval VLLM,
  chat check w/o thinking, speed cases b1/b8 × prompt 512 × gen 128 with prefix caching
  off, lm-eval smoke: MMLU 1/subject=57, HellaSwag 50, GSM8K 10 with chat template +
  multiturn + max_gen_toks=500), `hf_ppl_probe.py` (venv-quant: FP16 device_map over 2
  GPUs, 4 windows, NaN check, time, VRAM, disk write speed of FP16 logits),
  `awq_probe.py` (venv-quant: AWQ on granite-4.2-3b with 32×512 calibration tokens from
  data/calibration, FP16, time/VRAM/RAM), GGUF probe (convert 3B → F16 → Q4_K_M with
  cached CPU tools; llama-bench + llama-perplexity with CUDA build; vLLM GGUF plugin load).
- `src/quantlab/steps/pilot_gpu.py` orchestrates (Runner tasks, deadline guard),
  starts llama.cpp CUDA (sm_75) build in background at start (GPU image has nvcc? check),
  copies CUDA binaries to `/kaggle/working/cache/llama.cpp-cuda/` for reuse.
- `kaggle/04_pilot_gpu/` (kernel_sources: jint3x/qc-03-prep-cpu; push with
  `--accelerator NvidiaTeslaT4 --timeout 3600`). Locate the mounted cache by globbing
  `/kaggle/input/**/granite-4.2-8b-bf16/config.json`.
