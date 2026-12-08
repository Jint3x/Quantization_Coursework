# Verified facts — knowledge base for agents / new sessions

Agent-facing (English, like AGENTS.md). Everything here was **tested on Kaggle or locally**
unless marked *(source only)*. Each fact names the run folder that shows it, so it can be
checked. The Bulgarian narrative of the same events is in `JOURNAL.md`; decisions are in
`docs/decisions.md`; exact versions in `config/versions.yaml`.

Status at the end of Step 4 (2026-12-07 ~19:30 UTC): **pilot finished, every tool verified.**

---

## 1. GPU quota ledger

| Run | GPU quota used | Outcome |
|---|---|---|
| pilot 1, 3, 5, 7, 8, 9, 11, 13, 15 | 0 s each | cancelled while QUEUED (no T4×2 free) |
| pilot 2 | 2104 s | partial: venvs ok; vLLM timeout (FUSE mmap), AWQ FP16 overflow |
| pilot 4 | 13 s | NameError in orchestrator (led to preflight) |
| pilot 6 | 326 s | CMake could not find libcuda (stopped early, fail-fast) |
| pilot 10 | 2019 s | 8B checks ok; `llama-quantize` Permission denied |
| between 10 and 14 | 67 s | charged although attempts 11–13 never ran (cancelled sessions?) |
| pilot 12 | — | push accepted, no session ever appeared |
| pilot 14 | 71 s | my bug: download used a venv not built yet |
| pilot 16 | 1611 s | **all tasks ok** |
| CPU sessions (Step 3, 4b) | 0 s | CPU sessions never use GPU quota |
| **Total** | **6212 s ≈ 1.73 h** | owner budget: 10–15 h for the whole project |

Quota numbers come from `quota_before` / `quota_after` in each `runs/*/run.json`
(`gpuQuota.timeUsed`, oddly formatted like `"6211.956.0s"` → read as 6211.956 s).

## 2. Kaggle platform

- **GPU image** (pilot 2): driver 580.178.04, CUDA 13.0.3, nvcc 13.0.88, Python 3.13.16, 2× T4
  (15,360 MiB, cc 7.5), 4 vCPU, 32 GB RAM, no swap, `/tmp` 2.6 TB free. libcuda in
  `/usr/local/nvidia/lib64` (only on `LD_LIBRARY_PATH`); libcudart/libcublas 13 in
  `/usr/local/cuda/lib64` (found by the loader without extra settings, pilot 14/16).
- **CPU image** (Step 3): Python 3.13.18, 4 vCPU, 32 GB RAM, **no nvcc**.
- **T4×2 counts 1× wall time** against the quota (pilot 2: 2086 s run → 2104 s quota).
- **Kernel outputs** mounted via `kernel_sources` appear under
  `/kaggle/input/notebooks/<user>/<slug>/...` (GCS FUSE, ~240 MB/s sequential read).
  Locate files with `glob("/kaggle/input/**/<name>", recursive=True)`.
  - mmap/lazy reads from this mount are extremely slow (vLLM: ~727 s per 5 GB shard, pilot 2)
    → **copy weights to `/tmp` first** (17.6 GB in 100–125 s).
  - **Files lose their executable bit** (pilot 10) → ship binaries in a tar
    (Step 4b) or copy + `chmod` (pilot 16 does this for the Step 3 CPU tools).
  - `kernel_sources` mounts the **latest version's** output: a later failed version of the
    upstream kernel would replace what downstream notebooks see. Do not re-run
    `qc-03-prep-cpu` or `qc-04b-llamacpp-cuda` casually.
- **Queue:** T4×2 sessions often stay QUEUED for minutes (attempts 1, 3, 5, 7, 8, 9, 11, 13, 15);
  no pattern found. Rule: if still QUEUED after ~3 min, tell the owner; they cancel and ask for a
  re-push. A re-push is a **new run folder** (runs are immutable).
- **Status API rate limit (429 Too Many Requests)** since ~17:20 UTC on 2026-12-07, even at one
  call per 3–10 min; `kernels list --mine` (different endpoint) still worked and shows
  `lastRunTime`. The owner reports run state manually; `fetch` worked as soon as a run ended.
  Poll at most every 3 min (owner's choice) and never in a tight loop.
- Harmless noise in our venvs: `Error in sitecustomize … No module named 'wrapt'`.

## 3. Our environments (uv 0.13.13, `python -m uv`)

| venv | key packages | build time on Kaggle |
|---|---|---|
| `/tmp/venv-eval` | vLLM 0.34.0, torch 2.14.0+cu130, transformers 5.22.2, compressed-tensors 0.17.0, lm-eval 0.4.13, vllm-gguf-plugin 0.0.5 | 82–128 s |
| `/tmp/venv-quant` | llmcompressor 0.15.0, torch 2.13.0+cu129, transformers 5.21.0, compressed-tensors 0.20.1 | 43–108 s |
| `/tmp/venv-convert` | transformers 4.57.6, torch 2.11.0+cpu, huggingface-hub 0.36.2 (llama.cpp convert script) | 5–15 s |

- vLLM 0.33+ PyPI wheels are CUDA 13.0 only; torch 2.14 has no cu129 wheels. Driver 580 → the
  **cu130 variant is used and must stay the same for all models** (`pilot_gpu.EVAL_VARIANTS`).
- vLLM and llm-compressor conflict (compressed-tensors 0.17 vs 0.20.1) → separate venvs.
  **A checkpoint written with ct 0.20.1 loads fine in vLLM with ct 0.17** (pilot 16).
- `pilot_gpu.VENV_OF_TASK` records which interpreter each task uses; the dry run checks that
  the venv is built before the task (pilot 14 failed on exactly this).

## 4. Engines — what works on T4

### vLLM 0.34.0
- **Original 8B, FP16, TP=2** (pilot 10): load 422 s (process start ≈110 s, weights 82 s,
  `torch.compile` 58 s, profiling + CUDA graphs ≈120 s); 12,957 MiB per GPU; KV cache
  45,056 tokens (3.44 GiB/GPU). Attention backend TRITON_ATTN (FA2 needs sm80); custom
  all-reduce + PyNCCL. Chat without thinking correct.
  - b1, 512 in / 128 out: prefill 1576 tok/s (TTFT 0.33 s), decode 25.7 tok/s (TPOT 39 ms), 5.5 J/token.
  - b8: prefill 1608 tok/s, decode 152 tok/s total (19/request), 1.19 J/token.
  - GPUs sit at the 70 W power cap (~67 W, 99 % util, 800–1170 MHz).
  - lm-eval smoke: MMLU 57 q 82.5 % (332 s, mostly per-subject loading overhead), HellaSwag 50
    acc_norm 0.68 (50 s), GSM8K 10: 10/10 (42 s).
- **AWQ 3B (compressed-tensors, pack-quantized)** (pilot 16): loads in 178 s on 1 GPU,
  **`MarlinLinearKernel`** (sm75 Marlin works), answers correct. b1: prefill 2000 tok/s,
  decode 69.8 tok/s, 1.26 J/token; b8: decode 328 tok/s total, 0.38 J/token.
- **GGUF via `vllm-gguf-plugin` 0.0.5: NOT usable** (pilot 16). Loads in 349 s with 245
  warnings "Attempted to load weight … with dtype … into parameter with dtype float16";
  output degenerates (pens prompt → "A shop sells pens." repeated); prefill 188 tok/s
  (llama.cpp: 2469). The same GGUF is fine in llama.cpp → plugin problem. Decision D22.

### HF transformers (venv-quant), FP16 over 2 GPUs (`device_map`)
- Pilot 10, 8B, 4 windows × 2048: load 55 s; 3.56 s/window (576 tok/s) → full WikiText-2
  (141 windows) ≈ 8.5 min; VRAM 10.5 + 9.8 GiB. 0 non-finite logits.
- **Max activation 12,272** (MLP output, last layer) vs FP16 max 65,504; residual stream
  ≈10,640 from layer 5 on ("massive activations"). FP16 is enough, margin ~5×.
- PPL on those 4 windows = **27.2 — looks high, unexplained** (see §8).
- Writing FP16 logits: 411 MB/window, 468 MB/s write, 1085 MB/s read → full reference
  ≈ 57.9 GB, feasible on `/tmp`.

### llama.cpp (tag v1.1.1, commit 1579b02), CUDA sm_75 build from Step 4b
- Binaries: `cache/llama.cpp-cuda.tar.gz` in the output of kernel `jint3x/qc-04b-llamacpp-cuda`
  version 1 (490.6 MB, sha256 `c1ba71926ad39ef6b649aac71bdec3cd2f5c677e23399b9236486b5c74fc1411`).
  ggml linked statically (~100 MB per program), libcudart/libcublas 13 dynamically.
  `--list-devices` shows both T4 (VMM: no). Pilot extracts to `/tmp/llama-cuda/bin`.
- CPU tools (Step 3 cache, `cache/llama.cpp/cpu/bin`) work after copy + chmod.
- **3B results (pilot 16)**, `llama-bench -p 512 -n 128 -r 3`:

  | model | GPUs | prefill 512 tok/s | decode 128 tok/s |
  |---|---|---|---|
  | Q4_K_M | 1 | 2469 | 77.8 |
  | F16 | 1 | 2806 | 35.3 |
  | Q4_K_M | 2 (layer split) | 2387 | 86.5 |
  | F16 | 2 (layer split) | 3076 | 37.2 |

- **`llama-perplexity` KLD works** (`--kl-divergence-base FILE` on F16, then
  `--kl-divergence-base FILE --kl-divergence` on Q4_K_M). 3B, `-c 2048 --chunks 4`:
  PPL 17.52 → 18.03 (ratio 1.029 ± 0.011), mean KLD 0.149, median 0.073, p99 1.23,
  same top token 81.0 %, RMS Δp 9.3 %. Each run ~10 s.
  - The base file was 821 MB for 4 chunks = 4 × 1024 scored tokens × 100,352 × 2 bytes →
    **llama-perplexity scores only the second half of each window** (default), stores uint16
    log-probs. Full WikiText-2 (141 chunks) ≈ 29 GB. Its PPL is therefore **not** directly
    comparable to our D16 definition (all tokens but the first); BOS handling of llama.cpp for
    this GGUF is also unchecked (§8).

## 5. Quantization tools

### AWQ (llm-compressor 0.15.0)
- Recipe: `[AWQModifier(duo_scaling=True), QuantizationModifier(ignore=["lm_head"],
  scheme="W4A16_ASYM", targets=["Linear"])]`, `oneshot(..., pipeline="independent")`;
  `GraniteForCausalLM` is in the default AWQ mapping registry. Code: `src/quantlab/probes/awq_probe.py`.
- **FP16 overflow fix is required** (D21, `quantlab.awq_patches.apply()`): without it the last
  layer fails with "No finite loss" (pilot 2, reproduced by `tests/test_awq_patch_cpu.py`).
  With it: 2400 loss evaluations, 0 non-finite, max reference activation 12,392 (pilots 10, 16).
- 3B, 32 × 512 = 13,034 calibration tokens: oneshot 301–322 s, VRAM peak 1.3 GiB,
  CPU RAM peak 9.4–14.8 GiB, save 9 s, 2.67 GB checkpoint.
- **8B estimate** with the agreed 256 × 1024 (161,606 tokens):
  $t \approx 322\,\text{s} \times \tfrac{8.8}{3.4} \times \tfrac{161{,}606}{13{,}034} \approx 2.8\,\text{h}$
  (rough, linear scaling; owner decision pending). The model is loaded on CPU and layers are
  onloaded to cuda:0; consider `sequential_offload_device="cuda:1"`. CPU RAM is 32 GB and the
  BF16 8B is 17.6 GB → watch RAM.

### GGUF (llama.cpp)
- `convert_hf_to_gguf.py` needs the **full llama.cpp checkout** (it imports `conversion/`,
  missing from the Step 3 cache) → `clone_llama_src` (depth 1 at the pinned tag, ~5–10 s),
  run with `PYTHONPATH=<src>/gguf-py` and `/tmp/venv-convert`.
- 3B: convert to F16 65–150 s (7.32 GB); `llama-quantize … Q4_K_M 4` 185 s on 4 CPU threads
  (2.24 GB = 30.6 % of F16). For the 8B expect ≈2.5× (F16 ≈ 17.6 GB, Q4_K_M ≈ 5 GB).

## 6. Building llama.cpp with CUDA without a GPU (Step 4b recipe)

- Building inside a GPU session is too slow (52 % after 33 min, pilot 10) → free CPU session.
- CUDA 13.0 toolkit from PyPI into a venv (`prep.llama_cpp.cuda_cpu_build.toolkit_pip`):
  nvcc/runtime/cublas/cccl/crt/nvvm 13.0.x **plus `nvidia-nvml-dev==13.0.87`** (ggml-cuda
  includes `nvml.h`; found by a local test build).
- Layout fixes: symlinks `targets/x86_64-linux → .`, `lib64 → lib`, `lib*.so → lib*.so.13`
  (nvcc.profile and CMake expect the standard layout).
- CMake: `-DGGML_CUDA_NO_VMM=ON` (no driver lib needed), `-DCMAKE_CUDA_ARCHITECTURES=75`,
  `-DCMAKE_CUDA_COMPILER=<root>/bin/nvcc -DCUDAToolkit_ROOT=<root>`.
- Time: 1952 s on Kaggle CPU (4 cores); 15 min in the agent container (4 cores).
- Code: `src/quantlab/steps/build_llamacpp_cuda.py`, run `runs/2026-12-07_04b_llamacpp_cuda_1`.

## 7. Working rules that proved necessary (all implemented)

- **Fail fast** (`Runner(fail_fast=True)`; `run_logged` watchdog with fatal patterns,
  milestones and hard timeout; kills the whole process group; `free_gpus()` afterwards).
  vLLM workers survive a plain `subprocess.run(timeout=)` and hold VRAM (pilot 2).
- **Preflight before every push** (`kaggle_run.py prepare`): pyflakes + `tools/dryrun_<name>.py`.
  Every new orchestrator needs a dry run; it caught/would have caught pilots 4 and 14.
- **Skip what is confirmed** (`CONFIRMED` dict, state "confirmed"), but always run tasks
  that create inputs for later tasks.
- Probes print `QL_STAGE loaded` / `QL_STAGE speed_done`, `QL_FATAL` on internal errors.
- Fetch only small outputs: `fetch <run> --pattern '^(small/|<slug>\.log)'`.
- Chain `git commit` after validation with `&&`. Commit run folders immediately after push
  and after fetch.

## 8. Open questions to settle in Steps 5–6

1. **PPL 27.2 (8B, HF, 4 windows)** seems high. Check: full 141 windows; per-window values;
   compare with llama.cpp on the F16 GGUF with matching scoring.
2. **Tokenization identity**: `llama-tokenize` on the GGUF vs the HF tokenizer on the WikiText
   text and on chat prompts; whether llama.cpp adds BOS for this GGUF (`add_bos_token`
   metadata). Free check on CPU; required before comparing engines (D16: no BOS).
3. **Can HF transformers load the Granite Q4_K_M GGUF dequantized** (`gguf_file=`)? If yes,
   PPL/KLD for all three in one engine; if not, llama.cpp numbers for Q4_K_M (D22).
4. **llama-server + lm-eval** (`gguf` / `local-completions` model type) for MMLU/HellaSwag
   log-likelihoods and GSM8K generation: not yet tested → smoke test at the end of Step 5.
5. Does the 8B Q4_K_M (≈5 GB) and the 8B AWQ (≈5.5 GB) run on **one** T4? Expected yes.
6. MMLU per-subject overhead in lm-eval (332 s for 57 questions): pre-cache HF datasets or
   group subjects to cut time.
7. vLLM `torch.compile` cache could be saved to the kernel output and reused across sessions.
8. AWQ 8B time and RAM (estimate above).

## 9. Tool API notes (from sources, used by the pilot code)

- **lm-eval 0.4.13**: `lm_eval.models.vllm_causallms.VLLM(pretrained=..., dtype="half",
  tensor_parallel_size=2, enable_thinking=False, ...)` (engine is `lm.model`, a `vllm.LLM`);
  `lm_eval.simple_evaluate(model=<LM instance>, tasks=[...], num_fewshot=..., samples={task: [idx]},
  apply_chat_template=..., fewshot_as_multiturn=..., gen_kwargs=..., log_samples=True)` — load
  the model once, call per task group; `samples` and `limit` are mutually exclusive.
  Tasks: `mmlu_<subject>` (cais/mmlu test, 5-shot from dev, first_n), `hellaswag`
  (Rowan/hellaswag validation), `gsm8k_cot` (openai/gsm8k main test, 8-shot,
  until `["Q:", "</s>", "<|im_end|>"]`). Our manifest indices (`data/manifests/lm_eval_samples.json`)
  match these. Code: `src/quantlab/probes/vllm_probe.py`.
- **llm-compressor 0.15.0** pins: torch >=2.10,<=2.14.1; transformers >=5.15,<=5.21;
  compressed-tensors 0.20.1; datasets >=4.8.4; accelerate >=1.15. Imports:
  `from llmcompressor.modifiers.transform.awq import AWQModifier`,
  `from llmcompressor.modifiers.quantization import QuantizationModifier`.
- **vLLM 0.34.0** supports cc ≥ 7.5; Marlin built for sm75 (`MARLIN_SM75_ARCHS`). Pins:
  torch 2.14.0, transformers >=5.16.1,<5.23, compressed-tensors 0.17.0, flashinfer-python 0.7.3.
  vLLM 0.32.0 has a `+cu129` wheel on GitHub releases (fallback for drivers < 580).
  docs.vllm.ai is blocked from the agent container → read docs from the GitHub tag.
- **Stand-in model** for cheap tests: `ibm-granite/granite-4.2-3b` rev
  `4e9c275e232f10211ec88644d106a1f6a1b60e06` (same architecture: 40 layers, hidden 2560,
  MLP 8192, vocab 100352, untied).
- `convert_hf_to_gguf.py` requirements: transformers 4.57.6, torch (CPU), numpy,
  sentencepiece, protobuf<5, gguf (from `gguf-py`).
- Older full notes (pre-pilot research, pilot design) are in git history of AGENTS.md §10
  (commit `67e8fc1`).

## 10. lm-eval GGUF client vs llama-server (checked in source, 2026-12-08)

Prompted by the owner's other agent. Source-checked, then **verified on CPU (see §11)**.

- **lm-eval 0.4.13 (`lm_eval/models/gguf.py`) cannot score MMLU/HellaSwag against our llama-server.**
  `loglikelihood` posts `/v1/completions` with `echo=True, max_tokens=1, logprobs=10` and parses
  the legacy OpenAI format (`text_offset`, `tokens`, `token_logprobs`, `top_logprobs`).
  llama.cpp v1.1.1 (commit 1579b02) **rejects `echo`** (`tools/server/server-common.cpp`:
  "Only no echo is supported") and returns logprobs as `logprobs.content[{id, token, logprob,
  top_logprobs}]`. Result: every log-likelihood request errors (3 retries, then RuntimeError).
- 0.4.13 `generate_until` also sends **no `max_tokens`** → GSM8K's 500-token cap (D10) would be ignored.
- **Fix:** lm-eval PR #4012 "gguf: support modern llama.cpp logprobs format", merged to main as
  **`ad8737ae`** (2026-09-10), i.e. *after* v0.4.13 (2026-09-01); no release contains it yet
  (main = 0.4.14.dev0). It tokenizes via the server's `/tokenize`, then scores each continuation
  token with one `/v1/completions` call (`prompt` = token ids, `max_tokens=1`, `logprobs=2`,
  `logit_bias=[[target, 100]]`), relying on llama.cpp reporting the **pre-sampling** logprob; it
  honours `max_gen_toks`; requests run in parallel over server slots with prefix reuse.
- Between v0.4.13 and ad8737ae the MMLU/HellaSwag/GSM8K task files and `vllm_causallms.py` are
  **unchanged** (only `api/registry.py`, 2 lines of `evaluator.py`, `models/gguf.py` and unrelated
  files) → pinning the eval venv to `lm-eval @ git+…@ad8737ae` keeps the vLLM path identical.
- **Still missing even after the fix:** `GGUFLM` has no `apply_chat_template` (base `LM` raises
  NotImplementedError) → GSM8K with the chat template and `enable_thinking=False` (D10) needs a
  small subclass that renders prompts with the HF tokenizer's chat template, exactly like the vLLM path.
- **BOS:** the Granite GGUF has `tokenizer.ggml.pre = granite-docling` and no
  `tokenizer.ggml.add_bos_token` key (pilot 16 log); for that pre-tokenizer llama.cpp keeps
  `add_bos = false` (`src/llama-vocab.cpp`). So `/tokenize` with `add_special=true` adds **no BOS**
  → consistent with D16. To be confirmed empirically together with token-id identity vs HF.

## 11. GGUF evaluation path verified on CPU (2026-12-08, `runs/2026-12-08_local_gguf_lmeval_check`)

Owner-approved local test (agent container, 4 CPU cores, 15 GB RAM) with the 3B stand-in:
llama.cpp CPU build at the pinned commit, lm-eval @ `ad8737ae`, `quantlab.gguf_lm.GGUFChatLM`,
`tests/test_gguf_lmeval_cpu.py`. Items: `mmlu_abstract_algebra` #9 (5-shot), `hellaswag` #10,
`gsm8k_cot` #1 (8-shot, chat template, thinking off, max 500).

| Check | Result |
|---|---|
| Token ids, WikiText (31,180 tokens) and all scored requests: server `/tokenize` vs HF | identical, 0 mismatches; **no BOS** |
| Scores finite (F16 and Q4_K_M) | yes |
| Repeatable (F16, 2 runs) | HellaSwag bit-identical; MMLU differs by 5.7e-6 nats in one choice (prompt-cache reuse in another batch) → tolerance 1e-4 |
| Forced-token logprob (logit bias +100) vs unbiased top-1000 | 54 of 55 positions compared, max diff 8.0e-5 (1 target outside top-1000) → the trick returns the pre-sampling logprob |
| F16 GGUF vs HF transformers (BF16 weights, FP32 compute), same ids, 8 choices | max diff **0.0071 nats**, same chosen answer for both items |
| GSM8K prompt vs lm-eval's real `VLLM.apply_chat_template` | identical; ends with `<think></think>`; server prompt tokens 805 = HF 805 |
| `max_gen_toks` honoured | 500 sent (generation stopped at 300 tokens, exact_match 1); forced cap 16 → exactly 16 |

Other observations:
- 3B Q4_K_M per-choice log-likelihoods differ from F16 by up to ~3 nats on HellaSwag (MMLU
  answer for this item unchanged) — expected quantization effect, not a tooling issue.
- The model keeps writing after "The answer is N." ("But let's double-check…") until a stop
  string or the cap: GSM8K outputs may be long → generation time and truncation (D11) matter.
- Speed on CPU: one MMLU item (4 choices, ~700-token prompt) ≈ 11 s first, < 1 s with the prompt
  cache; HellaSwag item ≈ 13 s; GSM8K item ≈ 50 s (Q4_K_M). Not indicative of T4 speed.
- Local 3B Q4_K_M quantization: 71 s on 4 cores (Kaggle: 185 s).

## 12. Agent-container setup for local CPU tests (lost when the container is reclaimed)

Agent container: 4 CPU cores, 15 GB RAM, ~56 GB free disk, Python 3.13, no GPU. Recreate (≈15 min,
mostly the llama.cpp build and the 7.3 GB download) with `<S>` = scratchpad:
1. Agent venv: `python3 -m venv <S>/venv && <S>/venv/bin/pip install -r tools/requirements-agent.txt`.
2. llama.cpp at the pinned commit: `git clone https://github.com/ggml-org/llama.cpp <S>/llama.cpp &&
   git -C <S>/llama.cpp checkout 1579b02545274244eb159d204218d8dfab37baf0`; CPU build:
   `cmake -B build-cpu -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release`
   then `cmake --build build-cpu -j 4 --target llama-server llama-quantize llama-tokenize` (~10 min).
   (A local CUDA build also works with the PyPI toolkit, §6; it cannot run here — no GPU.)
3. Convert venv: `uv venv <S>/venv-conv --python 3.13 && uv pip install --python <S>/venv-conv/bin/python
   torch==2.11.0+cpu transformers==4.57.6 gguf==0.19.0 numpy==2.2.6 sentencepiece==0.2.3 protobuf==4.25.9
   --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cpu`.
4. lm-eval venv: `uv venv <S>/venv-lmeval --python 3.13 && uv pip install --python <S>/venv-lmeval/bin/python
   --torch-backend cpu torch==2.14.0 transformers==5.22.2 requests pyyaml pyarrow
   "lm-eval @ git+https://github.com/EleutherAI/lm-evaluation-harness@ad8737ae7fad24cf64e50fc7fc31397bff586b9e"`.
5. 3B stand-in: `snapshot_download('ibm-granite/granite-4.2-3b', revision='4e9c275e232f10211ec88644d106a1f6a1b60e06',
   local_dir=<S>/g3b)` (HF token via proxy: `HF_TOKEN=hf_proxy_injected`); convert:
   `PYTHONPATH=<S>/llama.cpp/gguf-py <S>/venv-conv/bin/python <S>/llama.cpp/convert_hf_to_gguf.py <S>/g3b
   --outtype f16 --outfile <S>/g3b-f16.gguf` (~1 min); `llama-quantize <S>/g3b-f16.gguf <S>/g3b-q4km.gguf Q4_K_M 4` (71 s).
6. Run the check: `HF_TOKEN=hf_proxy_injected HF_HOME=<S>/hfcache PYTHONPATH=src <S>/venv-lmeval/bin/python
   tests/test_gguf_lmeval_cpu.py --hf <S>/g3b --f16 <S>/g3b-f16.gguf --q4 <S>/g3b-q4km.gguf
   --server <S>/llama.cpp/build-cpu/bin/llama-server --out <dir>/result.json` (~6–8 min; peak RAM ≈ 7–8 GB
   for the HF BF16 model, servers are stopped before it loads).
- GitHub API access to other repos is limited in this container; public repos can be cloned
  (e.g. lm-evaluation-harness, after `add_repo`, read-only). PRs: fetch `pull/<n>/head`.
- `lm_eval.models.vllm_causallms` cannot be imported without vllm (it reads vllm's version at
  import); the test stubs the modules and `importlib.metadata.version` to call its real
  `apply_chat_template`.

## 13. Step 5 design facts (source-checked / local CPU tests, 2026-12-08)

- **llm-compressor 0.15.0 AWQ memory** (`modifiers/transform/awq/base.py`, `pipelines/cache.py`):
  `AWQModifier.offload_device` defaults to **None = keep the per-parent input cache on the execution
  GPU**; it caches the inputs of *every* parent module of the current layer (all batches) during
  the calibration pass, then smooths mapping by mapping. For the 8B with 256×1024 tokens, FP16:
  self_attn input 2.0 GiB + mlp input 2.0 GiB + down_proj input 6.25 GiB = **10.25 GiB** (the
  `v_proj→o_proj` mapping is skipped for GQA: "mappings were skipped due to incompatible shapes",
  seen in the tiny-model test). `_run_samples` keeps all reference outputs (2 GiB) plus one
  candidate's outputs (2 GiB) on the GPU. → cache on `cuda:1`, execution on `cuda:0`.
  `sequential_offload_device` (activations between layers, 2 GiB) default "cpu"; docs recommend
  `cuda:1` with >1 GPU, but cuda:1 is taken by the AWQ cache here. Tensors on a CUDA offload device
  are not pinned (pinning only applies to CPU tensors).
- The sequential pipeline calls `AWQModifier._apply_smoothing` once per subgraph: **layers + 1**
  (subgraph 1 = embeddings only, no mapping). AWQ keeps per-mapping `initial_error`, `best_error`,
  `reduction` in `_error_metrics` and clears them at finalize (our job copies them first).
  `log_sequential_error=True` would add per-subgraph SQNR (another 2 GiB cache); not used.
- Tiny random Granite (3 layers, hidden 256) on CPU: job runs end to end, saves
  `pack-quantized` W4A16 asym g128 (compressed-tensors 0.20.1, `ignore: [lm_head]`).
- `convert_hf_to_gguf.py` names the model from the directory unless `--model-name` is given
  (3B test file says `general.name: G3B`) → Step 5b passes `--model-name granite-4.2-8b`.
- **3B Q4_K_M tensor mix** (`quantlab.jobs.gguf_info`): 4.8975 bpw overall; Q4_K (4.5 bpw) for
  q/k/o, gate/up, token_embd and half of attn_v/ffn_down; Q6_K (6.5625 bpw) for `output` and the
  other half of attn_v/ffn_down; F32 for the 81 norm vectors. GGUF metadata: bos 100283,
  eos/pad 100257, no `add_bos_token` key.
- lm-eval `GGUFLM` (ad8737ae) stores `max_length` but never truncates; llama-server with
  `-c 8192 --parallel 2` gives 4096 tokens per slot = vLLM's `max_model_len 4096` in our probes.
- **Q4_K_M from a BF16 GGUF ≠ from an F16 GGUF** (3B, local, 2026-12-08): same sizes and tensor
  types, but **207 of 363 tensors differ bitwise** (Q4_K/Q6_K blocks). BF16→F16 is not lossless
  (values below the FP16 normal range lose precision / underflow), which shifts some block scales.
  Step 5b therefore quantizes from the **BF16 GGUF** (as `config/experiment.yaml` always said; the
  pilot used F16 only for speed). BF16 conversion is slower: 3B ≈ 4.8 min locally (F16 ≈ 1 min);
  `llama-quantize` from BF16 69 s (4 threads).
- `gguf_smoke` on the 3B Q4_K_M with the CPU llama-server (local): tokens identical (no BOS),
  chat answers fine, lm-eval MMLU 3 / HellaSwag 10 / GSM8K 3 — 52 log-likelihoods, all finite.

## 14. Step 5b results (runs/2026-12-08_05b_quantize_gguf_1, Kaggle T4×2, all 17 tasks ok, 1730 s)

- Timings: copy BF16 to /tmp 130 s; HF→BF16 GGUF 240 s; `llama-quantize` BF16→Q4_K_M (4 threads)
  490 s; HF→F16 GGUF 197 s; sha256 of the 3 files 171 s; venv-eval 106 s.
- **Q4_K_M: 5,347,917,984 B = 30.4 % of the BF16 GGUF (17,587,421,344 B), 4.863 bpw overall**,
  sha256 `f2d471d91f19da0ee319d144209b7aa8352464bb343291ca8aa36a52a3ff0616`.
  Mix: Q4_K (4.5 bpw) ×241 — q/k/o, gate/up, token_embd, half of attn_v and ffn_down; Q6_K
  (6.5625 bpw) ×41 — `output` + the other half of attn_v/ffn_down (component bpw 5.53); F32 ×81 norms.
  Intermediates (not kept): BF16 GGUF sha256 `a63b023b…`, F16 GGUF `c49175a5…` (full hashes in
  `small/gguf/gguf_files.json`). `general.name` = granite-4.2-8b.
- **CUDA llama-server, 8B**: Q4_K_M on 1 T4 loads in 27 s, 6.4 GiB used (c 8192, 2 slots);
  F16 split over 2 T4 (`-sm layer`) loads in 75 s, 8.8 + 8.7 GiB. Token ids identical to HF for
  1402 WikiText tokens and the chat prompt, **no BOS** (both files). Greedy chat answers correct.
  Single-request speed from the chat timings: Q4_K_M decode ≈ 37 tok/s (prompt 430–560 tok/s on
  short prompts); F16 (2 GPUs) decode ≈ 15.6 tok/s.
- **lm-eval @ ad8737ae + GGUFChatLM on the 8B Q4_K_M**: MMLU 3 items (22 s), HellaSwag 10 (48 s),
  GSM8K 3 (20 s; answers end with "The answer is N"); all 52 log-likelihoods finite.
- **First 8B KLD (llama-perplexity, 8 × 2048, second half of each window scored), F16 → Q4_K_M:**
  mean KLD 0.267 ± 0.014, median 0.037, p99 5.30, **max 28.3**, same top token 85.0 %, RMS Δp 10.3 %;
  PPL(Q4_K_M)/PPL(F16) = **0.963 ± 0.012** (Q4_K_M *lower*); F16 "final estimate" PPL 18.89 ± 0.84.
  Open: mean KLD is ~1.8× the 3B's (0.149), the tail (p99 5.3, max 28) is heavy, and the quantized
  model has lower PPL than F16 on these 8 windows. The early chunks are worst (chunk 1 KLD 0.50).
  Candidate causes to check in Step 6 (do not assume): FP16 accumulation/overflow in the F16
  baseline on CUDA (massive activations ~12k, §4), few windows, llama.cpp scoring only the second
  halves. The full run (all windows) and the HF FP16 reference (D23) will tell.

## 15. GGUF benchmark scheduling (2026-12-08, local, `runs/2026-12-08_local_gguf_slots_check`, D28)

- lm-eval's GGUFLM sends **one request per continuation token**: full subsets = 4,560 requests (MMLU 1140)
  + 118,826 (HellaSwag 1000). Counted exactly with lm-eval @ ad8737ae + the 8B tokenizer (`tools/gguf_sched_sim.py count`).
- T4 cost per request (5b server log, Q4_K_M 8B, 1 GPU): ~31 ms for 1 new token, ~460 ms for 433 tokens.
  Simulation reproduces the 5b smoke phase (575 requests; 25.2 s vs 24.7 s compute, 23.1 s vs 23.8 s wall).
- lm-eval's scheduling pins a question's pairs to one slot but gives consecutive pairs to different threads
  → slots wait on each other (T4: 1.08× at 2 slots; CPU: 1.03× at 2, 1.7× at 4).
  `GGUFChatLM(group_slots=True)`: CPU 1.29× at 2, 2.95× at 4 slots.
- Simulated T4 wall time, HellaSwag 1000 + MMLU 1140: lm-eval 2 slots ≈ 100 min; group_slots 8 slots
  ≈ 14 min (batch speed-up F(8)=5× ASSUMED; with no batching gain ≈ 66 min). KV for 8×4096 tokens = 5 GiB.
- Batching changes log-likelihoods slightly and deterministically (CPU, 3B Q4_K_M): HellaSwag identical,
  MMLU up to 0.9 nat on single choices (long 5-shot prompts batched together), no changed answer.
  1-token steps batched together are bitwise identical. Accepted by the owner; not investigated further.

## 16. Step 5a results (runs/2026-12-08_05a_quantize_awq_4, Kaggle T4×2, all 9 tasks ok, 7594 s)

- AWQ W4A16 asym g128, full calibration 256×1024 (D24), duo_scaling, lm_head 16-bit; FP32 loss (D21):
  2400 loss calls, 0 non-finite values (max |reference| 12,368 — would overflow FP16 sums).
- Time: load 71.5 s, `oneshot` 6848 s (1.90 h; 41 subgraphs, decoder layer median 170.6 s, range
  ~160–177 s; the projection after 5 subgraphs said 6835 s — exact), save 16.9 s.
- Memory: peak RSS 23.2 GiB (min available 9.5 GiB of ~32); VRAM peak cuda0 3.92 GiB (layer +
  activations), cuda1 6.53 GiB (AWQ parent-input cache, `offload_device=cuda:1`).
- Checkpoint `granite-4.2-8b-AWQ-W4A16`: 5,792,381,928 B total (model.safetensors 5,785,211,592 B),
  i.e. 32.9 % of BF16 (17.58 GB). SHA-256 of every file: `output/small/awq/awq_files.json`.
- AWQ search, best/initial output error per mapping (40 layers each): input_layernorm→q/k/v median
  0.43 (0.13–0.78); post_attention_layernorm→gate/up median 0.91; up→down median 0.83 (min 0.007).
  Per-mapping values in `awq_quantize.json` → error_metrics.
- vLLM 0.34 smoke (TP=1, one T4): MarlinLinearKernel (CompressedTensorsWNA16), load 200 s, 12.6 GiB
  used after load (weights + KV cache at gpu_memory_utilization 0.9); chat answers correct;
  lm-eval smoke: 3 MMLU items, HellaSwag 10 (acc_norm 0.7), GSM8K 3 (3/3).
- GPU quota after both Step 5 sessions and part of Step 6 q4km: timeUsed 19,666 s (5.46 h).

## 17. Step 6 Q4_K_M, run 1 (runs/2026-12-08_06_eval_q4km_1, T4×2, 5825 s; HellaSwag failed)

- MMLU 1140 (5-shot): **68.25 %** micro accuracy (lm-eval 778 s, 8 slots; VRAM peak 10.3 GiB on GPU 0).
- GSM8K 250 (8-shot CoT, chat, thinking off, greedy, ≤500 tokens): strict **75.6 %**, flexible **77.6 %**;
  **24 % of answers hit the 500-token cap** (finish_reason=length); tokens mean 244, median 172.5 (996 s).
- HellaSwag: **failed at pair 3,972 / 4,000** after 2446 s — one scoring answer of llama-server had
  `logprobs: null`, lm-eval's `_score_position` raised AttributeError. Nothing saved (lm-eval writes at the
  end). **Root cause:** the forced token ended inside a UTF-8 character (id 2188 = " "+0xC2, start of
  "¼"/"¾"); llama-server holds such a token back (`if (!incomplete) slot.add_token(result)`), so no
  probabilities → `logprobs: null`; deterministic (a retry fails the same way). HellaSwag has 8 such
  positions in 7 pairs, MMLU none (MMLU results valid). **Fix:** `GGUFChatLM` falls back to forcing
  " the" and reading the target from the full unbiased list (`logprobs` 2^20, capped at the vocab);
  verified on the 3B (`runs/2026-12-08_local_gguf_utf8_check`): stock client reproduces the crash,
  fixed client scores all items (8 fallbacks), fallback = normal path within 1.3e-4 nat (float32
  softmax summation order), same is_greedy. Rerun as step `06_eval_hellaswag`. Real T4 speed ≈ 1/3 of the simulated one (batching gain at 8 slots ≈ 1.5×, not 5×).
- llama-perplexity, all 141 windows of 2048 (second halves scored): F16 final PPL 22.15 ± 0.24;
  KLD run: PPL(Q) 21.278, PPL(base) 21.235, ratio **1.0020 ± 0.0034**, cor 94.75 %.
  KLD mean **0.324**, median 0.041, p90 0.348, p99 8.15, p99.9 18.4, max 31.6; same top token
  **84.19 %**; mean Δp −0.16 %, RMS Δp 11.1 %. The 5b "Q4 lower PPL" (8 windows) was noise.
  Heavy KLD tail not investigated (owner); hypothesis: CUDA quantized matmul also quantizes
  activations to 8 bit (q8_1) and Granite has huge activation outliers (AWQ saw |x| up to 12,368).
- Quota after the run: 21,788 s used (> the API's 21,600 s "totalTimeAllowed", session not stopped).

## 18. Step 6 Q4_K_M, HellaSwag rerun (runs/2026-12-08_06_eval_hellaswag_2, kernel qc-06-eval-hellaswag v2)
- Overall ok. HellaSwag 1000 (0-shot): **acc_norm 73.9 % ± 1.39**, acc 56.6 % ± 1.57; lm-eval 1804.5 s
  (8 slots, group_slots), VRAM peak GPU0 10,249 MiB.
- `score_fallbacks`: exactly **8** (all target id 2188, the incomplete-UTF-8 token of §17), all finite —
  matches the request scan (8 positions in 7 pairs). The fix works on the 8B.
- Q4_K_M part A is now complete: MMLU 68.25 %, HellaSwag acc_norm 73.9 %, GSM8K 75.6 / 77.6 %.

## 19. Step 6c run 2 (runs/2026-12-08_06_eval_hfppl_2, kernel qc-06-eval-hfppl v2): BF16 reference ok, AWQ failed
- **BF16 as FP16, HF transformers 5.21 (quant venv), all 141 windows x 2048, all tokens after the first
  scored (288,627): PPL 20.754** (± 0.68 from the spread of per-window means); top-1 accuracy 47.3 %;
  no non-finite logits; load 63 s, forward 536 s, logit writes 87 s (57.9 GB); VRAM peak 10.5 / 9.8 GiB;
  self-check of 2 windows: KL exactly 0, top-1 agreement 100 % (the forward pass is deterministic).
  (llama.cpp F16 PPL 22.15 is not comparable: it scores only the second half of each window.)
- AWQ failed at its first forward (35 s): `AttributeError: 'GraniteForCausalLM' object has no attribute
  '_hf_hook'` — compressed-tensors 0.20 decompresses the packed model in a pre-forward hook and its own
  offload/dispatch code clashes with accelerate's dispatch hooks of the device map. The CPU test had used
  a single device (no dispatch hooks), so it did not see this.
- Fix (run 3): AWQ loaded on the CPU, decompressed there explicitly (`hf_quantizer.compressor.decompress_model`,
  dense FP16 = the W4A16 weights), then split over the GPUs by hand (`hf_ppl.place_split`: same 20/20
  split, pre-hooks move layer inputs; no accelerate). CPU test of this path: identical numbers.

## 20. Step 6c run 3 (runs/2026-12-08_06_eval_hfppl_3): BF16 reference again ok, AWQ failed at placement
- BF16 reference identical to run 2 (PPL 20.754, self-check KL 0): the HF FP16 pipeline is reproducible across sessions.
- AWQ: decompression on the CPU worked (280 modules, ~55 s); `place_split` then stopped with our own check
  "parameters left on other devices". Cause: transformers 5.21 + compressed-tensors 0.20 load every module into
  compressed-tensors' offload cache (`_parameters` is an OffloadCache), so `module.to("cuda")` only writes back
  into the CPU copy. The CPU test could not show it (CPU -> CPU).
- Fix (run 4): `compressed_tensors.offload.remove_dispatch(model)` after decompression (plain parameters again).
  CPU checks: the loaded AWQ moves to the `meta` device (stands in for a GPU; failed before the fix), a
  compressed-tensors Linear and a whole decoder layer run on `meta` (nothing pulled back to the CPU), test numbers unchanged.

## 21. Step 6c run 4 (runs/2026-12-08_06_eval_hfppl_4): AWQ vs BF16, PPL + exact KLD (HF transformers, FP16)
- Overall ok. AWQ decompressed on the CPU, `remove_dispatch`, hand split: embed on cuda:0, last layer +
  lm_head on cuda:1; VRAM peak 9.9 / 10.6 GiB; no non-finite logits; forward 477 s for 141 windows.
- WikiText-2 test, 141 x 2048, 288,627 scored tokens: **PPL AWQ 21.355 vs BF16 20.754, ratio 1.029**.
- **KLD(P_bf16 || P_awq) per token: mean 0.319, median 0.062, p90 0.458, p99 6.47, p99.9 17.3, max 32.8.**
  Top-1 agreement **81.7 %**; Δp(correct) mean −1.1 %, median −0.0001.
- KLD grows with position in the window: 0.117 (pos 1–63), 0.159 (64–255), 0.216 (256–511), 0.298
  (512–1023), 0.374 (1024–1535), 0.423 (1536–2047). Not investigated (owner: no deep dives).
- Not directly comparable with Q4_K_M's llama.cpp KLD (mean 0.324): different engine, reference (F16
  GGUF in llama.cpp) and scored positions (second half of each window only, where AWQ's mean is ≈0.40).

## 22. Step 6b run 1 (runs/2026-12-08_06_eval_vllm_1): partial, cancelled
- AWQ (vLLM 0.34, TP=1, compressed-tensors / Marlin): **HellaSwag acc_norm 74.0 %** (acc 57.0 %, 311 s);
  **GSM8K 73.6 % strict / 76.8 % flexible** (672 s). Scores from the console log only (owner_console_log.txt):
  the run was cancelled, so no output files.
- AWQ MMLU killed by my 3600 s per-benchmark limit at 3191 / 4560 prompts: prefill ~720 tok/s on one
  T4 (4560 prompts x ~735 tokens ≈ 3.3 M tokens, no prefix caching, full-vocabulary prompt logprobs)
  → ~65 min. Loads: AWQ 99–201 s, BF16 TP=2 205 s; local BF16 copy 100 s.
- All time limits removed (benchmarks, PPL jobs, model-load deadlines, venv builds, BF16 copy);
  only the fatal-log-pattern stop remains. Rerun as two parallel sessions: 06_eval_vllmawq, 06_eval_vllmbf16.

## 23. Step 6b rerun, BF16 (runs/2026-12-08_06_eval_vllmbf16_4, kernel qc-06-eval-vllmbf16 v4)
- Overall ok, 14:25:50 → ~15:27 UTC (~61 min wall). Code commit 457a527 (no time limits).
- vLLM 0.34, BF16 checkpoint as FP16, TP=2; local BF16 copy 137 s; loads 266 / 152 / 129 s.
- **MMLU 5-shot (1140): 69.82 %** (796 / 1140; every subject n=20, so micro = macro); 2199 s
  (vs AWQ TP=1 ~65 min projected in run 1: prefill on two T4s is faster).
- **HellaSwag 0-shot (1000): acc_norm 74.6 %**, acc 57.4 %; 201 s.
- **GSM8K 8-shot CoT chat (250): 80.0 % strict / 79.6 % flexible**; 425 s.
  Truncation: **55 / 250 = 22.0 %** cut at 500 tokens; completion tokens mean 240.7, median 173;
  max prompt 941 tokens (no context truncation at 4096).
- VRAM per GPU (both identical, TP=2): 12,883 MiB after load (weights + KV pool at
  gpu_memory_utilization 0.9), peak 14,027 MiB (MMLU), 13,823 (HellaSwag), 13,567 (GSM8K).
- Quota: timeUsed 34,060 → 41,575 s, but the AWQ session ran at the same time, so the delta is
  not this session's alone.

## 24. Analysis pack and two corrections found while building it (2026-12-08, `analysis_pack/`)
- **llama.cpp's "PPL(base)" in KLD mode is biased low.** `llama-perplexity --kl-divergence-base` stores each
  reference log-prob as uint16 over [max−16, max] (source: `tools/perplexity/perplexity.cpp`, commit 1579b02);
  lower values are clipped, so the base NLL of unlikely targets is capped. Evidence: PPL(base) 21.235 vs the F16
  perplexity run 22.151 on the same 141 chunks (every chunk: mean Δln = −0.042), and HF BF16 on the same positions
  (targets 1025–2047) 22.21 (per-window r = 0.9996 with llama.cpp F16). **Q4_K_M/F16 PPL ratio = 21.278/22.151 =
  0.961**, not 1.002. AWQ on the same positions (HF): 22.40/22.21 = 1.009, KLD 0.399, top-1 81.1 %.
- **AWQ `initial_error` is not plain RTN**: it is the first grid candidate (ratio 0; with duo_scaling s ∝ 1/mean|W|),
  llm-compressor 0.15.0 `awq/base.py`. `reduction` = best/first candidate.
- AWQ storage from the compressed-tensors layout (int4 packed, FP16 scale, packed int4 zero point per 128, FP16
  embed/lm_head/norms) = 5,785,072,000 B, 139,592 B below model.safetensors (header). Linear layers 4.156 bpw
  (Q4_K_M linear layers 4.79 bpw); overall 5.26 vs 4.86 bpw.

## 25. Step 6b rerun, AWQ (runs/2026-12-08_06_eval_vllmawq_2, kernel qc-06-eval-vllmawq v2)
- Overall ok, 14:26:46 → 16:01:51 UTC (95 min). vLLM 0.34, compressed-tensors W4A16 (Marlin), TP=1 on GPU 0.
- **MMLU 5-shot: 67.81 %** (773 / 1140); lm-eval 4114 s (BF16 TP=2: 2199 s). Load 195 s.
- **HellaSwag: acc_norm 74.0 %, acc 57.0 %** (316 s); **GSM8K: 73.6 % strict / 76.8 % flexible** (675 s) —
  identical to the cancelled run 1 (deterministic).
- GSM8K truncation **64 / 250 = 25.6 %**; completion tokens mean 249.2, median 170.5; max prompt 941.
- VRAM GPU 0: 12,639 MiB after load (weights + KV pool at 0.9), peak 13,789 MiB; GPU 1 unused.
- Exact McNemar (discordant pairs): BF16 vs AWQ MMLU 61/38 p=0.027, GSM8K 22/6 p=0.004, HellaSwag 24/18 p=0.44;
  AWQ vs Q4_K_M: no difference (MMLU 60/65, HellaSwag 26/25, GSM8K 15/20).
- Quota after: timeUsed 44,070 s (12.2 h) for the whole project.
