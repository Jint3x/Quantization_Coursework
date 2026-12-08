# AGENTS.md — briefing for AI agents / future sessions

This file records everything agreed with the project owner so that a new session
can continue without re-asking. **Read it fully before doing anything.** Keep it
up to date: when a decision changes or a step finishes, update this file and
`JOURNAL.md` in the same commit.

---

## 0. Fresh container checklist (the agent container is reclaimed after inactivity)

Everything that matters is in this repo (GitHub) and in Kaggle kernel outputs. What is lost
with the container: the agent venv, local test builds, scratch files. To resume:
1. Read this file, then **`docs/verified_facts.md`** (everything tested so far, with numbers and
   run references), the latest entries of `JOURNAL.md`, and `docs/decisions.md`.
2. Recreate the agent venv: `python3 -m venv <scratchpad>/venv && <scratchpad>/venv/bin/pip install
   -r tools/requirements-agent.txt`. Run Kaggle tooling as `<venv>/bin/python -I tools/kaggle_run.py ...`.
3. Check Kaggle access: `python -I tools/kaggle_cli.py kernels list --mine`. A 401 means the
   owner's token expired (~24 h): ask the owner to save a fresh one via the credential form.
   A 429 means rate limiting (see verified_facts §2).
4. `git fetch origin +refs/heads/main:refs/remotes/origin/main` if a hook reports stale
   "unpushed commits".
5. Kaggle assets that later steps mount (do not overwrite them with failing re-runs):
   `jint3x/qc-03-prep-cpu` v1 (BF16 weights, CPU llama.cpp tools, data) and
   `jint3x/qc-04b-llamacpp-cuda` v1 (llama.cpp CUDA sm_75 tar).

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
- **Q4_K_M is evaluated with llama.cpp** (llama-server + lm-eval; llama-perplexity for PPL/KLD),
  because the vLLM GGUF plugin is broken for this model (pilot 16). A **minimal F16 GGUF baseline**
  of the original runs in llama.cpp too (PPL, KLD, speed only — no benchmarks). PPL/KLD of all
  three also in one engine (HF, GGUF dequantized) if transformers can load the Granite GGUF (D22,
  owner-approved 2026-12-07). Check tokenization/BOS identity llama.cpp vs HF first.
- KLD reference: D7 (co-loading) does not fit in VRAM; proposed D23 = FP16 reference logits on
  local disk (~58 GB). **Confirm with the owner when planning Step 6.**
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
| 4 | Pilot on T4×2 (≤60 min cap): toolchain, engines, throughput, quota accounting | **done** — attempt 16 ok (runs/2026-12-07_04_pilot_gpu_16); 4b llama.cpp CUDA build done |
| 5 | Quantization session (AWQ on GPU ‖ GGUF on CPU) | **next (2026-12-08)** — orchestrator not written yet; owner chose FULL AWQ calibration 256×1024 |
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

## 10. State for resuming (updated 2026-12-08)

**2026-12-08:** GGUF evaluation path fixed and verified on CPU (D25: lm-eval @ `ad8737ae` for all
models, `quantlab.gguf_lm.GGUFChatLM` for Q4_K_M; `runs/2026-12-08_local_gguf_lmeval_check`,
verified_facts §10–11). Next: write the Step 5 orchestrator + dry run, then ask for the go-ahead.

Earlier state (2026-12-07 ~19:45 UTC):

**Step 4 (pilot) is done** — attempt 16 (`runs/2026-12-07_04_pilot_gpu_16`) passed every task.
All findings, numbers, pitfalls and open questions: **`docs/verified_facts.md`** (read it).
GPU used so far: **6212 s ≈ 1.73 h** of the owner's 10–15 h budget.

### Working rules for every Kaggle run (owner requests, all implemented in `pilot_gpu.py`)
- Fail fast: `Runner(fail_fast=True)`, `run_logged` watchdog (fatal patterns, milestones, hard
  timeout, process-group kill, `free_gpus`). Move `run_logged`/`free_gpus`/`probe` into a
  shared module when writing the Step 5/6 orchestrators.
- Preflight before each push: pyflakes + `tools/dryrun_<name>.py` (write one per orchestrator;
  include the venv-order check from `tools/dryrun_pilot.py`).
- Skip checks that are already confirmed (`CONFIRMED`), but always run tasks that create inputs.
- Queued > ~3 min → tell the owner. Status API may return 429 → poll ≥ 3 min apart; the owner
  reports run state. Re-push = new run folder; commit run folders after push and after fetch.
- Step-by-step: describe the next step, wait for the owner's go-ahead.

### Next steps (status 2026-12-08: Step 5 NOT yet approved — ask before pushing anything to Kaggle)
1. **Step 5 — quantization session (T4×2).** First write the orchestrator + dry run locally (no GPU),
   then describe it to the owner and wait for the go-ahead. Implementation checklist (all agreed or
   learned so far — do not lose these):
   - New `src/quantlab/steps/quantize_gpu.py` + `kaggle/05_quantize_gpu/` (kernel_sources:
     `jint3x/qc-03-prep-cpu`, `jint3x/qc-04b-llamacpp-cuda`; push `--accelerator NvidiaTeslaT4`,
     timeout ≈ 5 h to cover the ~2.8 h AWQ estimate + setup + smoke checks) + `tools/dryrun_quantize.py`
     (copy the venv-order check). Move `run_logged`, `free_gpus`, `probe`, `skip_confirmed`,
     `prepare_llama_bins`, `copy_bf16_local`, venv builders from `pilot_gpu.py` into a shared module
     (`quantlab/kaggle_tasks.py`); leave `pilot_gpu.py` behaviour as the record of what ran.
   - **Eval venv pin changed (D25):** use `lm-eval @ git+https://github.com/EleutherAI/lm-evaluation-harness@ad8737ae7fad24cf64e50fc7fc31397bff586b9e`
     instead of `lm-eval==0.4.13` (pilot `EVAL_VARIANTS` still shows 0.4.13 = what ran then).
     Drop `vllm-gguf-plugin` (unusable, D22). Q4_K_M goes through `quantlab.gguf_lm.GGUFChatLM`
     (`--model gguf-chat`, `base_url=http://127.0.0.1:<port>`, `tokenizer=<HF dir of the original>`).
   - AWQ: `awq_probe.py` logic scaled to the 8B, D21 patch (`awq_patches.apply()`), calibration
     `data/calibration/calibration.jsonl` (256 × ≤1024 tokens, 161,606 tokens, D5/D24), FP16,
     recipe in verified_facts §5. RAM: Kaggle has 32 GB, the BF16 8B is 17.6 GB on CPU → watch RAM
     (log peak), consider `sequential_offload_device="cuda:1"`. Log per-layer timings/losses
     (`awq_patches.STATS`) — material for §2.2.9.
   - GGUF in parallel on CPU (4 vCPU shared with AWQ onloading — measure contention): convert the
     local BF16 copy → F16 GGUF in `/tmp` (convert is lazy, modest RAM), then `llama-quantize` Q4_K_M
     (copy+chmod CPU tools or use the CUDA tar's llama-quantize). Record sizes, times, per-tensor types
     (`gguf-py` dump) for the bits-per-weight analysis (D20).
   - Smoke checks after AWQ (fail fast): AWQ 8B in vLLM TP1 and TP2 (chat + a few lm-eval items);
     llama-server (CUDA tar) with Q4_K_M on 1 GPU + `GGUFChatLM` on a few items (MMLU, HellaSwag,
     GSM8K); F16 GGUF loads split over 2 GPUs (`-sm layer`). Optionally rerun
     `tests/test_gguf_lmeval_cpu.py` logic against the CUDA server (same checks, 8B).
   - Outputs: AWQ checkpoint (~5.5 GB) + Q4_K_M (~5 GB) to `/kaggle/working/cache/` (limit 20 GB);
     F16 GGUF (~17.6 GB) stays in `/tmp` → regenerate in Step 6 or keep the convert step cheap.
     `small/` = logs, status, sha256 of every artifact, quantization stats.
   - Afterwards (agent container): fetch only `small/`; the big artifacts are downloaded later for
     the HF upload (Step 7) via www.kaggleusercontent.com.
   - Estimated ≈ 3–3.3 h GPU. Budget so far 6212 s ≈ 1.73 h of 10–15 h.
2. **Step 6 — evaluations** (≈ 2.5–3.5 h GPU total, sessions split by model): bf16 + awq in vLLM
   (benchmarks + D20 speed grid) and HF (PPL, reference logits, KLD — confirm D23 with the owner first);
   q4km + F16 GGUF baseline in llama.cpp (llama-server + GGUFChatLM; llama-perplexity KLD; llama-bench).
3. Step 7: HF upload from the agent container; tidy tables. Step 8: analysis with the owner.

### Working-style notes (implicit until 2026-12-08)
- The owner writes in English; reply in English, repo prose in Bulgarian (§2). Formulas in LaTeX.
- The owner sometimes relays findings from **their own "always-on" agent**: treat them as leads to
  verify against sources (2026-12-08: lm-eval/llama-server mismatch — it was right, see D25).
- The owner prefers short status updates and says when a Kaggle run is queued/started/finished
  (status API is rate-limited). They cancel stuck queued runs themselves and ask for a re-push.
- Hooks report "unpushed commits"/"untracked files" after each turn: commit run folders and new
  code promptly; if the hook is stale, refresh with `git fetch origin +refs/heads/main:refs/remotes/origin/main`.
- Do not chain `sleep` in Bash (blocked); use background commands or an until-loop. Avoid broad
  Monitor filters (progress bars match "100%" and flood the chat).
