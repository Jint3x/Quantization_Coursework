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
**2026-12-08, D27: NO speed and NO power benchmarking for any model** (owner): no TTFT/TPOT/
prefill/decode grid, no throughput, no W or J/token, no llama-bench. What stays: storage and
bits/weight per component, load time, VRAM, KV cache size (theory), quantization time/memory.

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
  identical token IDs for all models. **KLD is exact over the full vocabulary**, per-token values
  saved. Reference: **FP16 logits of the original saved on local disk (~58 GB), D23 — confirmed by
  the owner 2026-12-08** (replaces D7 co-loading, which does not fit in VRAM).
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
  of the original runs in llama.cpp too (PPL/KLD reference only — no benchmarks, no speed, D27). PPL/KLD of all
  three also in one engine (HF, GGUF dequantized) if transformers can load the Granite GGUF (D22,
  owner-approved 2026-12-07). Check tokenization/BOS identity llama.cpp vs HF first.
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
| 5 | Quantization: two T4×2 notebooks in parallel, 5a AWQ ‖ 5b GGUF (D26) | **DONE** — 5b (runs/2026-12-08_05b_quantize_gguf_1, verified_facts §14), 5a run 4 (runs/2026-12-08_05a_quantize_awq_4, verified_facts §16); approved 2026-12-08; code + dry run written (`quantize_awq.py`, `quantize_gguf.py`); FULL AWQ calibration 256×1024 (D24) |
| 6 | Evaluations: bf16, awq, q4km | q4km: MMLU/GSM8K/PPL-KLD done (run 1), HellaSwag rerun running; bf16+awq: 6b (vLLM benchmarks) + 6c (HF PPL/KLD) approved, being written (see §10) |
| 7 | HF upload, collect results, tidy tables | **done** — HF upload 2026-12-08 (models/*/hf_upload.json, sha256 verified), tables in `analysis_pack/` |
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

**2026-12-08 15:30 UTC — UPDATE:** 6b rerun split in two sessions. **BF16 done** (`runs/2026-12-08_06_eval_vllmbf16_4`: MMLU 69.82 %, HellaSwag acc_norm 74.6 %, GSM8K 80.0/79.6 %, 22 % truncated; verified_facts §23). **AWQ running** (`runs/2026-12-08_06_eval_vllmawq_2`, fetch `--pattern '^(small/|qc-06-eval-vllmawq\.log)'`). 6c done (§21). NO time limits on any eval job (owner order). Then: CPU analysis (per-subject MMLU, CIs, answer flips), Step 7.

**2026-12-08 ~16:45 UTC — Step 7 DONE:** models public on HF: `Jint3x/granite-4.2-8b-AWQ-W4A16` (commit 1768c33), `Jint3x/granite-4.2-8b-Q4_K_M-GGUF` (commit 0c59381); LFS sha256 = pinned; cards in models/*/hf_model_card.md, script tools/hf_upload.py.

**2026-12-08 16:30 UTC — ALL MEASUREMENTS DONE.** AWQ benchmarks (`runs/2026-12-08_06_eval_vllmawq_2`): MMLU 67.81 %, HellaSwag acc_norm 74.0 %, GSM8K 73.6/76.8 %, 25.6 % truncated (verified_facts §25); `analysis_pack/` rebuilt and complete. Remaining: Step 7 (HF upload), Step 8 analysis (by the owner's analysis agent from `analysis_pack/`).

**2026-12-08 16:00 UTC — `analysis_pack/` (owner request):** self-contained hand-off folder for the analysis agent (raw copies in `data/`, derived tables in `tables/`, docs 01–05, `build_pack.py`). **After the AWQ benchmark session is fetched, re-run `python analysis_pack/build_pack.py`, update the README status/headline table and 03 §9, commit.** Finding recorded there (03 §2): llama.cpp's Q4_K_M PPL ratio 1.002 uses a uint16-clipped base PPL (21.23 vs its own F16 run 22.15, HF 22.21 on the same positions); corrected ratio 0.961.

**2026-12-08 ~12:40 UTC — CURRENT STATE (read first):**
- **6b written + tested** (`src/quantlab/jobs/vllm_bench.py`, `src/quantlab/steps/eval_vllm.py`, `kaggle/06_eval_vllm`,
  CPU test `tests/test_vllm_bench_cpu.py` with fake vLLM `tests/fakes/vllm`, `runs/2026-12-08_local_vllm_bench_check`;
  AWQ pinned in versions.yaml `artifacts.awq`); being pushed to Kaggle as `qc-06-eval-vllm` — see the run folder.
  **6b run 1 PUSHED** (`runs/2026-12-08_06_eval_vllm_1`, kernel qc-06-eval-vllm v1, ~1-1.3 h): fetch with
  `--pattern '^(small/|qc-06-eval-vllm\.log)'` when done.
- **6c written + tested + dry run OK** as step **`06_eval_hfppl`** (named so preflight maps it to dryrun_eval.py):
  `src/quantlab/jobs/hf_ppl.py`, `src/quantlab/steps/eval_hfppl.py`, `kaggle/06_eval_hfppl` (qc-06-eval-hfppl),
  quant venv (accelerate needed for device_map; eval venv has none), explicit 20/20 layer split (AWQ decompresses
  to FP16 at first forward), CPU test `tests/test_hf_ppl_cpu.py`, `runs/2026-12-08_local_hf_ppl_check`.
  **6c run 1 pushed after HellaSwag finished** (see runs/*_06_eval_hfppl_1).
- Step 5 DONE (5a AWQ run 4, 5b GGUF). Step 6 Q4_K_M: run 1 (`runs/2026-12-08_06_eval_q4km_1`) gave MMLU
  68.25 %, GSM8K 75.6/77.6 % (24 % truncated), llama.cpp PPL ratio 1.002, KLD mean 0.324 (verified_facts §17);
  HellaSwag crashed (incomplete-UTF-8 token, fixed + verified, `runs/2026-12-08_local_gguf_utf8_check`).
  **HellaSwag rerun DONE: acc_norm 73.9 %, 8 fallbacks (verified_facts §18) — Q4_K_M part A complete.** (old note:)
  (~45 min); when the owner says it finished: fetch `--pattern '^(small/|qc-06-eval-hellaswag\.log)'`,
  gzip any server log > 50 MB before committing (GitHub 100 MB limit hit once), check `score_fallbacks`
  (expect 8), record acc_norm in verified_facts/JOURNAL, commit.
- The API `totalTimeAllowed` 21,600 s is NOT a limit: runs started and finished after timeUsed passed it
  (21,788 s at 12:16 UTC). Owner: "fake limit".
- **Presentation is on Thursday 2026-12-10** — no time to wait for the Saturday quota reset.
- **Owner APPROVED (2026-12-08): write + test sessions 6b and 6c, push 6b as soon as its dry run passes.**
  - **6b `06_eval_vllm`** (vLLM 0.34, eval venv): AWQ TP=1 (Marlin) then BF16 as FP16 TP=2; MMLU, HellaSwag,
    GSM8K through `quantlab.bench.run_benchmark` (identical to Q4_K_M). lm-eval `VLLM(pretrained=..,
    enable_thinking=False, batch_size="auto", dtype="half", tensor_parallel_size=tp, gpu_memory_utilization=0.9,
    max_model_len=4096, seed=1234, enable_prefix_caching=False)` as in `quantlab.probes.vllm_probe`.
    GSM8K truncation: subclass VLLM, override `_model_generate` (vllm_causallms.py:388 at ad8737ae; returns
    RequestOutput list; `generate_until` calls it at line ~636) to record per prompt token ids
    `outputs[0].finish_reason` ("length" = cut) and `len(outputs[0].token_ids)`. Note `generate_until` uses
    `maybe_truncate` on long contexts (check it never truncates GSM8K prompts at 4096). One job per
    (model, benchmark) like `quantlab.jobs.gguf_bench`; fail_fast=False, setup tasks required; AWQ from
    kernel output `jint3x/qc-05a-quantize-awq` (pin sha256 of model.safetensors 5,785,211,592 B from
    `runs/2026-12-08_05a_quantize_awq_4/output/small/awq/awq_files.json` into config/versions.yaml artifacts);
    BF16 from qc-03 (copy to /tmp). Estimate ≈ 1–1.3 h. Add to `tools/dryrun_eval.py`.
  - **6c `06_eval_hf_ppl`** (HF transformers, eval venv): BF16 FP16 device_map over 2 GPUs: PPL on all 141
    windows × 2048 (score all tokens after the first, `data/wikitext/wikitext2_test_tokens.npy`), write
    reference log-probs (fp16, ~58 GB) to /tmp (D23); then AWQ (compressed-tensors via transformers) PPL +
    exact full-vocab KLD vs the reference, per-token parquet (nll, kld, top1_match, p_correct_ref, p_correct_q).
    Test locally first that transformers 5.22 + compressed-tensors loads our W4A16 asym format (tiny AWQ
    model from earlier CPU tests is in the scratchpad: `awq5`/`awqtest`). Estimate ≈ 40 min. Push after
    HellaSwag finishes (≤ 2 concurrent GPU sessions observed).
- Local test setup (scratchpad `/tmp/claude-0/s/667719908794/scratchpad`, lost with the container):
  `venv` (agent tools), `venv-lmeval` (lm-eval @ ad8737ae + transformers 5.22, CPU), `g3b` + `g3b-q4km.gguf`
  (3B stand-in), `tok8b` (8B tokenizer), `llama.cpp/build-cpu/bin/llama-server`, `speed/reqs.pkl`.

**2026-12-08 (later):** owner approved Step 5 as two parallel T4×2 notebooks (D26); code, local
CPU tests (AWQ job on a tiny random Granite, GGUF smoke + BF16→Q4_K_M path on the 3B) and dry run done.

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

### Next steps (status 2026-12-08: Step 5 APPROVED by the owner — two T4×2 notebooks, D26)
1. **Step 5 — quantization, two notebooks pushed at the same time (both `--accelerator NvidiaTeslaT4`).**
   Shared code: `src/quantlab/kaggle_tasks.py` (watchdog `run_logged`, `free_gpus`, cache location,
   llama.cpp tools, BF16 copy, uv venvs; lm-eval git pin `LMEVAL_PKG`, D25). Dry run for both:
   `tools/dryrun_quantize.py` (stubs, real arg parsers of the job scripts, venv-order check).
   - **5a AWQ** `kaggle/05a_quantize_awq` → `quantlab.steps.quantize_awq` (kernel_sources: qc-03 only).
     Job `quantlab.jobs.awq_quantize` (quant venv): D21 patch, calibration.jsonl 256×≤1024 (161,606
     tokens), **AWQ input cache on `cuda:1`** (`AWQModifier(offload_device=cuda:1)`, ~10.3 GiB/layer:
     2 GiB self_attn + 2 GiB mlp + 6.25 GiB down_proj inputs; v→o mapping is skipped for GQA),
     **activations between layers on CPU** (`sequential_offload_device="cpu"`, 2 GiB), model FP16 on
     CPU (16.4 GiB). Per-subgraph line `QL_STAGE awq_subgraph i/41` (+ `awq_layers.jsonl`), RAM/VRAM
     CSV every 15 s, AWQ per-mapping errors saved; after subgraph 5 the total is projected (printed
     only). **NO time limit on AWQ** (owner, 2026-12-08, emphatic: a stopped run loses all work) —
     no projection stop, no watchdog timeout/milestones, push without `--timeout` (Kaggle's 12 h
     maximum is the only cap); only crashes (OOM, errors) end it. Then manifest (sha256) and vLLM TP=1 smoke (chat, b1/b8 speed, 3 MMLU
     subjects + 10 HellaSwag + 3 GSM8K). Output: `cache/granite-4.2-8b-AWQ-W4A16/` (~5.5 GB).
   - **5b GGUF** `kaggle/05b_quantize_gguf` → `quantlab.steps.quantize_gguf` (kernel_sources: qc-03 +
     qc-04b). HF → **BF16 GGUF** (`--outtype bf16`, lossless) → `llama-quantize Q4_K_M 4` (no imatrix);
     HF → F16 GGUF (/tmp, for checks; too big to keep, regenerate in Step 6). `quantlab.jobs.gguf_info`
     dumps per-tensor types/bytes/bpw of all three files. Checks: `quantlab.jobs.gguf_smoke` with the
     CUDA llama-server (Q4_K_M on 1 GPU + GGUFChatLM lm-eval on 3+10+3 items; F16 split over 2 GPUs),
     llama-perplexity KLD F16→Q4_K_M on 8×2048. Output: `cache/granite-4.2-8b-Q4_K_M.gguf` (~5 GB).
   - Push timeouts: 5a none (Kaggle max 12 h), 5b 7,200 s. Estimated GPU: 5a ≈ 3–3.3 h, 5b ≈ 0.5–0.7 h (BF16 convert is ~5× slower than F16).
   - Afterwards (agent container): fetch only `small/` (`--pattern '^(small/|<slug>\.log)'`); big
     artifacts are downloaded later for the HF upload (Step 7).
2. **Step 6 — evaluations** (sessions split by model): bf16 + awq in vLLM (benchmarks only, no speed
   grid, D27) and HF (PPL, reference logits on disk, KLD — D23 confirmed 2026-12-08); q4km + F16 GGUF
   in llama.cpp (llama-server + GGUFChatLM benchmarks; llama-perplexity PPL/KLD vs F16; no llama-bench).
   GGUF benchmark time: lm-eval's own scheduling overlaps slots badly (~1.08x at 2 slots, 5b log);
   `GGUFChatLM(group_slots=True)` gives each worker its own slot and whole questions. Simulated T4
   time for HellaSwag 1000 + MMLU 1140: ~100 min (lm-eval, 2 slots) vs ~14 min (group_slots, 8 slots,
   `-c 32768`, KV 5 GiB; batch speed-up assumed) — `tools/gguf_sched_sim.py`, `tests/test_gguf_slots_cpu.py`.
   **Q4_K_M = part A only (owner, 2026-12-08):** llama.cpp only, no HF/dequantized GGUF (transformers 5.22
   has no Granite GGUF loader). `quantlab.steps.eval_q4km`: Q4_K_M from qc-05b (sha256 pinned in
   `config/versions.yaml` → artifacts), 3 benchmark tasks (`quantlab.jobs.gguf_bench`, `quantlab.bench`
   = shared benchmark definitions, also for vLLM later), then F16 GGUF → llama-perplexity base (all
   141 windows, ~29 GB base file) → Q4_K_M KLD. fail_fast=False: benchmarks and PPL are independent.
   Dry run: `tools/dryrun_eval.py`. Estimate ≈ 45–60 min GPU (worst ~1.5 h).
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
