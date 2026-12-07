"""Model weight cache and llama.cpp builds (cached as Kaggle kernel outputs)."""
from __future__ import annotations

import json
import logging
import os
import shutil
from pathlib import Path

from .data_prep import sha256_file, write_json
from .runlog import sh

log = logging.getLogger("quantlab")


def cache_bf16_weights(cfg: dict, cache_dir: Path, small: Path) -> dict:
    """Download the pinned BF16 snapshot and verify every LFS file's SHA-256."""
    from huggingface_hub import HfApi, snapshot_download  # noqa: PLC0415

    m = cfg["model"]
    target = cache_dir / "granite-4.2-8b-bf16"
    snapshot_download(m["hf_id"], revision=m["revision"], local_dir=target, max_workers=8)
    shutil.rmtree(target / ".cache", ignore_errors=True)  # HF bookkeeping, not part of the model
    info = HfApi().model_info(m["hf_id"], revision=m["revision"], files_metadata=True)
    files, all_ok = [], True
    for s in info.siblings:
        p = target / s.rfilename
        rec = {"file": s.rfilename, "size": s.size, "present": p.exists()}
        if s.lfs:
            rec["sha256_expected"] = s.lfs.sha256
            rec["sha256"] = sha256_file(p) if p.exists() else None
            rec["verified"] = rec["sha256"] == s.lfs.sha256
            all_ok &= rec["verified"]
        files.append(rec)
    total = sum(f["size"] or 0 for f in files)
    write_json(small / "models" / "bf16_files.json", {
        "repo": m["hf_id"], "revision": m["revision"], "total_bytes": total,
        "all_lfs_verified": all_ok, "files": files})
    if not all_ok:
        raise RuntimeError("SHA-256 mismatch in downloaded weights")
    return {"total_gb": round(total / 1e9, 2), "verified": all_ok, "path": str(target)}


def build_llama_cpp(cfg: dict, cache_dir: Path, small: Path, work: Path = Path("/tmp/llama.cpp")) -> dict:
    """Clone the pinned llama.cpp, build CPU tools, and CUDA (sm_75) tools if nvcc exists."""
    lc = cfg["prep"]["llama_cpp"]
    logs = small / "logs"
    if not work.exists():
        sh(f"git clone --depth 1 --branch {lc['tag']} {lc['repo']} {work}", log_file=logs / "llama_cpp_clone.log")
    commit = sh("git rev-parse HEAD", cwd=work).strip()
    if commit != lc["commit"]:
        raise RuntimeError(f"llama.cpp commit {commit} != pinned {lc['commit']}")
    jobs = os.cpu_count() or 4
    targets = " ".join(lc["targets"])
    dest = cache_dir / "llama.cpp"
    result = {"commit": commit, "tag": lc["tag"], "builds": {}}

    nvcc = shutil.which("nvcc") or next((str(p) for p in Path("/usr/local").glob("cuda*/bin/nvcc")), None)
    variants = [("cpu", lc["common_flags"])]
    if nvcc:
        variants.append(("cuda", lc["common_flags"] + lc["cuda_flags"] + [f"-DCMAKE_CUDA_COMPILER={nvcc}"]))
    result["nvcc"] = nvcc

    for name, flags in variants:
        bdir = work / f"build-{name}"
        sh(f"cmake -B {bdir} {' '.join(flags)}", cwd=work, log_file=logs / f"llama_cpp_build_{name}.log")
        sh(f"cmake --build {bdir} --config Release -j {jobs} --target {targets}", cwd=work,
           log_file=logs / f"llama_cpp_build_{name}.log")
        out_bin = dest / name / "bin"
        out_bin.mkdir(parents=True, exist_ok=True)
        built = []
        for t in lc["targets"]:
            src = bdir / "bin" / t
            if src.exists():
                shutil.copy2(src, out_bin / t)
                built.append(t)
        version = sh(f"{out_bin / 'llama-cli'} --version", check=False)
        result["builds"][name] = {"flags": flags, "binaries": built, "version": version.strip()[-300:]}

    # Python side of llama.cpp (HF -> GGUF conversion) at the same commit
    src_dir = dest / "src"
    src_dir.mkdir(parents=True, exist_ok=True)
    for item in ["convert_hf_to_gguf.py", "gguf-py", "requirements", "requirements.txt", "LICENSE"]:
        p = work / item
        if p.is_dir():
            shutil.copytree(p, src_dir / item, dirs_exist_ok=True)
        elif p.exists():
            shutil.copy2(p, src_dir / item)
    write_json(small / "llama_cpp_build.json", result)
    (dest / "BUILD_INFO.json").write_text(json.dumps(result, indent=2))
    if not nvcc:
        log.warning("nvcc not found: CUDA build of llama.cpp moves to the GPU pilot")
    return {"commit": commit, "variants": list(result["builds"]), "nvcc": bool(nvcc)}
