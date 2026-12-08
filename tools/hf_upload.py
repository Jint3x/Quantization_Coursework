"""Verify the downloaded model files against the pins in config/versions.yaml, then upload to HF.
usage: python upload.py <repo root> <hfup dir> awq|gguf"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import yaml
from huggingface_hub import HfApi

repo, up, which = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
pins = yaml.safe_load((repo / "config" / "versions.yaml").read_text())["artifacts"]


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


api = HfApi()
if which == "awq":
    d = next(up.joinpath("awq").rglob("granite-4.2-8b-AWQ-W4A16"))
    for name, want in pins["awq"]["files"].items():
        p = d / name
        assert p.stat().st_size == want["bytes"] and sha(p) == want["sha256"], name
    extra = sorted(x.name for x in d.iterdir())
    print("verified", len(pins["awq"]["files"]), "files; dir has", extra)
    shutil.copy(up / "cards" / "awq_README.md", d / "README.md")
    rid = "Jint3x/granite-4.2-8b-AWQ-W4A16"
    api.create_repo(rid, repo_type="model", private=False, exist_ok=True)
    c = api.upload_folder(repo_id=rid, folder_path=str(d), commit_message="AWQ W4A16 g128 asym of granite-4.2-8b")
else:
    p = next(up.joinpath("gguf").rglob("granite-4.2-8b-Q4_K_M.gguf"))
    assert p.stat().st_size == pins["q4km"]["bytes"] and sha(p) == pins["q4km"]["sha256"]
    print("verified", p)
    rid = "Jint3x/granite-4.2-8b-Q4_K_M-GGUF"
    api.create_repo(rid, repo_type="model", private=False, exist_ok=True)
    api.upload_file(path_or_fileobj=str(p), path_in_repo=p.name, repo_id=rid, commit_message="Q4_K_M GGUF")
    c = api.upload_file(path_or_fileobj=str(up / "cards" / "gguf_README.md"), path_in_repo="README.md", repo_id=rid,
                        commit_message="Model card")
info = api.model_info(rid, files_metadata=True)
out = {"repo": rid, "sha": info.sha, "private": info.private,
       "files": {s.rfilename: {"bytes": s.size, "lfs_sha256": (s.lfs or {}).get("sha256") if isinstance(s.lfs, dict) else getattr(s.lfs, "sha256", None)}
                 for s in info.siblings}}
print(json.dumps(out, indent=1))
(up / f"{which}_hf_upload.json").write_text(json.dumps(out, indent=1))
