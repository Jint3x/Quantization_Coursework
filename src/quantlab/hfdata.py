"""Read rows from pinned parquet files on the Hugging Face Hub.

Only the requested row groups are fetched (HTTP range requests), so large
dataset shards never need to be downloaded completely.
"""
from __future__ import annotations

import logging

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

log = logging.getLogger("quantlab")
_fs = None


def _fsys() -> HfFileSystem:
    global _fs
    if _fs is None:
        _fs = HfFileSystem()
    return _fs


def read_rows(repo: str, revision: str, file: str, row_groups: list[int] | None = None,
              columns: list[str] | None = None) -> list[dict]:
    """Return rows as dicts; each row gets `_row`, its index within the file."""
    path = f"datasets/{repo}@{revision}/{file}"
    pf = pq.ParquetFile(_fsys().open(path, block_size=8 << 20))
    md = pf.metadata
    starts, acc = [], 0
    for i in range(md.num_row_groups):
        starts.append(acc)
        acc += md.row_group(i).num_rows
    groups = list(range(md.num_row_groups)) if row_groups is None else [g for g in row_groups if g < md.num_row_groups]
    rows: list[dict] = []
    for g in groups:
        table = pf.read_row_group(g, columns=columns)
        for j, r in enumerate(table.to_pylist()):
            r["_row"] = starts[g] + j
            rows.append(r)
    log.info("read %d rows from %s (row groups %s of %d)", len(rows), path,
             "all" if row_groups is None else groups, md.num_row_groups)
    return rows


def list_files(repo: str, revision: str) -> list[str]:
    from huggingface_hub import HfApi  # noqa: PLC0415

    return HfApi().list_repo_files(repo, repo_type="dataset", revision=revision)
