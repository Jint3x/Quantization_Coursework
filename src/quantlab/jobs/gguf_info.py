"""Storage record of a GGUF file: metadata, per-tensor type and bytes, bits per weight (D20).

Runs with the convert venv and llama.cpp's own gguf-py (PYTHONPATH=<llama.cpp>/gguf-py).
Bits per weight = 8 x bytes / elements, overall and per component (embeddings, attention q/k/v/o,
MLP gate/up/down, output head, norms), and the count of tensors per quantization type - the
Q4_K_M "mixture" (§2.2.10 of the coursework).

Usage: python -m quantlab.jobs.gguf_info FILE.gguf OUT.json
"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

COMPONENTS = [("token_embd", r"^token_embd\."), ("output_head", r"^output\.weight"),
              ("attn_q", r"\.attn_q\."), ("attn_k", r"\.attn_k\."), ("attn_v", r"\.attn_v\."),
              ("attn_output", r"\.attn_output\."), ("ffn_gate", r"\.ffn_gate\."), ("ffn_up", r"\.ffn_up\."),
              ("ffn_down", r"\.ffn_down\."), ("norms", r"norm")]


def component(name: str) -> str:
    return next((c for c, pat in COMPONENTS if re.search(pat, name)), "other")


def main() -> None:
    from gguf import GGUFReader  # noqa: PLC0415
    from gguf.constants import GGUFValueType  # noqa: PLC0415

    path, out = Path(sys.argv[1]), Path(sys.argv[2])
    r = GGUFReader(path)
    meta = {}
    for name, f in r.fields.items():
        if name.startswith("GGUF."):
            continue
        if f.types and f.types[0] == GGUFValueType.ARRAY:
            n = len(f.data)
            meta[name] = f"<array of {n}>" if n > 16 else f.contents()
        else:
            meta[name] = f.contents()
    tensors, by_comp, by_type = [], defaultdict(lambda: [0, 0, 0]), defaultdict(lambda: [0, 0, 0])
    for t in r.tensors:
        typ = t.tensor_type.name
        rec = {"name": t.name, "type": typ, "shape": [int(x) for x in t.shape], "elements": int(t.n_elements),
               "bytes": int(t.n_bytes), "bpw": round(8 * t.n_bytes / t.n_elements, 4)}
        tensors.append(rec)
        for agg, key in ((by_comp, component(t.name)), (by_type, typ)):
            agg[key][0] += 1
            agg[key][1] += rec["elements"]
            agg[key][2] += rec["bytes"]

    def table(agg):
        return {k: {"tensors": n, "elements": e, "bytes": b, "bpw": round(8 * b / e, 4)}
                for k, (n, e, b) in sorted(agg.items())}

    comp_types = defaultdict(lambda: defaultdict(int))
    for t in tensors:
        comp_types[component(t["name"])][t["type"]] += 1
    tot_e = sum(t["elements"] for t in tensors)
    tot_b = sum(t["bytes"] for t in tensors)
    res = {"file": path.name, "file_bytes": path.stat().st_size, "tensor_count": len(tensors),
           "elements": tot_e, "tensor_bytes": tot_b, "bpw_overall": round(8 * tot_b / tot_e, 4),
           "by_component": table(by_comp), "by_type": table(by_type),
           "types_per_component": {k: dict(v) for k, v in comp_types.items()},
           "metadata": meta, "tensors": tensors}
    out.write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: res[k] for k in ("file", "file_bytes", "tensor_count", "bpw_overall")}))
    print(json.dumps(res["by_type"]))


if __name__ == "__main__":
    main()
