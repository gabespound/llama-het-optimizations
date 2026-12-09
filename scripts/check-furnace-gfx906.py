#!/usr/bin/env python3
"""Fail-closed check that the mixall tree contains the real gfx906 Furnace work.

This checker is intentionally conservative. A config file saying "furnace=true"
is not evidence that the K-quant repack/DPP/MoE kernels exist.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import sys

MARKER_GROUPS = {
    "repack": ["GGML_CUDA_REPACK", "repack"],
    "gfx906/gcn": ["gfx906", "GCN"],
    "DPP or ds_swizzle": ["dpp", "ds_swizzle"],
    "MoE MUL_MAT_ID": ["MUL_MAT_ID", "mul_mat_id"],
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default=str(Path(__file__).resolve().parents[1]))
    args = ap.parse_args()
    root = Path(args.root)
    candidates = list((root / "ggml/src").rglob("*.cu")) + list((root / "ggml/src").rglob("*.cuh")) + list((root / "ggml/src").rglob("*.cpp")) + list((root / "ggml/src").rglob("*.h"))
    blob = "\n".join(p.read_text(errors="ignore") for p in candidates)
    missing = []
    for label, markers in MARKER_GROUPS.items():
        if not any(m.lower() in blob.lower() for m in markers):
            missing.append(label)
    if missing:
        print("FURNACE CHECK: FAIL", file=sys.stderr)
        print("Missing capability markers: " + ", ".join(missing), file=sys.stderr)
        print("Do not advertise Furnace acceleration for gfx906 stages in this tree.", file=sys.stderr)
        print("Integrate/rebase the reviewable gfx906-perf commits, resolve them against mixall, then rerun this checker and benchmarks.", file=sys.stderr)
        return 2
    print("FURNACE CHECK: capability markers present")
    print("This is necessary but not sufficient: run the Q4_K/Q6_K correctness and llama-bench gates from docs/CASCADE-7GPU-JLENS-KV-TRANSFER.md.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
