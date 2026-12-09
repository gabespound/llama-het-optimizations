#!/usr/bin/env python3
"""Fail-closed structural audit for the portable llama-mixall source package."""
from __future__ import annotations
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]

REQUIRED = [
    "cmake/build-info.cmake",
    "common/build-info.cpp.in",
    "common/build-info.h",
    "common/hf-cache.cpp",
    "common/hf-cache.h",
    "common/ngram-cache.cpp",
    "common/ngram-cache.h",
    "src/llama-kv-cache.cpp",
    "src/llama-kv-cache.h",
    "src/llama-kv-cache-dsa.cpp",
    "src/llama-kv-cache-dsa.h",
    "src/llama-kv-cache-dsv4.cpp",
    "src/llama-kv-cache-dsv4.h",
    "src/llama-kv-cache-iswa.cpp",
    "src/llama-kv-cache-iswa.h",
    "ggml/src/ggml-opencl/cl-program-cache.cpp",
    "ggml/src/ggml-opencl/cl-program-cache.h",
    "ggml/src/ggml-cuda/repack-gcn.cu",
    "ggml/src/ggml-cuda/repack-gcn.cuh",
    "ggml/src/ggml-cpu/arch/x86/zen3-wide.h",
    "scripts/build-node.sh",
    "scripts/smoke-node.sh",
    "scripts/smoke-furnace-gfx906.sh",
    "scripts/check-furnace-gfx906.py",
    "scripts/bench-zen3-wide.py",
    "scripts/check-shared-context-groups.py",
]

RESTORED_CUDA = [
    "ggml/src/ggml-cuda/col2im-1d.cu",
    "ggml/src/ggml-cuda/col2im-1d.cuh",
    "ggml/src/ggml-cuda/dsv4-hc.cu",
    "ggml/src/ggml-cuda/dsv4-hc.cuh",
    "ggml/src/ggml-cuda/lightning-indexer.cu",
    "ggml/src/ggml-cuda/lightning-indexer.cuh",
    "ggml/src/ggml-cuda/mmq-config-ampere.cuh",
    "ggml/src/ggml-cuda/mmq-config-blackwell.cuh",
    "ggml/src/ggml-cuda/mmq-config-cdna.cuh",
    "ggml/src/ggml-cuda/mmq-config-pascal.cuh",
    "ggml/src/ggml-cuda/mmq-config-rdna2.cuh",
    "ggml/src/ggml-cuda/mmq-config-rdna4.cuh",
    "ggml/src/ggml-cuda/mmq-load-tiles.cuh",
    "ggml/src/ggml-cuda/mmq-vec-dot.cuh",
]

errors: list[str] = []
for rel in REQUIRED + RESTORED_CUDA:
    if not (ROOT / rel).is_file():
        errors.append(f"missing required source: {rel}")

# The branch's tools use the historical no-argument build-info ABI.
h = (ROOT / "common/build-info.h").read_text(errors="ignore") if (ROOT / "common/build-info.h").exists() else ""
if "void llama_print_build_info(void);" not in h:
    errors.append("common/build-info.h does not expose the branch-compatible no-arg llama_print_build_info()")

# Preserve llama-mixall's extended expert routing helper ABI in the Furnace port.
rp = (ROOT / "ggml/src/ggml-cuda/repack-gcn.cu").read_text(errors="ignore") if (ROOT / "ggml/src/ggml-cuda/repack-gcn.cu").exists() else ""
if not re.search(r"si1\s*,\s*sis1\s*,\s*false\s*,\s*stream\s*,\s*false\s*\)", rp, re.S):
    errors.append("Furnace MUL_MAT_ID helper call does not preserve write_inverse/tiered_hot arguments")
if "#if !defined(GGML_USE_HIP)" not in rp:
    errors.append("Furnace translation unit is not isolated from CUDA/NVIDIA builds")

cuda = (ROOT / "ggml/src/ggml-cuda/ggml-cuda.cu").read_text(errors="ignore") if (ROOT / "ggml/src/ggml-cuda/ggml-cuda.cu").exists() else ""
for marker in ["ggml_backend_cuda_repack_buffer_type", "ggml_backend_buft_is_cuda_repack", "event_query"]:
    if marker not in cuda:
        errors.append(f"ggml-cuda.cu missing portability marker: {marker}")

# Hopper WMMA FlashAttention is an upstream CUDA optimization and is allowed
# in the consolidated tree. Furnace remains safe because repack-gcn.cu is
# independently gated behind GGML_USE_HIP and NVIDIA builds use its stubs.


# Preserve MIXALL dynamic multi-pool shared-context ABI across future source syncs.
shared_server = (ROOT / "tools/server/server-context.cpp").read_text(errors="ignore") if (ROOT / "tools/server/server-context.cpp").exists() else ""
for marker in ["struct shared_context_group", "shared_ctx_groups", "anchor_seq", "shared_ctx_get_or_create", "shared_ctx_publish_anchor_if_ready"]:
    if marker not in shared_server:
        errors.append(f"shared-context group implementation missing marker: {marker}")

trash = sorted(
    p.relative_to(ROOT).as_posix()
    for p in ROOT.rglob("*")
    if p.is_file() and (".before-" in p.name or p.name.endswith(".bak"))
)
if trash:
    errors.append("agent scratch/backup files remain: " + ", ".join(trash[:12]))

if errors:
    print("MULTINODE SOURCE CHECK: FAIL", file=sys.stderr)
    for e in errors:
        print(" -", e, file=sys.stderr)
    raise SystemExit(2)

print("MULTINODE SOURCE CHECK: PASS")
print("required custom KV/cache sources present")
print("build-info ABI matches this fork")
print("Furnace is HIP-only and preserves llama-mixall expert-routing ABI")
print("CUDA/HIP source files deleted by the broad agent merge are restored")
