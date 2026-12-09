#!/usr/bin/env python3
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
checks = {
    "build option": (root/"ggml/CMakeLists.txt", "GGML_CUDA_DEEPGEMM"),
    "plugin ABI": (root/"ggml/src/ggml-cuda/deepgemm-plugin.h", "GGML_DEEPGEMM_ABI_VERSION"),
    "bridge": (root/"ggml/src/ggml-cuda/deepgemm-bridge.cpp", "ggml_cuda_deepgemm_dense"),
    "promotion cache": (root/"ggml/src/ggml-cuda/deepgemm-promote.cu", "ggml_cuda_deepgemm_promote_weight"),
    "dense dispatch": (root/"ggml/src/ggml-cuda/ggml-cuda.cu", "ggml_cuda_deepgemm_dense"),
    "grouped dispatch": (root/"ggml/src/ggml-cuda/ggml-cuda.cu", "ggml_cuda_deepgemm_grouped_sorted"),
    "E4M3 type": (root/"ggml/include/ggml.h", "GGML_TYPE_F8_E4M3"),
    "E5M2 type": (root/"ggml/include/ggml.h", "GGML_TYPE_F8_E5M2"),
    "CLI promotion": (root/"common/arg.cpp", "--deepgemm-promote"),
    "JLens promotion": (root/"common/arg.cpp", "--deepgemm-promote-jlens"),
    "shared-context groups": (root/"tools/server/server-context.cpp", "shared context group"),
}
failed=[]
for name,(path,needle) in checks.items():
    ok=path.exists() and needle in path.read_text(errors="ignore")
    print(f"{'PASS' if ok else 'FAIL'}: {name}: {path.relative_to(root)}")
    if not ok: failed.append(name)
if failed:
    print("FAILED:", ", ".join(failed), file=sys.stderr)
    raise SystemExit(1)
print("DEEPGEMM / FP8 / BF16 SOURCE CHECK: PASS")
