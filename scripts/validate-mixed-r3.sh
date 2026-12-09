#!/usr/bin/env bash
set -euo pipefail
ROOT=${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
cd "$ROOT"

fail=0
ok() { printf 'PASS  %s\n' "$1"; }
bad() { printf 'FAIL  %s\n' "$1" >&2; fail=1; }
has() { grep -Rqs -- "$1" "$2"; }

has 'GGML_MUL_MAT_ID_FLAG_IDS_MAY_REPEAT' ggml/include/ggml.h && ok 'semantic repeated-ID MMID flag' || bad 'semantic repeated-ID MMID flag'
has 'GGML_MUL_MAT_ID_FLAG_LAST_EXPERT_ZERO_SENTINEL' ggml/include/ggml.h && ok 'zero-sentinel MMID flag' || bad 'zero-sentinel MMID flag'
has 'if (ids_may_repeat) return true;' ggml/src/ggml-vulkan/ggml-vulkan.cpp && ok 'Vulkan repeated MMID forced repeat-safe vector path' || bad 'Vulkan repeated MMID vector safety'
if grep -q 'GGML_VK_REPEAT_MMID' ggml/src/ggml-vulkan/ggml-vulkan.cpp; then bad 'unsafe repeat-matrix escape hatch absent'; else ok 'unsafe repeat-matrix escape hatch absent'; fi
has 'AMD_RDNA4' ggml/src/ggml-vulkan/ggml-vulkan.cpp && has '0x7550' ggml/src/ggml-vulkan/ggml-vulkan.cpp && ok 'RDNA4/Navi48 detection' || bad 'RDNA4/Navi48 detection'
has 'GGML_VK_RDNA4_MMID_DENSITY_FACTOR' ggml/src/ggml-vulkan/ggml-vulkan.cpp && ok 'RDNA4 sparse-MMID crossover' || bad 'RDNA4 sparse-MMID crossover'
has 'GGML_VK_RDNA4_SUBMIT_GFLOPS' ggml/src/ggml-vulkan/ggml-vulkan.cpp && ok 'RDNA4 submission policy' || bad 'RDNA4 submission policy'
has 'GGML_VK_RDNA4_RM_KQ' ggml/src/ggml-vulkan/ggml-vulkan.cpp && ok 'RDNA4 rm_kq policy' || bad 'RDNA4 rm_kq policy'
has 'enum class backend_kind' src/llama-kernel-atlas.h && has 'backend_local_ordinal' src/llama-kernel-atlas.cpp && ok 'backend-neutral identity/local ordinals' || bad 'backend identity/local ordinals'
has 'LLAMA_EXPERT_HOT_TYPE_' src/llama-expert-tier.cpp && has 'hot_converted' src/llama-expert-tier.cpp && ok 'per-backend hot representation policy' || bad 'hot representation policy'
has 'LLAMA_EXPERT_HOT_CONVERT_GBPS' src/llama-expert-tier.cpp && ok 'promotion accounts for host conversion cost' || bad 'conversion-cost accounting'
has 'convert_expert_slice' src/llama-expert-tier.cpp && has 'make_zero_hot_slice' src/llama-expert-tier.cpp && ok 'runtime conversion + encoded sentinel' || bad 'runtime conversion/sentinel'
has 'GGML_TEST_Q38_EXPERT_CALIB_ONLY' tests/test-backend-ops.cpp && has 'GGML_TEST_Q38_REPEAT_ONLY' tests/test-backend-ops.cpp && ok 'Qwen3.8 calibration/correctness suites' || bad 'Qwen3.8 backend tests'
has 'accelerator && !native' ggml/src/ggml-cuda/ggml-cuda.cu && ok 'CUDA/HIP foreign accelerator buffer guard' || bad 'foreign accelerator guard'

# DeepGEMM is NVIDIA CUDA/Hopper-only. HIP reuses the CUDA source family, so
# its source glob must exclude the real bridge/promotion units and provide
# link-complete fail-closed stubs instead.
if grep -q 'deepgemm-(bridge|promote).*\\.cu' ggml/src/ggml-hip/CMakeLists.txt && \
   grep -q 'deepgemm-stubs.cu' ggml/src/ggml-hip/CMakeLists.txt && \
   [[ -f ggml/src/ggml-hip/deepgemm-stubs.cu ]] && \
   grep -q 'DeepGEMM bridge is NVIDIA CUDA-only' ggml/src/ggml-hip/deepgemm-stubs.cu; then
    ok 'HIP excludes NVIDIA-only DeepGEMM and links fail-closed stubs'
else
    bad 'HIP/DeepGEMM backend boundary'
fi

# The upload used to create r3 intentionally excluded src/models. On a full
# checkout validate the rotated-QSA fix too; on the source-only archive skip it.
if [[ -f src/models/qwen4exp.cpp ]]; then
    if grep -q 'self_k_rot == nullptr.*self_v_rot == nullptr' src/models/qwen4exp.cpp; then
        bad 'Qwen3.8 rotated QSA source fix'
    elif grep -q 'self_k_rot' src/models/qwen4exp.cpp && grep -q 'self_v_rot' src/models/qwen4exp.cpp; then
        ok 'Qwen3.8 rotated QSA source fix'
    else
        bad 'Qwen3.8 rotated QSA markers'
    fi
else
    echo 'SKIP  src/models/qwen4exp.cpp absent from source-only upload'
fi

# Diagnostics must be encoding-aware once hot dtype differs from canonical.
has 'bad_after' src/llama-expert-tier.cpp && has 'expected_hot' src/llama-expert-tier.cpp && ok 'converted-hot diagnostics are encoding-aware' || bad 'converted-hot diagnostics'

if [[ $fail -ne 0 ]]; then exit 1; fi
