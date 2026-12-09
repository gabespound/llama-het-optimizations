#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROFILE="${1:-}"
if [[ -z "$PROFILE" ]]; then
    cat >&2 <<'USAGE'
usage: scripts/build-node.sh PROFILE

Profiles:
  h200                  H200/Hopper, CUDA sm_90 + native AVX-512 host
  rtx6000ada            RTX 6000 Ada 48GB, CUDA sm_89 + native AVX-512 host
  rtx4000ada            compatibility alias for Ada/sm_89
  desktop-3080-9070xt   RTX 3080 CUDA sm_86 + RX 9070 XT Vulkan
  amd7                  4x Radeon VII gfx906 + 3x RX 7900 XTX gfx1100,
                        HIP Furnace + Vulkan + dynamic Zen3-WIDE CPU variants
USAGE
    exit 2
fi

case "$PROFILE" in
    h200|rtx6000ada|rtx4000ada|desktop-3080-9070xt|amd7) ;;
    *) echo "ERROR: unknown profile: $PROFILE" >&2; exit 2 ;;
esac

need() { command -v "$1" >/dev/null 2>&1 || { echo "ERROR: required tool '$1' not found" >&2; exit 2; }; }
need cmake
need ninja

JOBS="${JOBS:-$(nproc)}"
BUILD_DIR="${BUILD_DIR:-$ROOT/build-$PROFILE}"
BUILD_TYPE="${BUILD_TYPE:-Release}"
DEEPGEMM_ROOT="${DEEPGEMM_ROOT:-/opt/DeepGEMM}"
DEEPGEMM_PYTHON="${DEEPGEMM_PYTHON:-python3.12}"
DEEPGEMM_ADAPTER_BUILD="$BUILD_DIR/deepgemm-adapter"
DEEPGEMM_ADAPTER_SO="$DEEPGEMM_ADAPTER_BUILD/libggml-deepgemm.so"

COMMON=(
    -G Ninja
    "-DCMAKE_BUILD_TYPE=$BUILD_TYPE"
    -DBUILD_SHARED_LIBS=ON
    -DGGML_CPU=ON
    -DGGML_CPU_REPACK=ON
    -DLLAMA_BUILD_SERVER=ON
    -DLLAMA_BUILD_TOOLS=ON
    -DLLAMA_BUILD_TESTS=ON
    -DLLAMA_BUILD_EXAMPLES=OFF
    -DLLAMA_BUILD_UI=OFF
    -DLLAMA_OPENSSL=OFF
)

CPU=()
GPU=()
case "$PROFILE" in
  h200)
    need nvcc
    CPU=(-DGGML_BACKEND_DL=OFF -DGGML_CPU_ALL_VARIANTS=OFF -DGGML_NATIVE=ON)
    GPU=(
      -DGGML_CUDA=ON
      -DGGML_CUDA_DEEPGEMM=ON
      "-DGGML_CUDA_DEEPGEMM_LIBRARY=$DEEPGEMM_ADAPTER_SO"
      "-DCMAKE_CUDA_ARCHITECTURES=${MIXALL_CUDA_ARCH:-90}"
      -DGGML_CUDA_GRAPHS=ON
      -DGGML_CUDA_FA=ON
      -DGGML_CUDA_FA_ALL_QUANTS=ON
      -DGGML_CUDA_NCCL=OFF
      -DGGML_HIP=OFF
      -DGGML_VULKAN=OFF
    )
    ;;
  rtx6000ada|rtx4000ada)
    need nvcc
    CPU=(-DGGML_BACKEND_DL=OFF -DGGML_CPU_ALL_VARIANTS=OFF -DGGML_NATIVE=ON)
    GPU=(
      -DGGML_CUDA=ON
      "-DCMAKE_CUDA_ARCHITECTURES=${MIXALL_CUDA_ARCH:-89}"
      -DGGML_CUDA_GRAPHS=ON
      -DGGML_CUDA_FA=ON
      -DGGML_CUDA_FA_ALL_QUANTS=ON
      -DGGML_CUDA_NCCL=OFF
      -DGGML_HIP=OFF
      -DGGML_VULKAN=OFF
    )
    ;;
  desktop-3080-9070xt)
    need nvcc
    CPU=(-DGGML_BACKEND_DL=OFF -DGGML_CPU_ALL_VARIANTS=OFF -DGGML_NATIVE=ON)
    GPU=(
      -DGGML_CUDA=ON
      "-DCMAKE_CUDA_ARCHITECTURES=${MIXALL_CUDA_ARCH:-86}"
      -DGGML_CUDA_GRAPHS=ON
      -DGGML_CUDA_FA=ON
      -DGGML_CUDA_FA_ALL_QUANTS=ON
      -DGGML_CUDA_NCCL=OFF
      -DGGML_HIP=OFF
      -DGGML_VULKAN=ON
    )
    ;;
  amd7)
    need hipcc
    # Dynamic CPU variants are intentional: Zen3-WIDE remains selectable while
    # the same source package still builds correctly on the NVIDIA nodes.
    CPU=(-DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON -DGGML_NATIVE=OFF)
    GPU=(
      -DGGML_CUDA=OFF
      -DGGML_HIP=ON
      "-DGPU_TARGETS=${MIXALL_HIP_TARGETS:-gfx906;gfx1100}"
      -DGGML_HIP_GRAPHS=ON
      -DGGML_VULKAN=ON
    )
    python3 "$ROOT/scripts/check-furnace-gfx906.py" "$ROOT"
    ;;
esac

echo "=== llama-wackmall-mixed node build ==="
echo "profile: $PROFILE"
echo "root:    $ROOT"
echo "build:   $BUILD_DIR"
echo "jobs:    $JOBS"

rm -rf "$BUILD_DIR"

if [[ "$PROFILE" == "h200" ]]; then
    if [[ ! -d "$DEEPGEMM_ROOT" ]]; then
        echo "ERROR: H200 profile requires DeepGEMM at $DEEPGEMM_ROOT" >&2
        echo "       Set DEEPGEMM_ROOT explicitly; refusing a silent CUDA fallback build." >&2
        exit 2
    fi
    need "$DEEPGEMM_PYTHON"
    TORCH_PREFIX="$($DEEPGEMM_PYTHON - <<'PYTORCH'
import torch
print(torch.utils.cmake_prefix_path)
PYTORCH
)"
    cmake -S "$ROOT/tools/deepgemm-adapter" -B "$DEEPGEMM_ADAPTER_BUILD" -G Ninja \
        "-DCMAKE_BUILD_TYPE=$BUILD_TYPE" \
        "-DDEEPGEMM_ROOT=$DEEPGEMM_ROOT" \
        "-DPython_EXECUTABLE=$(command -v "$DEEPGEMM_PYTHON")" \
        "-DCMAKE_PREFIX_PATH=$TORCH_PREFIX"
    cmake --build "$DEEPGEMM_ADAPTER_BUILD" -j"$JOBS" --target ggml-deepgemm
    test -s "$DEEPGEMM_ADAPTER_SO" || { echo "ERROR: DeepGEMM adapter was not produced" >&2; exit 2; }
fi

cmake -S "$ROOT" -B "$BUILD_DIR" "${COMMON[@]}" "${CPU[@]}" "${GPU[@]}"

TARGETS=(
  llama-server llama-cli llama-bench llama-quantize llama-imatrix
  llama-perplexity test-backend-ops
)
cmake --build "$BUILD_DIR" -j"$JOBS" --target "${TARGETS[@]}"

echo
python3 "$ROOT/scripts/validate-multinode-source.py"
if [[ "$PROFILE" == "h200" ]]; then
    echo "DeepGEMM adapter: $DEEPGEMM_ADAPTER_SO"
    ldd "$DEEPGEMM_ADAPTER_SO" || true
fi
echo "PASS: built $PROFILE -> $BUILD_DIR"
