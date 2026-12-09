#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
BUILD=${BUILD:-$ROOT/build-desktop-3080-9070xt-dl}
JOBS=${JOBS:-$(nproc)}
CUDA_ARCH=${CUDA_ARCH:-86}
HIP_ARCH=${HIP_ARCH:-gfx1201}

need() { command -v "$1" >/dev/null 2>&1 || { echo "ERROR: required tool '$1' not found" >&2; exit 1; }; }
need cmake
need ninja
need nvcc

# CMake's native HIP language normally uses amdclang++ rather than hipcc.
HIP_COMPILER=${HIP_COMPILER:-}
if [[ -z "$HIP_COMPILER" ]]; then
    for c in /opt/rocm/llvm/bin/clang++ /usr/lib/llvm/rocm/bin/clang++ "$(command -v amdclang++ 2>/dev/null || true)"; do
        if [[ -n "$c" && -x "$c" ]]; then HIP_COMPILER=$c; break; fi
    done
fi
if [[ -z "$HIP_COMPILER" ]]; then
    echo "ERROR: ROCm HIP compiler not found (expected /opt/rocm/llvm/bin/clang++ or amdclang++)." >&2
    exit 1
fi

# Vulkan is required for the A/B backend build.  glslc may be supplied through
# Vulkan SDK or distro shaderc packages.
if ! command -v glslc >/dev/null 2>&1; then
    echo "ERROR: glslc not found; install shaderc/Vulkan SDK before the mixed backend build." >&2
    exit 1
fi

cmake -S "$ROOT" -B "$BUILD" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=ON \
    -DGGML_BACKEND_DL=ON \
    -DGGML_CPU=ON \
    -DGGML_NATIVE=ON \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
    -DGGML_HIP=ON \
    -DCMAKE_HIP_COMPILER="$HIP_COMPILER" \
    -DGPU_TARGETS="$HIP_ARCH" \
    -DGGML_HIP_MMQ_MFMA=ON \
    -DGGML_VULKAN=ON \
    -DLLAMA_BUILD_TESTS=ON \
    -DLLAMA_BUILD_TOOLS=ON \
    -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_SERVER=ON \
    "$@"

cmake --build "$BUILD" --target llama-server test-backend-ops llama-bench -j"$JOBS"

echo
echo "===== dynamic backend modules ====="
find "$BUILD/bin" -maxdepth 1 -type f \( \
    -name 'libggml-cuda*.so*' -o \
    -name 'libggml-hip*.so*' -o \
    -name 'libggml-vulkan*.so*' -o \
    -name 'libggml-cpu*.so*' \) -printf '%f\n' | sort

echo
echo "===== device discovery ====="
# A tiny support probe loads all dynamic modules and prints every device. It is
# allowed to fail if a backend driver is intentionally unavailable at runtime.
"$BUILD/bin/test-backend-ops" support -o NONE --output console 2>&1 | sed -n '1,100p' || true

echo
echo "Build complete: $BUILD"
echo "Do not select ROCm0 and Vulkan0 together for the same RX 9070 XT; benchmark them as alternate owners."
