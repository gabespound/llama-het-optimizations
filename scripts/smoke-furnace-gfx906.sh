#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="${BUILD_DIR:-$ROOT/build-amd7}"
DEVICE="${VEGA_DEVICE:-}"
Q4="${Q4_MODEL:-}"
Q6="${Q6_MODEL:-}"

usage() {
cat >&2 <<EOF
usage:
  VEGA_DEVICE='ROCmN' Q4_MODEL=/path/q4.gguf Q6_MODEL=/path/q6.gguf \
    BUILD_DIR=/path/build-amd7 scripts/smoke-furnace-gfx906.sh

Use an actual --list-devices name for a Radeon VII/gfx906. The script performs
same-binary repack OFF/ON correctness and llama-bench A/B tests.
EOF
}

python3 "$ROOT/scripts/check-furnace-gfx906.py" "$ROOT"
[[ -x "$BUILD/bin/llama-cli" && -x "$BUILD/bin/llama-bench" ]] || { usage; exit 2; }
[[ -n "$DEVICE" && -f "$Q4" && -f "$Q6" ]] || { usage; exit 2; }

export LD_LIBRARY_PATH="$BUILD/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

run_one() {
    local tag="$1" model="$2"
    echo
    echo "=== $tag deterministic correctness: canonical ==="
    GGML_CUDA_REPACK=0 "$BUILD/bin/llama-cli" \
      --device "$DEVICE" -m "$model" -ngl 999 -c 2048 \
      --seed 1234 --temp 0 -n 32 \
      -p 'Return exactly the integer sum of 137 and 284, then stop.' \
      >"$TMP/$tag.off" 2>&1

    echo "=== $tag deterministic correctness: Furnace ==="
    env -u GGML_CUDA_REPACK "$BUILD/bin/llama-cli" \
      --device "$DEVICE" -m "$model" -ngl 999 -c 2048 \
      --seed 1234 --temp 0 -n 32 \
      -p 'Return exactly the integer sum of 137 and 284, then stop.' \
      >"$TMP/$tag.on" 2>&1

    # Timing/log prefixes differ, so show generated tails rather than requiring
    # byte-identical stderr. Any content divergence must be reviewed.
    echo "--- canonical tail"; tail -20 "$TMP/$tag.off"
    echo "--- Furnace tail";   tail -20 "$TMP/$tag.on"

    echo
    echo "=== $tag benchmark: canonical ==="
    GGML_CUDA_REPACK=0 "$BUILD/bin/llama-bench" \
      --device "$DEVICE" -m "$model" -ngl 999 -p 512 -n 128 -r 5 \
      | tee "$TMP/$tag.bench.off"

    echo
    echo "=== $tag benchmark: Furnace ==="
    env -u GGML_CUDA_REPACK "$BUILD/bin/llama-bench" \
      --device "$DEVICE" -m "$model" -ngl 999 -p 512 -n 128 -r 5 \
      | tee "$TMP/$tag.bench.on"
}

run_one q4 "$Q4"
run_one q6 "$Q6"

echo
echo "=== low-level backend op help (use exact supported filters on this build) ==="
"$BUILD/bin/test-backend-ops" --help | head -80 || true

echo
echo "PASS means: checker passes, both modes run without NaN/crash, deterministic"
echo "content agrees, and Furnace is beneficial on the actual gfx906 shapes."
echo "Do not call Furnace production-ready from the source-marker checker alone."
