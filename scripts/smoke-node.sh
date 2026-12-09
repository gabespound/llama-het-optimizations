#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROFILE="${1:-}"
BUILD="${2:-$ROOT/build-$PROFILE}"
if [[ -z "$PROFILE" || ! -x "$BUILD/bin/llama-server" ]]; then
    echo "usage: scripts/smoke-node.sh PROFILE [BUILD_DIR]" >&2
    exit 2
fi

export LD_LIBRARY_PATH="$BUILD/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

echo "=== version ==="
"$BUILD/bin/llama-server" --version

echo
echo "=== GGML library resolution ==="
bad=0
while IFS= read -r f; do
    echo "--- $f"
    ldd "$f" 2>/dev/null | grep -E 'ggml|cuda|hip|amdhip|rocblas|vulkan' || true
    if ldd "$f" 2>/dev/null | grep -E '/usr/lib[^ ]*/libggml|/lib[^ ]*/libggml' >/dev/null; then
        echo "ERROR: $f resolves a distro/system libggml instead of this build" >&2
        bad=1
    fi
done < <(find "$BUILD/bin" -maxdepth 1 -type f \( -name 'llama-server' -o -name 'libggml*.so*' \) | sort)
(( bad == 0 )) || exit 3

echo
echo "=== devices ==="
DEVICES="$("$BUILD/bin/llama-server" --list-devices 2>&1)"
printf '%s\n' "$DEVICES"

case "$PROFILE" in
  h200)
    grep -Eqi 'CUDA[0-9]*:.*H200|H200.*CUDA' <<<"$DEVICES" || {
      echo "ERROR: H200 CUDA device not visible" >&2; exit 4; }
    ;;
  rtx6000ada|rtx4000ada)
    grep -Eqi 'CUDA[0-9]*:.*(RTX|Ada)|Ada.*CUDA' <<<"$DEVICES" || {
      echo "ERROR: Ada CUDA device not visible" >&2; exit 4; }
    ;;
  desktop-3080-9070xt)
    grep -Eqi 'CUDA[0-9]*:.*3080|3080.*CUDA' <<<"$DEVICES" || {
      echo "ERROR: RTX 3080 is not visible through CUDA" >&2; exit 4; }
    grep -Eqi 'Vulkan[0-9]*:.*(9070|gfx1201)|9070.*Vulkan' <<<"$DEVICES" || {
      echo "ERROR: RX 9070 XT is not visible through Vulkan" >&2; exit 4; }
    ;;
  amd7)
    python3 "$ROOT/scripts/check-furnace-gfx906.py" "$ROOT"
    HOST_JSON="$(mktemp)"
    trap 'rm -f "$HOST_JSON"' EXIT
    python3 "$ROOT/scripts/probe-mixed-host.py" --output "$HOST_JSON" >/dev/null
    python3 - "$HOST_JSON" <<'PY'
import json, sys
p=json.load(open(sys.argv[1]))
g=p["gpus"]["physical_devices"]
veg=[x for x in g if x.get("arch")=="gfx906" or "Radeon VII" in x.get("name","")]
xtx=[x for x in g if x.get("arch")=="gfx1100" or "7900 XTX" in x.get("name","")]
nv=[x for x in g if x.get("type")=="nvidia" or "NVIDIA" in x.get("name","")]
print(f"physical GPUs: total={len(g)} vega/gfx906={len(veg)} xtx/gfx1100={len(xtx)} nvidia={len(nv)}")
for x in g:
    print(" ", x.get("name"), x.get("arch"), sorted(x.get("backends",{})))
if len(veg) != 4 or len(xtx) != 3 or nv:
    raise SystemExit("ERROR: expected exactly 4x gfx906 + 3x gfx1100 and no NVIDIA on amd7")
PY
    echo
    echo "Furnace source gate passed. Hardware correctness/perf A/B still requires"
    echo "scripts/smoke-furnace-gfx906.sh with real Q4_K and Q6_K models."
    ;;
  *)
    echo "ERROR: unknown profile $PROFILE" >&2; exit 2 ;;
esac

echo
echo "PASS: $PROFILE build/runtime smoke"
