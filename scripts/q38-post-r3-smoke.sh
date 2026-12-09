#!/usr/bin/env bash
set -euo pipefail
ROOT=${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
BUILD=${BUILD:-$ROOT/build-desktop-3080-9070xt}
SERVER=${SERVER:-$BUILD/bin/llama-server}
MODEL=${MODEL:-/home/gabe/models/qwen38-flash-next-hetero/reference/unsloth-q4xl/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf}
PORT=${PORT:-30139}
OUT=${OUT:-$HOME/q38-debug/r3-smoke-$(date +%Y%m%d-%H%M%S)}
mkdir -p "$OUT"

cmake --build "$BUILD" --target llama-server -j"$(nproc)"
pkill -TERM -x llama-server 2>/dev/null || true
sleep 1

unset LLAMA_ATTN_ROT_DISABLE
# Native hot dtype by default: this validates r3 without introducing a second
# variable. Atlas-driven conversion is enabled only after calibration.
env \
  LLAMA_EXPERT_HOT_TYPE=native \
  LLAMA_EXPERT_S=8 \
  LLAMA_EXPERT_VRAM_RESERVE_MB=2048 \
  LLAMA_EXPERT_RUNTIME_RESERVE_MB=1024 \
  LLAMA_EXPERT_ADAPT=0 \
  LLAMA_EXPERT_ASYNC_PROMOTE=0 \
  LLAMA_EXPERT_LAYER_BALANCE=0 \
  LLAMA_EXPERT_PREDICT=0 \
  "$SERVER" -m "$MODEL" --host 127.0.0.1 --port "$PORT" \
    --device Vulkan0 --split-mode layer --gpu-layers 38 --cpu-moe \
    --ctx-size 16384 --batch-size 1024 --ubatch-size 256 \
    --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 \
    --parallel 1 --threads 8 --threads-batch 8 --jinja \
    >"$OUT/server.log" 2>&1 &
PID=$!
trap 'kill -TERM "$PID" 2>/dev/null || true; wait "$PID" 2>/dev/null || true' EXIT
for _ in $(seq 1 1200); do
    curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && break
    kill -0 "$PID" 2>/dev/null || { tail -200 "$OUT/server.log"; exit 1; }
    sleep .5
done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || { echo 'server not ready'; exit 1; }

ask() {
  local name=$1 prompt=$2 expected=$3
  curl -sS "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
    -d "$(jq -n --arg p "$prompt" '{model:"x",messages:[{role:"user",content:$p}],temperature:0,seed:42,max_tokens:32,chat_template_kwargs:{enable_thinking:false}}')" \
    >"$OUT/$name.json"
  jq -r '.choices[0].message.content // .error // .' "$OUT/$name.json" | tee "$OUT/$name.txt"
  grep -Fq "$expected" "$OUT/$name.txt" || { echo "FAIL $name expected '$expected'"; exit 1; }
}
ask prefill33 'Read all of this before answering. Alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon phi chi psi omega one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen. Answer exactly: PREFILL33 PASS' 'PREFILL33 PASS'
ask qsa 'Read this sentence and answer exactly: QSA PASS' 'QSA PASS'

grep -Eai 'assert|abort|segfault|out of bounds|corrupt|vulkan.*error|cuda.*error' "$OUT/server.log" && { echo 'FAIL error scan'; exit 1; } || true
echo "PASS r3 correctness smoke: $OUT"
