#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

BIN="${BIN:-$PWD/build-desktop-native/bin/llama-server}"
MODEL="${MODEL:-/home/gabe/models/serve/Qwen3-Coder-Next-IQ4_XS.gguf}"
SIDECAR="${MODEL}.tier"
PORT="${PORT:-18080}"
OUTDIR="${OUTDIR:-/tmp/coder-layer-balance-ab}"
SEED="$OUTDIR/pristine-seed.tier"

mkdir -p "$OUTDIR"

if [[ ! -f "$SIDECAR" ]]; then
    echo "ERROR: seeded A/B requires $SIDECAR" >&2
    exit 1
fi
cp -a "$SIDECAR" "$SEED"

cleanup() {
    if [[ -f "$SEED" ]]; then
        cp -a "$SEED" "$SIDECAR"
    fi
}
trap cleanup EXIT

run_mode() {
    local name="$1"
    local balance="$2"
    local adapt="$3"
    local log="$OUTDIR/${name}.log"
    local stats="$OUTDIR/${name}.stats"

    cp -a "$SEED" "$SIDECAR"
    rm -f "$log" "$stats"

    echo
    echo "============================================================"
    echo " MODE: $name  BALANCE=$balance ADAPT=$adapt"
    echo "============================================================"

    env -u LLAMA_EXPERT_S \
      LLAMA_EXPERT_LAYER_BALANCE="$balance" \
      LLAMA_EXPERT_LAYER_MIN_S="${LLAMA_EXPERT_LAYER_MIN_S:-64}" \
      LLAMA_EXPERT_LAYER_HEAT_PRIOR="${LLAMA_EXPERT_LAYER_HEAT_PRIOR:-0.01}" \
      LLAMA_EXPERT_ADAPT="$adapt" \
      LLAMA_EXPERT_ASYNC_PROMOTE=1 \
      LLAMA_EXPERT_ADAPT_WARMUP="${LLAMA_EXPERT_ADAPT_WARMUP:-128}" \
      LLAMA_EXPERT_ADAPT_INTERVAL="${LLAMA_EXPERT_ADAPT_INTERVAL:-128}" \
      LLAMA_EXPERT_ADAPT_COLD_GATE=1 \
      LLAMA_EXPERT_ADAPT_COLD_ALPHA="${LLAMA_EXPERT_ADAPT_COLD_ALPHA:-0.05}" \
      LLAMA_EXPERT_ADAPT_COLD_LOW="${LLAMA_EXPERT_ADAPT_COLD_LOW:-0.02}" \
      LLAMA_EXPERT_ADAPT_COLD_MID="${LLAMA_EXPERT_ADAPT_COLD_MID:-0.05}" \
      LLAMA_EXPERT_ADAPT_COLD_HIGH="${LLAMA_EXPERT_ADAPT_COLD_HIGH:-0.10}" \
      LLAMA_EXPERT_ADAPT_INTERVAL_LOW="${LLAMA_EXPERT_ADAPT_INTERVAL_LOW:-512}" \
      LLAMA_EXPERT_ADAPT_INTERVAL_MID="${LLAMA_EXPERT_ADAPT_INTERVAL_MID:-256}" \
      LLAMA_EXPERT_ADAPT_INTERVAL_HIGH="${LLAMA_EXPERT_ADAPT_INTERVAL_HIGH:-128}" \
      LLAMA_EXPERT_ADAPT_INTERVAL_URGENT="${LLAMA_EXPERT_ADAPT_INTERVAL_URGENT:-64}" \
      LLAMA_EXPERT_ADAPT_MIN_DWELL="${LLAMA_EXPERT_ADAPT_MIN_DWELL:-64}" \
      LLAMA_EXPERT_ADAPT_RATIO="${LLAMA_EXPERT_ADAPT_RATIO:-1.5}" \
      LLAMA_EXPERT_TMAX=8 \
      LLAMA_EXPERT_VRAM_RESERVE_MB="${LLAMA_EXPERT_VRAM_RESERVE_MB:-2048}" \
      LLAMA_EXPERT_PREDICT=0 \
      LLAMA_EXPERT_PREFETCH_GB=0 \
      LLAMA_EXPERT_PREAD=0 \
      LLAMA_EXPERT_MADVISE=0 \
      LLAMA_EXPERT_STATS="$stats" \
      "$BIN" \
        --model "$MODEL" \
        --alias coder-next-local \
        --host 127.0.0.1 \
        --port "$PORT" \
        --device Vulkan0,CUDA0 \
        --split-mode layer \
        --tensor-split 16,10 \
        --gpu-layers all \
        --cpu-moe \
        --ctx-size 8192 \
        --batch-size 2048 \
        --ubatch-size 256 \
        --flash-attn on \
        --cache-type-k q8_0 \
        --cache-type-v q8_0 \
        --parallel 1 \
        --cont-batching \
        --jinja \
        -n 1024 \
        >"$log" 2>&1 &
    local pid=$!

    local ready=0
    for _ in $(seq 1 120); do
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "SERVER DIED DURING LOAD" >&2
            tail -120 "$log" >&2
            exit 1
        fi
        if curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
            ready=1
            break
        fi
        sleep 1
    done
    if [[ "$ready" != 1 ]]; then
        kill -INT "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
        echo "SERVER DID NOT BECOME READY" >&2
        exit 1
    fi

    grep -Ei \
      'loaded sidecar|seed coverage|layer-balanced|adaptive cold gate|adaptive repin|destination-bound|device [0-9]+.*S=' \
      "$log" || true

    for i in 1 2 3 4 5; do
        local json="$OUTDIR/${name}-${i}.json"
        curl -fsS "http://127.0.0.1:${PORT}/v1/chat/completions" \
          -H 'Content-Type: application/json' \
          -d '{
            "model":"coder-next-local",
            "messages":[{
              "role":"user",
              "content":"Write a Python function implementing an LRU cache using collections.OrderedDict. Then explain its time complexity."
            }],
            "temperature":0.2,
            "top_p":0.95,
            "max_tokens":512,
            "cache_prompt":false,
            "stream":false
          }' > "$json"
        python3 - "$name" "$i" "$json" <<'PY'
import json, sys
name, run, path = sys.argv[1:]
d = json.load(open(path))
t = d["timings"]
print(f"{name:16s} run={run} PP={t['prompt_per_second']:.2f} TG={t['predicted_per_second']:.2f}")
PY
    done

    kill -INT "$pid"
    wait "$pid" || true

    echo
    echo "=== $name STATS ==="
    cat "$stats" || true

    if [[ -f "$SIDECAR" ]]; then
        cp -a "$SIDECAR" "$OUTDIR/${name}.result.tier"
    fi
}

run_mode uniform-static   0 0
run_mode balanced-static  1 0
run_mode balanced-adapt   1 1

cp -a "$SEED" "$SIDECAR"

echo
echo "============================================================"
echo " TG SUMMARY"
echo "============================================================"
python3 - "$OUTDIR" <<'PY'
import json, sys
from statistics import mean
from pathlib import Path
root = Path(sys.argv[1])
for mode in ("uniform-static", "balanced-static", "balanced-adapt"):
    xs=[]
    for i in range(1,6):
        xs.append(json.loads((root/f"{mode}-{i}.json").read_text())["timings"]["predicted_per_second"])
    print(f"{mode:16s}: " + " ".join(f"{x:.2f}" for x in xs) + f"   mean={mean(xs):.2f} t/s")
PY
