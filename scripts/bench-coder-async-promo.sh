#!/usr/bin/env bash
set -euo pipefail

REPO="${REPO:-/opt/llm_serve/llama-wackmall-mixed}"
BIN="${BIN:-$REPO/build-desktop-native/bin/llama-server}"
MODEL="${MODEL:-/home/gabe/models/serve/Qwen3-Coder-Next-IQ4_XS.gguf}"
PORT="${PORT:-18080}"
SEED="${MODEL}.tier"
WORK="${WORK:-/tmp/coder-async-ab}"
mkdir -p "$WORK"

if [[ ! -x "$BIN" ]]; then
    echo "missing executable: $BIN" >&2
    exit 1
fi
if [[ ! -f "$MODEL" ]]; then
    echo "missing model: $MODEL" >&2
    exit 1
fi
if [[ ! -f "$SEED" ]]; then
    echo "missing sidecar seed: $SEED" >&2
    echo "ADAPT=0 needs a seed/HOT set for a fair static-vs-adaptive A/B." >&2
    exit 1
fi

GOLD="$WORK/golden.tier"
cp -a "$SEED" "$GOLD"

cleanup() {
    if [[ -n "${PID:-}" ]] && kill -0 "$PID" 2>/dev/null; then
        kill -INT "$PID" 2>/dev/null || true
        wait "$PID" 2>/dev/null || true
    fi
    cp -a "$GOLD" "$SEED"
}
trap cleanup EXIT

request() {
    local out="$1"
    curl -fsS "http://127.0.0.1:${PORT}/v1/chat/completions" \
      -H 'Content-Type: application/json' \
      -d '{
        "model":"coder-next-local",
        "messages":[{"role":"user","content":"Write a Python function implementing an LRU cache using collections.OrderedDict. Then explain its time complexity."}],
        "temperature":0.2,
        "top_p":0.95,
        "max_tokens":512,
        "cache_prompt":false,
        "stream":false
      }' >"$out"
}

run_mode() {
    local name="$1" adapt="$2" async="$3"
    local log="$WORK/$name.log" stats="$WORK/$name.stats"
    cp -a "$GOLD" "$SEED"
    rm -f "$log" "$stats"

    echo
    echo "===== $name: ADAPT=$adapt ASYNC_PROMOTE=$async ====="

    env \
      LLAMA_EXPERT_ADAPT="$adapt" \
      LLAMA_EXPERT_ASYNC_PROMOTE="$async" \
      LLAMA_EXPERT_ADAPT_WARMUP=32 \
      LLAMA_EXPERT_ADAPT_INTERVAL=16 \
      LLAMA_EXPERT_ADAPT_MIN_DWELL=32 \
      LLAMA_EXPERT_ADAPT_RATIO=1.35 \
      LLAMA_EXPERT_TMAX=8 \
      LLAMA_EXPERT_VRAM_RESERVE_MB=2048 \
      LLAMA_EXPERT_PREDICT=0 \
      LLAMA_EXPERT_PREFETCH_GB=0 \
      LLAMA_EXPERT_PREAD=0 \
      LLAMA_EXPERT_MADVISE=0 \
      LLAMA_EXPERT_STATS="$stats" \
      "$BIN" \
        --model "$MODEL" \
        --alias coder-next-local \
        --host 127.0.0.1 --port "$PORT" \
        --device Vulkan0,CUDA0 \
        --split-mode layer --tensor-split 16,10 \
        --gpu-layers all --cpu-moe \
        --ctx-size 8192 --batch-size 2048 --ubatch-size 256 \
        --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 \
        --parallel 1 --cont-batching --jinja -n 1024 \
        >"$log" 2>&1 &
    PID=$!

    for _ in $(seq 1 180); do
        if ! kill -0 "$PID" 2>/dev/null; then
            echo "server died during startup" >&2
            tail -120 "$log" >&2
            exit 1
        fi
        if curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
            break
        fi
        sleep 1
    done

    grep -Ei 'adaptive repin:|destination-bound async promotion|device [0-9]+ .*S=|expert tiering on' "$log" || true

    for i in 1 2 3; do
        local out="$WORK/$name-$i.json"
        request "$out"
        python3 - "$name" "$i" "$out" <<'PY'
import json, sys
name, run, path = sys.argv[1:]
d = json.load(open(path))
t = d['timings']
print(f"{name:12s} run={run} PP={t['prompt_per_second']:.2f} TG={t['predicted_per_second']:.2f}")
PY
    done

    kill -INT "$PID"
    wait "$PID" || true
    PID=""

    echo "--- stats ---"
    cat "$stats" 2>/dev/null || true
    echo "--- errors ---"
    grep -Ei 'error|failed|oom|out of memory|nan|assert|cuda.*error|vulkan.*error' "$log" | tail -60 || true
}

cd "$REPO"
run_mode static      0 1
run_mode adapt-sync  1 0
run_mode adapt-async 1 1

python3 - "$WORK" <<'PY'
import json, pathlib, statistics, sys
w = pathlib.Path(sys.argv[1])
print("\n===== TG SUMMARY =====")
for mode in ('static','adapt-sync','adapt-async'):
    xs=[]
    for i in range(1,4):
        xs.append(json.loads((w/f'{mode}-{i}.json').read_text())['timings']['predicted_per_second'])
    print(f"{mode:12s}: " + ' '.join(f'{x:.2f}' for x in xs) + f"  mean={statistics.mean(xs):.2f}")
PY
