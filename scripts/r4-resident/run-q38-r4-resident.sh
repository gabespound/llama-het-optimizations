#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/opt/llm_serve/llama-wackmall-mixed}"
B="${B:-$ROOT/build-desktop-3080-9070xt-dl/bin}"
MODEL="${MODEL:-/home/gabe/models/qwen38-flash-next-hetero/final-resident/Qwen3.8-Flash-Next-RESIDENT-256K-00001-of-00038.gguf}"
PORT="${PORT:-8090}"

# Required for a strict zero-major-fault model backing contract. systemd users
# should set LimitMEMLOCK=infinity instead.
if [[ "$(ulimit -l)" != "unlimited" ]]; then
    echo "ERROR: memlock is $(ulimit -l), not unlimited." >&2
    echo "Run this process from a unit with LimitMEMLOCK=infinity, or raise the shell hard+soft memlock limit." >&2
    exit 2
fi

# Aggregate residency owns backing. Disable the former disk/cache hierarchy.
export LLAMA_EXPERT_RESIDENT=strict
export LLAMA_RESIDENT_MLOCK=1
export LLAMA_RESIDENT_HOST_RESERVE_MB="${LLAMA_RESIDENT_HOST_RESERVE_MB:-7168}"
export LLAMA_RESIDENT_DYNAMIC_MIN_S="${LLAMA_RESIDENT_DYNAMIC_MIN_S:-16}"
export LLAMA_EXPERT_PREAD=0
export LLAMA_EXPERT_RAMPOOL=0
export LLAMA_EXPERT_PREFETCH_GB=0

# IQ2_XXS cannot encode the old zero sentinel. Until explicit-valid-slot R5
# lands, use Q8 execution stores. R4 pins only as many initial slots as needed
# for backing capacity; the rest remain adaptive.
export LLAMA_EXPERT_HOT_TYPE_CUDA_GATE="${LLAMA_EXPERT_HOT_TYPE_CUDA_GATE:-q8_0}"
export LLAMA_EXPERT_HOT_TYPE_CUDA_UP="${LLAMA_EXPERT_HOT_TYPE_CUDA_UP:-q8_0}"
export LLAMA_EXPERT_HOT_TYPE_CUDA_DOWN="${LLAMA_EXPERT_HOT_TYPE_CUDA_DOWN:-q8_0}"
export LLAMA_EXPERT_HOT_TYPE_VULKAN_GATE="${LLAMA_EXPERT_HOT_TYPE_VULKAN_GATE:-q8_0}"
export LLAMA_EXPERT_HOT_TYPE_VULKAN_UP="${LLAMA_EXPERT_HOT_TYPE_VULKAN_UP:-q8_0}"
export LLAMA_EXPERT_HOT_TYPE_VULKAN_DOWN="${LLAMA_EXPERT_HOT_TYPE_VULKAN_DOWN:-q8_0}"

exec "$B/llama-server" \
  --model "$MODEL" \
  --host 127.0.0.1 \
  --port "$PORT" \
  --device Vulkan0,CUDA0 \
  --split-mode layer \
  --tensor-split 16,10 \
  --gpu-layers all \
  --cpu-moe \
  --ctx-size 262144 \
  --parallel 1 \
  --batch-size 4096 \
  --ubatch-size 256 \
  --flash-attn on \
  --cache-type-k q4_0 \
  --cache-type-v q4_0 \
  --cont-batching \
  --cache-prompt \
  --jinja \
  --threads 8 \
  --threads-batch 8
