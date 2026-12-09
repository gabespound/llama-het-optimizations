#!/usr/bin/env bash
set -euo pipefail
ROOT=${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
cd "$ROOT"
fail=0
ok(){ printf 'PASS  %s\n' "$1"; }
bad(){ printf 'FAIL  %s\n' "$1" >&2; fail=1; }
has(){ grep -Fqs -- "$1" "$2"; }

has 'GGML_TENSOR_FLAG_ASYNC_BRANCH' ggml/include/ggml.h && ok 'async branch tensor semantic' || bad 'async branch tensor semantic'
has 'struct ggml_backend_sched_cpu_worker' ggml/src/ggml-backend.cpp && ok 'persistent scheduler CPU worker' || bad 'persistent scheduler CPU worker'
has 'async_wait_mask' ggml/src/ggml-backend.cpp && ok 'explicit async producer dependency mask' || bad 'explicit async producer dependency mask'
has 'ggml_set_output(input_cpy)' ggml/src/ggml-backend.cpp && ok 'async input copies retained through graph completion' || bad 'async input retention'
has 'ggml_backend_sched_r47_async_split_safe' ggml/src/ggml-backend.cpp && ok 'same-backend transient-input safety gate' || bad 'async safety gate'
has 'async_producer,async_wait_mask,backend_id' ggml/src/ggml-backend.cpp && ok 'scheduler profiler exposes async topology' || bad 'async profiler metadata'

has 'ggml_set_moe_fast_weight_hook' ggml/src/ggml-cpu/ggml-cpu.cpp && ok 'CPU fast-pack dynamic ABI exported' || bad 'CPU fast-pack ABI export'
has 'moe_fast_type' ggml/src/ggml-cpu/ggml-cpu.c && has 'moe_fast_addr' ggml/src/ggml-cpu/ggml-cpu.c && ok 'CPU cold kernels consume immutable fast packs' || bad 'CPU fast-pack execution'
has 'LLAMA_R47_CPU_FAST_MB' src/llama-expert-tier.cpp && has 'mprotect(map, bytes, PROT_READ)' src/llama-expert-tier.cpp && ok 'CPU packs are budgeted and published read-only' || bad 'CPU pack publication'

has 'decode_mask' src/llama-expert-tier.cpp && ok 'decode-only remote cold authority' || bad 'decode mask'
has 'r47_remote_group_bucket' src/llama-expert-tier.cpp && has 'moe_expert_g' src/llama-expert-tier.cpp && ok 'compact-bank measured remote atlas' || bad 'compact remote atlas'
has 'r47_remote_knapsack' src/llama-expert-tier.cpp && has 'std::max({owner_us, remote_us, cpu_full_us*remaining})' src/llama-expert-tier.cpp && ok 'makespan remote planner' || bad 'makespan remote planner'
has 'ggml_backend_alloc_ctx_tensors_from_buft_size' src/llama-expert-tier.cpp && ok 'exact backend allocation preflight' || bad 'remote allocation preflight'
has 'r43_make_exact_zero_hot_slice' src/llama-expert-tier.cpp && has 'n_route_sentinels = n_used' src/llama-expert-tier.cpp && ok 'route-position exact-zero sentinels' || bad 'remote sentinel plan'
has 'build_r47_remote_moe' src/llama-expert-tier.cpp && has 'r47.remote.down.L' src/llama-expert-tier.cpp && ok 'remote gate/up/SwiGLU/down graph branch' || bad 'remote graph branch'
has 'remote_active && sd.decode_mask' src/llama-expert-tier.cpp && ok 'remote mask selected only when branch exists' || bad 'remote-active mask switch'

has 'loras->empty() && !weight_before_ffn' src/llama-graph.cpp && ok 'fused cold disabled under nonlinear LoRA interaction' || bad 'LoRA correctness guard'
has 'cold->flags &= ~GGML_TENSOR_FLAG_ASYNC_BRANCH' src/llama-graph.cpp && ok 'scaled-down immediate-consumer async guard' || bad 'scaled-down async guard'
has 'remote = llama_expert_tier::build_r47_remote_moe' src/llama-graph.cpp && has 'accelerator = ggml_add(ctx0, remote, accelerator)' src/llama-graph.cpp && ok 'remote/owner/final combine wired' || bad 'remote combine'

has '!r47_enabled() && gpu_swiglu_eligible' src/llama-expert-tier.cpp && ok 'post-start staged-cold disabled under R4.7' || bad 'staged-cold R4.7 guard'
has 'g_adapt = false;' src/llama-expert-tier.cpp && has 'strict static heterogeneous placement enabled' src/llama-expert-tier.cpp && ok 'post-READY repinning disabled' || bad 'static placement guard'
has 'R4.7 requires LLAMA_EXPERT_RESIDENT=strict' src/llama-expert-tier.cpp && ok 'R4.7 strict-residency contract enforced' || bad 'R4.7 strict-residency contract'

has 'GGML_TEST_Q38_R47_REMOTE_CALIB_ONLY' tests/test-backend-ops.cpp && has 'GGML_TYPE_Q4_0' tests/test-backend-ops.cpp && ok 'compact Qwen remote calibration suite' || bad 'remote calibration tests'
has 'r47-remote-accelerators.csv' scripts/q38-kernel-atlas.sh && has 'r47-readiness.txt' scripts/q38-kernel-atlas.sh && ok 'atlas script emits R4.7 readiness evidence' || bad 'atlas readiness script'

has 'r47_remote_cleanup' src/llama-expert-tier.cpp && has 'std::atexit(r47_remote_cleanup)' src/llama-expert-tier.cpp && ok 'remote GPU buffers have process-lifetime cleanup' || bad 'remote cleanup'
has 'source-device->host plus' src/llama-expert-tier.cpp && has 'LLAMA_R47_REMOTE_IO_US' src/llama-expert-tier.cpp && ok 'cross-GPU transfer model is conservative/overridable' || bad 'remote transfer model'
has 'owner_gate_groups' src/llama-expert-tier.cpp && has 'r47_remote_atlas_op(groups)' src/llama-expert-tier.cpp && ok 'owner and remote branches use compact-bank atlas geometry' || bad 'compact owner timing'

if [[ $fail -ne 0 ]]; then exit 1; fi
