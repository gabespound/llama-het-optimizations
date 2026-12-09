#pragma once

#include "ggml.h"
#include "llama.h"

#include <cstdint>
#include <vector>

struct llama_model;

// expert hot-tiering: pins the most-used routed experts of each MoE layer in
// GPU memory; the remaining (cold) experts are computed on the CPU.
//
// enabled via env:
//   LLAMA_EXPERT_HOT   - path to heat csv with header "layer,expert,count"
//                        (seed; optional if LLAMA_EXPERT_ADAPT=1)
//   LLAMA_EXPERT_S     - hot slots per layer (default 16)
//   LLAMA_EXPERT_TMAX  - max n_tokens for the hot/cold path (default 16)
//   LLAMA_EXPERT_STATS - dump cold-hit stats at exit ("1" = stderr, else path)
//   LLAMA_EXPERT_ADAPT - 1: online repin of hot slots (decay + hysteresis)
//   LLAMA_EXPERT_USAGE - dump learned hot set at exit (heat csv format)
//   LLAMA_EXPERT_VRAM_RESERVE_MB[_N] - default/per-device-tier VRAM safety reserve in MiB

// Include stager interface at global scope so its std headers don't pollute llama_expert_tier namespace.
#include "llama-expert-stager.h"

namespace llama_expert_tier {

// call once after the model tensors are loaded; no-op unless expert tiering is enabled
void init(const llama_model & model);

// Strict aggregate-residency mode changes both graph topology and the backing
// location of FULL_RESIDENT model tensors after llama_context's constructor has
// performed its first scheduler reserve. When true, rebuild the reserve graph
// once against the final tensor topology/location before serving requests.
bool needs_post_init_sched_reserve();

// Strict R4.3 does not publish READY after reserve alone. The context calls
// note_completed_eval() only after synchronizing a successful decode. READY is
// sealed after at least one multi-token PP and one one-token TG evaluation.
bool runtime_residency_needs_execution_evidence();
void note_completed_eval(const llama_model & model, int32_t n_tokens);

// H200 GLM-5.2 production engine. Graph eligibility is intentionally independent
// of whether tier buffers are already materialized: llama_context reserves its
// graphs before init(), while the CUDA runtime registry is populated afterwards.
bool h200_engine_enabled();
bool h200_moe_graph_enabled(bool semantically_eligible, int layer_id);
ggml_tensor * build_h200_moe_routed(ggml_context * ctx, ggml_tensor * x,
        ggml_tensor * ids, int layer_id, int64_t n_out);

// Graph-stable single-copy DeepGEMM dense path. Eligible F8 matrices remain
// host/mmap-backed and are materialized exactly once into DG-native SM90 HBM.
bool h200_dense_dg_graph_enabled(const ggml_tensor * w);
ggml_tensor * build_h200_dense_dg(ggml_context * ctx, ggml_tensor * w, ggml_tensor * x);

// drop-in replacement for ggml_mul_mat_id on MoE expert weights:
// hot part on the GPU via the pinned store, cold part on the CPU via
// ggml_mul_mat_id_cold; falls back to plain ggml_mul_mat_id when the weight
// has no store or the batch is larger than LLAMA_EXPERT_TMAX
ggml_tensor * build_mul_mat_id(ggml_context * ctx, ggml_tensor * w, ggml_tensor * x, ggml_tensor * ids);

// consume accumulated expert selection counts, update scores and
// (LLAMA_EXPERT_ADAPT) repin hot slots; call after each ubatch compute
void update();

// Record synchronized end-to-end graph time for Generation-1 cost telemetry.
// The kernel atlas remains authoritative for exact per-kernel rows; this graph
// timing supplies online phase/CPU-cold calibration and regression telemetry.
void record_graph_timing(int n_tokens, uint64_t total_us);

// total bytes of routed-expert weight tensors (for dense-fit estimates)
LLAMA_API size_t expert_weight_bytes(const llama_model & model);

// fused cold-expert path for one MoE layer, two calls per layer:
// begin (before the expert matmuls): validates the layer and makes
//   build_mul_mat_id return hot-only results.
//   eligible must be false unless the layer uses separate gate/up tensors,
//   plain silu swiglu, and no expert biases/scales.
// end (after the down matmul, late in node order so the CPU cold op overlaps
//   GPU hot work): returns the cold contribution [embd, n_used, n_tokens]
//   (add it to the down result) or nullptr. x must be the layer input
//   captured before the matmuls.
bool begin_moe_cold(bool eligible, bool gpu_swiglu_eligible,
        ggml_tensor * gate_w, ggml_tensor * up_w, ggml_tensor * down_w,
        ggml_tensor * ids);

// R4.7 decode-only foreign-GPU base-weight contribution. Returns nullptr
// unless a static remote bank exists and ordinary SwiGLU semantics are used.
ggml_tensor * build_r47_remote_moe(ggml_context * ctx,
        ggml_tensor * gate_w, ggml_tensor * up_w, ggml_tensor * down_w,
        ggml_tensor * x, ggml_tensor * ids);

ggml_tensor * end_moe_cold(ggml_context * ctx,
        ggml_tensor * gate_w, ggml_tensor * up_w, ggml_tensor * down_w,
        ggml_tensor * x, ggml_tensor * ids, bool remote_active);

// count-only path for batches larger than LLAMA_EXPERT_TMAX (prompt
// harvesting): returns a scalar f32 tensor (add it to the layer output to
// keep the op in the graph) or nullptr
ggml_tensor * build_moe_count(ggml_context * ctx, ggml_tensor * down_w, ggml_tensor * ids);

// ============================================================================
// llama_expert_stager integration
// ============================================================================
//
// Expert staging uses the C-style interface from llama-expert-stager.h.
// This provides double-buffered async transfers for GPU backends (CUDA/Vulkan).
// See llama-expert-stager.h for the full interface documentation.
// (Header included at global scope above to avoid namespace pollution.)

// ========================================================================
// Runtime state machine for prefill/decode memory reprioritization (PHASE 7)
// ========================================================================

enum llama_runtime_state {
    LLAMA_RUNTIME_IDLE,
    LLAMA_RUNTIME_PREFILL,
    LLAMA_RUNTIME_TRANSITION,
    LLAMA_RUNTIME_DECODE,
};

struct llama_runtime_memory_profile {
    // Per-device budgets (in bytes, 0 = use default/auto)
    size_t expert_cache_budget_per_device;
    size_t graph_scratch_budget_per_device;
    size_t kv_budget;
    size_t staging_budget;
    // CPU MoE policy: 0 = off, >0 = number of CPU-MoE layers
    int cpu_moe_count;
    // Batch parameters
    int batch;
    int ubatch;
    int threads;
    int threads_batch;

    llama_runtime_memory_profile()
        : expert_cache_budget_per_device(0), graph_scratch_budget_per_device(0),
          kv_budget(0), staging_budget(0), cpu_moe_count(0),
          batch(0), ubatch(0), threads(0), threads_batch(0) {}
};

// Set the runtime state. Used to trigger memory reprioritization.
void llama_expert_tier_set_runtime_state(llama_runtime_state state);

// Get the current runtime state.
llama_runtime_state llama_expert_tier_get_runtime_state();

// Set the prefill memory profile. Called before starting a large prefill.
void llama_expert_tier_set_prefill_profile(const llama_runtime_memory_profile & profile);

// Set the decode memory profile. Called before transitioning to decode.
void llama_expert_tier_set_decode_profile(const llama_runtime_memory_profile & profile);

// Get the current prefill profile.
llama_runtime_memory_profile llama_expert_tier_get_prefill_profile();

// Get the current decode profile.
llama_runtime_memory_profile llama_expert_tier_get_decode_profile();

// Transition from prefill to decode with in-place reprioritization.
// Returns true if successful, false if full reload is required.
bool llama_expert_tier_transition_prefill_to_decode();

// Force a full runtime reload with the decode profile.
void llama_expert_tier_force_reload_decode();

// Snapshot exact runtime-only expert routing counters by phase.  These
// counters exclude historical sidecar seed counts and are intended for
// low-frequency tracing/profiling.  The snapshot is aggregate per layer; it
// does not expose per-token routing identities.
struct llama_expert_phase_counts {
    int layer = -1;
    std::vector<uint64_t> prefill;
    std::vector<uint64_t> decode;
};

void llama_expert_tier_snapshot_phase_counts(std::vector<llama_expert_phase_counts> & out);

// Dump runtime state and profile information to stderr.
void llama_expert_tier_dump_runtime_state();

}
