#pragma once

#include "common.cuh"

struct ggml_tensor;

// Process-global promoted-weight cache used by every llama_context/server lane.
// This is intentionally NOT owned by a request, slot, or shared-context group:
// model weights are immutable, so one promoted representation is reusable by
// all physical/shared context pools in the process.
struct ggml_cuda_deepgemm_promoted_weight {
    const void * data  = nullptr;
    const float * scale = nullptr; // DeepGEMM-native FP8: real_weight = fp8 * scale, block 128x128
    ggml_type type = GGML_TYPE_COUNT;
    int64_t n = 0;
    int64_t k = 0;
    int64_t groups = 1;
    int64_t scale_n_blocks = 0;
    int64_t scale_k_blocks = 0;
    size_t bytes = 0;
};

// Returns true only when a persistent promoted representation is ready.
// It is safe to call from multiple server lanes. Promotion is disabled during
// CUDA graph capture and is bounded by GGML_CUDA_DEEPGEMM_PROMOTE_BUDGET_MB.
bool ggml_cuda_deepgemm_promote_weight(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * weight,
        int64_t runtime_m,
        ggml_cuda_deepgemm_promoted_weight * out);


// Bounded per-stream prefill representation for one contiguous expert tile.
// Only [group_base, group_base + group_count) is materialized and the output
// group index is local to that tile.  expert_bounds_device is the full-model
// CUDA prefix array [G+1]; groups with a zero route count are skipped entirely.
//
// The Hopper path converts GGML Q/IQ storage directly to raw E4M3 + separate
// 128x128 FP32 scales.  It does not allocate a BF16/FP32 dequantized weight
// matrix, so peak transient HBM is approximately one FP8 tile plus scales.
bool ggml_cuda_deepgemm_promote_weight_transient_tile(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * weight,
        int32_t group_base,
        int32_t group_count,
        const int32_t * expert_bounds_device,
        ggml_cuda_deepgemm_promoted_weight * out);

// Compatibility helper: materialize all groups as one tile.  Production MoE
// prefill uses the tiled entry point above.
bool ggml_cuda_deepgemm_promote_weight_transient(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * weight,
        ggml_cuda_deepgemm_promoted_weight * out);

// Diagnostic counters. Pointers may be null.
void ggml_cuda_deepgemm_promotion_stats(
        uint64_t * hits,
        uint64_t * misses,
        uint64_t * promotions,
        uint64_t * rejected,
        uint64_t * bytes);
