// HIP/ROCm link-complete stubs for the fork's NVIDIA-only DeepGEMM path.
//
// ggml-hip deliberately compiles most of ggml-cuda through HIP.  DeepGEMM is
// different: the bridge and promotion cache target NVIDIA CUDA/Hopper and may
// dlopen a CUDA plugin.  Compiling those translation units as HIP is both
// unsupported and semantically wrong.  These symbols make every shared call
// site fail closed into the ordinary HIP matmul/MMQ path.

#include "../ggml-cuda/deepgemm-bridge.h"
#include "../ggml-cuda/deepgemm-promote.h"

#include <cstdint>

struct ggml_tensor;

bool ggml_cuda_deepgemm_compiled() {
    return false;
}

bool ggml_cuda_deepgemm_available(int device) {
    (void) device;
    return false;
}

bool ggml_cuda_deepgemm_available_explicit(int device) {
    (void) device;
    return false;
}

const char * ggml_cuda_deepgemm_status() {
    return "unavailable on HIP/ROCm: DeepGEMM bridge is NVIDIA CUDA-only";
}

bool ggml_cuda_deepgemm_dense(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * weight,
        const ggml_tensor * input,
        ggml_tensor * output) {
    (void) ctx;
    (void) weight;
    (void) input;
    (void) output;
    return false;
}

bool ggml_cuda_deepgemm_dense_explicit(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * weight,
        const ggml_tensor * input,
        ggml_tensor * output) {
    (void) ctx;
    (void) weight;
    (void) input;
    (void) output;
    return false;
}

bool ggml_cuda_deepgemm_grouped_sorted(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * weights,
        const void * sorted_input,
        ggml_type sorted_input_type,
        void * sorted_output,
        ggml_type sorted_output_type,
        const int32_t * tokens_per_expert_host,
        const int32_t * expert_bounds_device,
        int32_t max_tokens_per_expert_hint,
        int64_t groups,
        int64_t m_total,
        int64_t n,
        int64_t k,
        cudaStream_t stream) {
    (void) ctx;
    (void) weights;
    (void) sorted_input;
    (void) sorted_input_type;
    (void) sorted_output;
    (void) sorted_output_type;
    (void) tokens_per_expert_host;
    (void) expert_bounds_device;
    (void) max_tokens_per_expert_hint;
    (void) groups;
    (void) m_total;
    (void) n;
    (void) k;
    (void) stream;
    return false;
}

bool ggml_cuda_deepgemm_grouped_sorted_explicit(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * weights,
        const void * sorted_input,
        ggml_type sorted_input_type,
        void * sorted_output,
        ggml_type sorted_output_type,
        const int32_t * tokens_per_expert_host,
        const int32_t * expert_bounds_device,
        int32_t max_tokens_per_expert_hint,
        int64_t groups,
        int64_t m_total,
        int64_t n,
        int64_t k,
        cudaStream_t stream) {
    (void) ctx;
    (void) weights;
    (void) sorted_input;
    (void) sorted_input_type;
    (void) sorted_output;
    (void) sorted_output_type;
    (void) tokens_per_expert_host;
    (void) expert_bounds_device;
    (void) max_tokens_per_expert_hint;
    (void) groups;
    (void) m_total;
    (void) n;
    (void) k;
    (void) stream;
    return false;
}

bool ggml_cuda_deepgemm_promote_weight(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * weight,
        int64_t runtime_m,
        ggml_cuda_deepgemm_promoted_weight * out) {
    (void) ctx;
    (void) weight;
    (void) runtime_m;
    if (out) {
        *out = {};
    }
    return false;
}

bool ggml_cuda_deepgemm_promote_weight_transient_tile(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * weight,
        int32_t group_base,
        int32_t group_count,
        const int32_t * expert_bounds_device,
        ggml_cuda_deepgemm_promoted_weight * out) {
    (void) ctx;
    (void) weight;
    (void) group_base;
    (void) group_count;
    (void) expert_bounds_device;
    if (out) {
        *out = {};
    }
    return false;
}

bool ggml_cuda_deepgemm_promote_weight_transient(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * weight,
        ggml_cuda_deepgemm_promoted_weight * out) {
    (void) ctx;
    (void) weight;
    if (out) {
        *out = {};
    }
    return false;
}

// Internal diagnostic/oracle symbol currently forward-declared by ggml-cuda.cu.
bool ggml_cuda_deepgemm_promote_weight_transient_bf16_oracle(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * weight,
        ggml_cuda_deepgemm_promoted_weight * out) {
    (void) ctx;
    (void) weight;
    if (out) {
        *out = {};
    }
    return false;
}

void ggml_cuda_deepgemm_promotion_stats(
        uint64_t * hits,
        uint64_t * misses,
        uint64_t * promotions,
        uint64_t * rejected,
        uint64_t * bytes) {
    if (hits)       *hits       = 0;
    if (misses)     *misses     = 0;
    if (promotions) *promotions = 0;
    if (rejected)   *rejected   = 0;
    if (bytes)      *bytes      = 0;
}
