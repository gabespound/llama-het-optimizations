#pragma once
#include "common.cuh"
#include "deepgemm-plugin.h"

struct ggml_tensor;

bool ggml_cuda_deepgemm_compiled();
bool ggml_cuda_deepgemm_available(int device);
bool ggml_cuda_deepgemm_available_explicit(int device);
const char * ggml_cuda_deepgemm_status();

// Returns true iff the operation was executed by DeepGEMM. False means caller
// must use the ordinary ggml CUDA path. Never aborts solely because the plugin
// is absent or rejects a shape.
bool ggml_cuda_deepgemm_dense(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * weight,
        const ggml_tensor * input,
        ggml_tensor * output);

// Explicit H200 operation: bypasses only the global generic-GEMM policy while
// retaining every device/capability/shape/promotion/adapter safety check.
bool ggml_cuda_deepgemm_dense_explicit(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * weight,
        const ggml_tensor * input,
        ggml_tensor * output);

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
        cudaStream_t stream);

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
        cudaStream_t stream);
