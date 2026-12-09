#pragma once

// Stable C ABI between ggml-cuda and an optional DeepGEMM runtime adapter.
// The adapter is intentionally out-of-process-build-compatible: llama.cpp does
// not link libtorch/DeepGEMM directly, avoiding ABI and Python runtime coupling.
// All pointers are CUDA device pointers unless explicitly documented.

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GGML_DEEPGEMM_ABI_VERSION 0x00010005u

enum ggml_deepgemm_dtype {
    GGML_DG_DTYPE_F32       = 0,
    GGML_DG_DTYPE_F16       = 1,
    GGML_DG_DTYPE_BF16      = 2,
    GGML_DG_DTYPE_F8_E4M3   = 3,
    GGML_DG_DTYPE_F8_E5M2   = 4,
};

enum ggml_deepgemm_capability {
    GGML_DG_CAP_DENSE_BF16   = 1ull << 0,
    GGML_DG_CAP_DENSE_FP8    = 1ull << 1,
    GGML_DG_CAP_GROUPED_BF16 = 1ull << 2,
    GGML_DG_CAP_GROUPED_FP8  = 1ull << 3,
    GGML_DG_CAP_CUDA_GRAPH   = 1ull << 4,
    GGML_DG_CAP_SM90         = 1ull << 5,
    GGML_DG_CAP_SM100        = 1ull << 6,
    // Adapter can accept F32/BF16 activations for an FP8 weight GEMM and
    // perform the required per-token/per-128K quantization internally.
    GGML_DG_CAP_FP8_INPUT_QUANT = 1ull << 7,
};

enum ggml_deepgemm_flags {
    GGML_DG_FLAG_NONE                  = 0,
    // weight_scale uses [N,ceil(K/128)] and real_weight = fp8 * scale.
    GGML_DG_FLAG_WEIGHT_SCALE_K128     = 1ull << 0,
    // Adapter must quantize the non-FP8 input to the FP8 activation format
    // required by its DeepGEMM kernel, including activation scale generation.
    GGML_DG_FLAG_QUANTIZE_INPUT_FP8    = 1ull << 1,
    // Operation is invoked from a stable, process-global promoted-weight cache.
    GGML_DG_FLAG_PROMOTED_WEIGHT       = 1ull << 2,
};

typedef struct ggml_deepgemm_init_params {
    uint32_t abi_version;
    int32_t  cuda_device;
    int32_t  compute_capability; // e.g. 900, 1000
    int32_t  max_sms;             // 0 = library default
    float    tc_util;             // <=0 = library default
    int32_t  enable_pdl;          // -1 = default, 0/1 explicit
    const char * cache_dir;       // optional JIT cache
} ggml_deepgemm_init_params;


/*
 * Hopper/SM90 native GLM-5.2 FP8 weight layout:
 *
 *   weight       [N,K] or [G,N,K] FP8 E4M3
 *   weight_scale [ceil(N/128),ceil(K/128)]
 *                or [G,ceil(N/128),ceil(K/128)] FP32
 *
 * Real weight = FP8 value * weight_scale for each 128x128 block.
 */
#ifndef GGML_DG_FLAG_WEIGHT_SCALE_128X128
#define GGML_DG_FLAG_WEIGHT_SCALE_128X128 (1ull << 3)
#endif

typedef struct ggml_deepgemm_dense_desc {
    const void * weight; // B: [N,K], row-major
    const void * input;  // A: [M,K], row-major
    void * output;       // D: [M,N], row-major
    const float * weight_scale; // optional FP8 scale [N,ceil(K/128)], real=fp8*scale
    int64_t m, n, k;
    int64_t lda, ldb, ldd; // element strides; 0 => packed
    int32_t weight_dtype;
    int32_t input_dtype;
    int32_t output_dtype;
    void * cuda_stream;
    uint64_t flags;
} ggml_deepgemm_dense_desc;

typedef struct ggml_deepgemm_grouped_desc {
    const void * weights; // [G,N,K]
    const void * input;   // concatenated/sorted [M,K]
    void * output;        // sorted [M,N]
    const float * weight_scales; // optional; K128 or [G,ceil(N/128),ceil(K/128)] with WEIGHT_SCALE_128X128
    // Exactly one routing metadata form is required.  The device-bounds form
    // keeps the masked grouped prefill control plane entirely on CUDA: bounds
    // is the prefix-sum array [G+1] emitted by mm_ids_helper.
    const int32_t * tokens_per_expert_host; // optional host counts, length G
    const int32_t * expert_bounds_device;   // optional CUDA prefix bounds, length G+1
    int32_t max_tokens_per_expert_hint;     // required with device bounds; e.g. ubatch tokens
    int32_t reserved0;
    int64_t groups, m_total, n, k;
    int64_t weight_group_stride; // elements, 0 => N*K
    int32_t weight_dtype;
    int32_t input_dtype;
    int32_t output_dtype;
    void * cuda_stream;
    uint64_t flags;
} ggml_deepgemm_grouped_desc;

typedef struct ggml_deepgemm_api_v1 {
    uint32_t abi_version;
    uint32_t struct_size;
    const char * implementation_name;
    const char * implementation_version;

    int (*init)(const ggml_deepgemm_init_params * params);
    void (*shutdown)(int cuda_device);
    uint64_t (*capabilities)(int cuda_device);
    const char * (*last_error)(void);

    int (*dense)(const ggml_deepgemm_dense_desc * desc);
    int (*grouped)(const ggml_deepgemm_grouped_desc * desc);
} ggml_deepgemm_api_v1;

typedef const ggml_deepgemm_api_v1 * (*ggml_deepgemm_get_api_fn)(uint32_t requested_abi);

#ifdef __cplusplus
}
#endif
