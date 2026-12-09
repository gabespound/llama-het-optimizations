#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_tensor;

#define GGML_CUDA_EXPERT_COLD_ABI_VERSION 0x00010000u
#define GGML_CUDA_H200_MOE_ABI_VERSION    0x00020000u

typedef struct ggml_cuda_expert_cold_desc_v1 {
    uint32_t abi_version;
    int32_t  cuda_device;
    const struct ggml_tensor * gate;
    const struct ggml_tensor * up;
    const struct ggml_tensor * down;
    const int64_t * ptrs_gate_host;
    const int64_t * ptrs_up_host;
    const int64_t * ptrs_down_host;
    const int32_t * cold_mask_host;
    int32_t * counts_host;
} ggml_cuda_expert_cold_desc_v1;

// v2 is a graph-stable logical-layer registry. The graph only embeds layer_id.
// Materialization may happen after the context/scheduler has already reserved its
// graphs, because all dynamic residency pointers live behind this descriptor.
typedef struct ggml_cuda_h200_moe_desc_v2 {
    uint32_t abi_version;
    int32_t  cuda_device;
    int32_t  layer_id;
    int32_t  n_expert_used;

    // canonical compressed host/file backing
    const struct ggml_tensor * gate;
    const struct ggml_tensor * up;
    const struct ggml_tensor * down;
    const int64_t * ptrs_gate_host;
    const int64_t * ptrs_up_host;
    const int64_t * ptrs_down_host;

    // optional resident compressed banks. All three use the same logical slot
    // mapping. lut_host is updated atomically by the residency policy; lut_device
    // is the graph/backend copy consumed by CUDA kernels.
    const struct ggml_tensor * gate_hot;
    const struct ggml_tensor * up_hot;
    const struct ggml_tensor * down_hot;
    const struct ggml_tensor * lut_device;
    const int32_t * lut_host;
    const int32_t * cold_mask_host;
    int32_t sentinel;
    int32_t n_hot_slots;

    // routing/adaptation statistics (host lifetime == model lifetime)
    int32_t * counts_host; // [n_expert + 1]

    // Optional mapped/pinned medium-tier addresses. Each array has n_expert
    // entries and contains a CUDA-accessible UVA address or zero.
    const uint64_t * mapped_gate_device;
    const uint64_t * mapped_up_device;
    const uint64_t * mapped_down_device;

    // Planner knobs copied at registration; environment may override them.
    int32_t prefill_dg_min_m;
    int32_t prefill_tile_experts;
    int32_t decode_native_max_tokens;
    int32_t flags;
} ggml_cuda_h200_moe_desc_v2;

enum {
    GGML_CUDA_H200_MOE_F_SWIGLU          = 1 << 0,
    GGML_CUDA_H200_MOE_F_ALLOW_DG        = 1 << 1,
    GGML_CUDA_H200_MOE_F_ALLOW_MAPPED    = 1 << 2,
    GGML_CUDA_H200_MOE_F_STRICT_GPU      = 1 << 3,
};

typedef int64_t (*ggml_cuda_expert_cold_register_v1_fn)(const ggml_cuda_expert_cold_desc_v1 * desc);
typedef int     (*ggml_cuda_expert_cold_available_v1_fn)(int cuda_device);

typedef int (*ggml_cuda_h200_moe_register_v2_fn)(const ggml_cuda_h200_moe_desc_v2 * desc);
typedef int (*ggml_cuda_h200_moe_available_v2_fn)(int cuda_device);

#ifdef __cplusplus
}
#endif
