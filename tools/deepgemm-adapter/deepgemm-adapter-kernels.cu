#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cmath>

namespace {

__global__ void bounds_to_counts_kernel(const int32_t * bounds, int32_t * counts, int groups) {
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g < groups) counts[g] = bounds[g + 1] - bounds[g];
}

__device__ __forceinline__ float load_input(const void * p, int dtype, int64_t i) {
    if (dtype == 0) return ((const float *) p)[i];          // GGML_DG_DTYPE_F32
    return __bfloat162float(((const __nv_bfloat16 *) p)[i]); // GGML_DG_DTYPE_BF16
}

__global__ void pack_bf16_kernel(
        const void * __restrict__ input,
        __nv_bfloat16 * __restrict__ out,
        const int32_t * __restrict__ counts,
        const int32_t * __restrict__ offsets,
        int dtype, int groups, int max_m, int k) {
    const int g = blockIdx.z;
    const int row = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= groups || row >= max_m || col >= k) return;
    const int64_t di = ((int64_t) g * max_m + row) * k + col;
    if (row >= counts[g]) {
        out[di] = __float2bfloat16(0.0f);
        return;
    }
    const int64_t si = ((int64_t) offsets[g] + row) * k + col;
    out[di] = __float2bfloat16(load_input(input, dtype, si));
}

__global__ void quant_e4m3_k128_kernel(
        const void * __restrict__ input,
        uint8_t * __restrict__ out,
        float * __restrict__ sf,
        const int32_t * __restrict__ counts,
        const int32_t * __restrict__ offsets,
        int dtype, int groups, int max_m, int k, int sf_k, int sf_m_aligned) {
    const int64_t tile = blockIdx.x;
    const int64_t tiles_per_group = (int64_t) max_m * sf_k;
    const int g = (int) (tile / tiles_per_group);
    if (g >= groups) return;
    const int64_t rem = tile - (int64_t) g * tiles_per_group;
    const int row = (int) (rem / sf_k);
    const int kb = (int) (rem - (int64_t) row * sf_k);

    const bool active = row < counts[g];
    const int col0 = kb * 128;
    float amax = 0.0f;
    if (active) {
        const int64_t src0 = ((int64_t) offsets[g] + row) * k + col0;
        for (int c = threadIdx.x; c < 128; c += blockDim.x) {
            if (col0 + c < k) amax = fmaxf(amax, fabsf(load_input(input, dtype, src0 + c)));
        }
    }
    for (int d = 16; d > 0; d >>= 1) amax = fmaxf(amax, __shfl_down_sync(0xffffffffu, amax, d));
    __shared__ float warp_max[8];
    if ((threadIdx.x & 31) == 0) warp_max[threadIdx.x >> 5] = amax;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = threadIdx.x < 8 ? warp_max[threadIdx.x] : 0.0f;
        for (int d = 16; d > 0; d >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, d));
        if (threadIdx.x == 0) {
            // SFA is created directly in DeepGEMM's SM90 TMA-aligned MN-major
            // layout: [G,M,K/128], strides [aligned_M*sf_k,1,aligned_M].
            sf[(int64_t) g * sf_m_aligned * sf_k + row + (int64_t) kb * sf_m_aligned] =
                active && v > 0.0f ? v / 448.0f : 1.0f;
        }
    }
    __syncthreads();
    const float scale = sf[(int64_t) g * sf_m_aligned * sf_k + row + (int64_t) kb * sf_m_aligned];
    const float inv = 1.0f / scale;
    const int64_t dst0 = ((int64_t) g * max_m + row) * k + col0;
    const int64_t src0 = ((int64_t) offsets[g] + row) * k + col0;
    for (int c = threadIdx.x; c < 128; c += blockDim.x) {
        if (col0 + c >= k) continue;
        if (!active) {
            out[dst0 + c] = 0;
        } else {
            float v = fminf(448.0f, fmaxf(-448.0f, load_input(input, dtype, src0 + c) * inv));
            out[dst0 + c] = __nv_fp8_e4m3(v).__x;
        }
    }
}

__global__ void unpack_bf16_kernel(
        const __nv_bfloat16 * __restrict__ input,
        void * __restrict__ output,
        const int32_t * __restrict__ counts,
        const int32_t * __restrict__ offsets,
        int out_dtype, int groups, int max_m, int n) {
    const int g = blockIdx.z;
    const int row = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= groups || row >= counts[g] || col >= n) return;
    const float v = __bfloat162float(input[((int64_t) g * max_m + row) * n + col]);
    const int64_t oi = ((int64_t) offsets[g] + row) * n + col;
    if (out_dtype == 0) ((float *) output)[oi] = v;
    else (( __nv_bfloat16 *) output)[oi] = __float2bfloat16(v);
}

} // namespace


extern "C" int ggml_dg_bounds_to_counts(
        const int32_t * bounds, int32_t * counts, int groups, cudaStream_t stream) {
    if (!bounds || !counts || groups <= 0) return -1;
    bounds_to_counts_kernel<<<(groups + 255) / 256, 256, 0, stream>>>(bounds, counts, groups);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

extern "C" int ggml_dg_pack_bf16_masked(
        const void * input, void * out, const int32_t * counts, const int32_t * offsets,
        int input_dtype, int groups, int max_m, int k, cudaStream_t stream) {
    if (!input || !out || !counts || !offsets || groups <= 0 || max_m <= 0 || k <= 0) return -1;
    dim3 block(256, 1, 1);
    dim3 grid((unsigned) ((k + 255) / 256), (unsigned) max_m, (unsigned) groups);
    pack_bf16_kernel<<<grid, block, 0, stream>>>(input, (__nv_bfloat16 *) out, counts, offsets,
            input_dtype, groups, max_m, k);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

extern "C" int ggml_dg_quant_e4m3_masked(
        const void * input, void * out, float * sf, const int32_t * counts, const int32_t * offsets,
        int input_dtype, int groups, int max_m, int k, int sf_m_aligned, cudaStream_t stream) {
    if (!input || !out || !sf || !counts || !offsets || groups <= 0 || max_m <= 0 || k <= 0 || (k % 128)) return -1;
    const int sf_k = k / 128;
    const int64_t tiles = (int64_t) groups * max_m * sf_k;
    quant_e4m3_k128_kernel<<<(unsigned) tiles, 256, 0, stream>>>(input, (uint8_t *) out, sf,
            counts, offsets, input_dtype, groups, max_m, k, sf_k, sf_m_aligned);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

extern "C" int ggml_dg_unpack_bf16_masked(
        const void * input, void * output, const int32_t * counts, const int32_t * offsets,
        int output_dtype, int groups, int max_m, int n, cudaStream_t stream) {
    if (!input || !output || !counts || !offsets || groups <= 0 || max_m <= 0 || n <= 0) return -1;
    dim3 block(256, 1, 1);
    dim3 grid((unsigned) ((n + 255) / 256), (unsigned) max_m, (unsigned) groups);
    unpack_bf16_kernel<<<grid, block, 0, stream>>>((const __nv_bfloat16 *) input, output,
            counts, offsets, output_dtype, groups, max_m, n);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}
