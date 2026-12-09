#include <filesystem>
#include <cstdlib>
#include <cstdint>
#include <climits>
#include <optional>
#include <tuple>
#include <vector>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include "deepgemm-plugin.h"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <torch/torch.h>

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <mutex>
#include <memory>
#include <string>
#include <unordered_map>

#include "/opt/DeepGEMM/csrc/apis/gemm.hpp"
#include "jit/compiler.hpp"
#include "jit/kernel_runtime.hpp"
#include "jit/include_parser.hpp"

namespace {

thread_local std::string g_error;

extern "C" int ggml_dg_bounds_to_counts(const int32_t *, int32_t *, int, cudaStream_t);
extern "C" int ggml_dg_pack_bf16_masked(
        const void *, void *, const int32_t *, const int32_t *, int, int, int, int, cudaStream_t);
extern "C" int ggml_dg_quant_e4m3_masked(
        const void *, void *, float *, const int32_t *, const int32_t *, int, int, int, int, int, cudaStream_t);
extern "C" int ggml_dg_unpack_bf16_masked(
        const void *, void *, const int32_t *, const int32_t *, int, int, int, int, cudaStream_t);

struct grouped_workspace {
    std::mutex mu;
    int32_t * counts = nullptr;
    int32_t * offsets = nullptr;
    size_t meta_cap = 0;
    void * a_bf16 = nullptr;
    size_t a_bf16_cap = 0;
    void * a_fp8 = nullptr;
    size_t a_fp8_cap = 0;
    float * a_sf = nullptr;
    size_t a_sf_cap = 0;
    void * d_bf16 = nullptr;
    size_t d_bf16_cap = 0;
    std::vector<int32_t> offsets_host;
    int32_t dense_count = 0;
    int32_t dense_offset = 0;
};

std::mutex g_grouped_ws_mu;
std::unordered_map<uintptr_t, std::unique_ptr<grouped_workspace>> g_grouped_ws;

static grouped_workspace & grouped_ws_for(cudaStream_t stream) {
    std::lock_guard<std::mutex> lock(g_grouped_ws_mu);
    const uintptr_t key = reinterpret_cast<uintptr_t>(stream);
    auto & p = g_grouped_ws[key];
    if (!p) p = std::make_unique<grouped_workspace>();
    return *p;
}

static void ensure_cuda(void ** p, size_t * cap, size_t need) {
    if (need <= *cap) return;
    if (*p) cudaFree(*p);
    if (cudaMalloc(p, need) != cudaSuccess) throw std::runtime_error("DeepGEMM workspace cudaMalloc failed");
    *cap = need;
}

static void free_grouped_workspaces() {
    std::lock_guard<std::mutex> lock(g_grouped_ws_mu);
    for (auto & kv : g_grouped_ws) {
        auto & w = *kv.second;
        if (w.counts) cudaFree(w.counts);
        if (w.offsets) cudaFree(w.offsets);
        if (w.a_bf16) cudaFree(w.a_bf16);
        if (w.a_fp8) cudaFree(w.a_fp8);
        if (w.a_sf) cudaFree(w.a_sf);
        if (w.d_bf16) cudaFree(w.d_bf16);
    }
    g_grouped_ws.clear();
}

std::mutex g_mu;
bool g_initialized = false;
int g_device = -1;

void set_error(const std::string & s) {
    g_error = s;
}

at::ScalarType to_torch_dtype(int32_t dtype) {
    switch (dtype) {
        case GGML_DG_DTYPE_F32:
            return at::kFloat;
        case GGML_DG_DTYPE_F16:
            return at::kHalf;
        case GGML_DG_DTYPE_BF16:
            return at::kBFloat16;
        case GGML_DG_DTYPE_F8_E4M3:
            return at::kFloat8_e4m3fn;
        default:
            throw std::runtime_error("unsupported DeepGEMM dtype");
    }
}

torch::Tensor cuda_view_2d(
        const void * ptr,
        int64_t rows,
        int64_t cols,
        at::ScalarType dtype,
        int device) {

    auto opts = torch::TensorOptions()
        .device(torch::kCUDA, device)
        .dtype(dtype);

    return torch::from_blob(
        const_cast<void *>(ptr),
        {rows, cols},
        [](void *) {},
        opts);
}

int adapter_init(const ggml_deepgemm_init_params * p) {
    try {
        if (!p) {
            set_error("null init params");
            return -1;
        }

        if (p->abi_version != GGML_DEEPGEMM_ABI_VERSION) {
            set_error("DeepGEMM ABI version mismatch");
            return -1;
        }

        std::lock_guard<std::mutex> lock(g_mu);

        cudaSetDevice(p->cuda_device);

        /*
         * DeepGEMM Python normally performs this initialization through
         * deep_gemm._C.init().  This adapter calls the native GEMM APIs
         * directly, so we must initialize the JIT runtime ourselves.
         *
         * library_root/include must contain:
         *   deep_gemm/impls/smxx_layout.cuh
         */
        std::string dg_library_root;

        if (const char * env_root =
                std::getenv("GGML_DEEPGEMM_LIBRARY_ROOT");
            env_root && *env_root) {
            dg_library_root = env_root;
        }

        if (dg_library_root.empty()) {
            const char * candidates[] = {
                "/opt/DeepGEMM/deep_gemm",
                "/root/miniforge3/envs/sglang-h200/lib/python3.12/site-packages/deep_gemm",
            };

            for (const char * candidate : candidates) {
                const std::filesystem::path marker =
                    std::filesystem::path(candidate) /
                    "include/deep_gemm/impls/smxx_layout.cuh";

                if (std::filesystem::exists(marker)) {
                    dg_library_root = candidate;
                    break;
                }
            }
        }

        if (dg_library_root.empty()) {
            set_error(
                "could not locate DeepGEMM library root containing "
                "include/deep_gemm/impls/smxx_layout.cuh");
            return -1;
        }

        std::string cuda_home;

        if (const char * e = std::getenv("CUDA_HOME");
            e && *e) {
            cuda_home = e;
        } else if (const char * e = std::getenv("CUDA_PATH");
                   e && *e) {
            cuda_home = e;
        } else {
            cuda_home = "/usr/local/cuda";
        }

        if (!std::filesystem::exists(
                std::filesystem::path(cuda_home) / "bin/nvcc")) {
            set_error(
                "DeepGEMM JIT CUDA root invalid: " + cuda_home);
            return -1;
        }

        /*
         * Must be set before DeepGEMM lazily constructs Compiler.
         */
        if (p->cache_dir && *p->cache_dir) {
            ::setenv(
                "DG_JIT_CACHE_DIR",
                p->cache_dir,
                1);
        }

        deep_gemm::Compiler::prepare_init(
            dg_library_root,
            cuda_home);

        deep_gemm::KernelRuntime::prepare_init(
            cuda_home);

        deep_gemm::IncludeParser::prepare_init(
            dg_library_root);


        g_device = p->cuda_device;
        g_initialized = true;

        return 0;
    } catch (const std::exception & e) {
        set_error(e.what());
        return -1;
    }
}

void adapter_shutdown(int) {
    free_grouped_workspaces();
}

uint64_t adapter_capabilities(int device) {
    cudaDeviceProp prop {};
    if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) {
        return 0;
    }

    uint64_t caps = GGML_DG_CAP_DENSE_BF16;

    if (prop.major >= 9) {
        caps |= GGML_DG_CAP_SM90;
        caps |= GGML_DG_CAP_DENSE_FP8;
        caps |= GGML_DG_CAP_GROUPED_BF16;
        caps |= GGML_DG_CAP_GROUPED_FP8;
        caps |= GGML_DG_CAP_FP8_INPUT_QUANT;
    }

    if (prop.major >= 10) {
        caps |= GGML_DG_CAP_SM100;
    }

    return caps;
}

const char * adapter_last_error() {
    return g_error.c_str();
}

int adapter_dense(const ggml_deepgemm_dense_desc * d) {
    try {
        if (!d) { set_error("null dense descriptor"); return -1; }
        if (!g_initialized) { set_error("adapter not initialized"); return -1; }
        if (d->m <= 0 || d->n <= 0 || d->k <= 0) { set_error("invalid GEMM dimensions"); return -1; }
        if (d->input_dtype != GGML_DG_DTYPE_F32 && d->input_dtype != GGML_DG_DTYPE_BF16) {
            set_error("dense DeepGEMM requires F32/BF16 input"); return 1;
        }
        if (d->output_dtype != GGML_DG_DTYPE_F32 && d->output_dtype != GGML_DG_DTYPE_BF16) {
            set_error("dense DeepGEMM requires F32/BF16 output"); return 1;
        }
        cudaSetDevice(g_device);
        cudaStream_t raw_stream = reinterpret_cast<cudaStream_t>(d->cuda_stream);
        at::cuda::CUDAStream ext_stream = c10::cuda::getStreamFromExternal(raw_stream, g_device);
        c10::cuda::CUDAStreamGuard guard(ext_stream);
        const auto device = torch::Device(torch::kCUDA, g_device);
        grouped_workspace & ws = grouped_ws_for(raw_stream);
        std::lock_guard<std::mutex> ws_lock(ws.mu);

        const size_t meta_bytes = sizeof(int32_t);
        if (meta_bytes > ws.meta_cap) {
            if (ws.counts) cudaFree(ws.counts);
            if (ws.offsets) cudaFree(ws.offsets);
            if (cudaMalloc((void **) &ws.counts, meta_bytes) != cudaSuccess ||
                cudaMalloc((void **) &ws.offsets, meta_bytes) != cudaSuccess) {
                throw std::runtime_error("DeepGEMM dense metadata cudaMalloc failed");
            }
            ws.meta_cap = meta_bytes;
        }
        if (d->m > INT32_MAX || d->n > INT32_MAX || d->k > INT32_MAX) {
            set_error("dense dimensions exceed CUDA adapter limits"); return 1;
        }
        // Async H2D sources must outlive the enqueue.  Keep these scalars in
        // the per-stream workspace rather than passing stack addresses.
        ws.dense_count = (int32_t) d->m;
        ws.dense_offset = 0;
        cudaMemcpyAsync(ws.counts, &ws.dense_count, sizeof(ws.dense_count), cudaMemcpyHostToDevice, raw_stream);
        cudaMemcpyAsync(ws.offsets, &ws.dense_offset, sizeof(ws.dense_offset), cudaMemcpyHostToDevice, raw_stream);

        // SM90 FP8 DeepGEMM requires D to be BF16 even when GGML's graph
        // contract is F32.  Grouped GEMM already stages through ws.d_bf16;
        // do the same for dense FP8 and unpack back to the caller's F32
        // destination on the same CUDA stream.  BF16 dense GEMM may write F32
        // directly and therefore does not need this staging path.
        const bool stage_fp8_f32_output =
            d->weight_dtype == GGML_DG_DTYPE_F8_E4M3 &&
            d->output_dtype == GGML_DG_DTYPE_F32;
        torch::Tensor out;
        if (stage_fp8_f32_output) {
            const size_t d_bytes = (size_t)d->m*(size_t)d->n*sizeof(at::BFloat16);
            ensure_cuda(&ws.d_bf16, &ws.d_bf16_cap, d_bytes);
            out = cuda_view_2d(ws.d_bf16, d->m, d->n, at::kBFloat16, g_device);
        } else {
            out = cuda_view_2d(d->output, d->m, d->n,
                d->output_dtype == GGML_DG_DTYPE_F32 ? at::kFloat : at::kBFloat16, g_device);
        }

        if (d->weight_dtype == GGML_DG_DTYPE_BF16) {
            torch::Tensor a;
            if (d->input_dtype == GGML_DG_DTYPE_BF16) {
                a = cuda_view_2d(d->input, d->m, d->k, at::kBFloat16, g_device);
            } else {
                const size_t a_bytes = (size_t)d->m*(size_t)d->k*sizeof(at::BFloat16);
                ensure_cuda(&ws.a_bf16, &ws.a_bf16_cap, a_bytes);
                if (ggml_dg_pack_bf16_masked(d->input, ws.a_bf16, ws.counts, ws.offsets,
                        d->input_dtype, 1, (int)d->m, (int)d->k, raw_stream) != 0) {
                    set_error("dense BF16 input pack failed"); return -1;
                }
                a = cuda_view_2d(ws.a_bf16, d->m, d->k, at::kBFloat16, g_device);
            }
            auto b = cuda_view_2d(d->weight, d->n, d->k, at::kBFloat16, g_device);
            deep_gemm::gemm::bf16_gemm_nt(a, b, out, std::nullopt, "nk");
            return 0;
        }

        if (d->weight_dtype == GGML_DG_DTYPE_F8_E4M3) {
            if (!d->weight_scale || !(d->flags & GGML_DG_FLAG_WEIGHT_SCALE_128X128) ||
                !(d->flags & GGML_DG_FLAG_QUANTIZE_INPUT_FP8) || (d->n % 128) || (d->k % 128)) {
                set_error("dense FP8 requires 128x128 weight scales, input quantization, N/K alignment"); return 1;
            }
            const int sf_m_aligned = ((int)d->m + 3) & ~3;
            const int sf_k = (int)d->k/128;
            const size_t a_bytes = (size_t)d->m*(size_t)d->k;
            const size_t sf_bytes = (size_t)sf_m_aligned*(size_t)sf_k*sizeof(float);
            ensure_cuda(&ws.a_fp8, &ws.a_fp8_cap, a_bytes);
            ensure_cuda((void **)&ws.a_sf, &ws.a_sf_cap, sf_bytes);
            if (ggml_dg_quant_e4m3_masked(d->input, ws.a_fp8, ws.a_sf, ws.counts, ws.offsets,
                    d->input_dtype, 1, (int)d->m, (int)d->k, sf_m_aligned, raw_stream) != 0) {
                set_error("dense direct E4M3 quant failed"); return -1;
            }
            auto afp8 = torch::from_blob(ws.a_fp8, {d->m,d->k}, [](void *) {},
                torch::TensorOptions().dtype(torch::kFloat8_e4m3fn).device(device));
            auto asf = torch::from_blob(ws.a_sf, {d->m,sf_k}, {1,sf_m_aligned}, [](void *) {},
                torch::TensorOptions().dtype(torch::kFloat32).device(device));
            auto b = torch::from_blob(const_cast<void *>(d->weight), {d->n,d->k}, [](void *) {},
                torch::TensorOptions().dtype(torch::kFloat8_e4m3fn).device(device));
            auto bsf = torch::from_blob(const_cast<float *>(d->weight_scale), {d->n/128,d->k/128}, [](void *) {},
                torch::TensorOptions().dtype(torch::kFloat32).device(device));
            std::pair<torch::Tensor,torch::Tensor> qa{afp8,asf}, qb{b,bsf};
            std::optional<std::tuple<int,int>> ra=std::make_tuple(1,128), rb=std::make_tuple(128,128);
            deep_gemm::gemm::fp8_fp4_gemm_nt(qa,qb,out,std::nullopt,std::nullopt,ra,rb,"nk",true);
            if (stage_fp8_f32_output &&
                ggml_dg_unpack_bf16_masked(ws.d_bf16, d->output, ws.counts, ws.offsets,
                    d->output_dtype, 1, (int)d->m, (int)d->n, raw_stream) != 0) {
                set_error("dense FP8 BF16->F32 output unpack failed"); return -1;
            }
            return 0;
        }
        set_error("dense GEMM weight dtype combination not implemented");
        return 1;
    } catch (const c10::Error & e) {
        set_error(e.what_without_backtrace()); return -1;
    } catch (const std::exception & e) {
        set_error(e.what()); return -1;
    }
}

int adapter_grouped(const ggml_deepgemm_grouped_desc * d) {
    try {
        if (!d) {
            set_error("null grouped descriptor");
            return -1;
        }

        if (!g_initialized) {
            set_error("adapter not initialized");
            return -1;
        }

        if (d->groups <= 0 || d->n <= 0 || d->k <= 0 || d->m_total < 0) {
            set_error("invalid grouped GEMM dimensions");
            return -1;
        }

        if (d->m_total == 0) {
            return 0;
        }

        if (!d->weights || !d->input || !d->output ||
            (!d->tokens_per_expert_host && !d->expert_bounds_device)) {
            set_error("grouped descriptor contains null required pointer/routing metadata");
            return -1;
        }
        if (d->expert_bounds_device && d->max_tokens_per_expert_hint <= 0) {
            set_error("device expert bounds require positive max_tokens_per_expert_hint");
            return -1;
        }

        if (d->input_dtype != GGML_DG_DTYPE_BF16 &&
            d->input_dtype != GGML_DG_DTYPE_F32) {
            set_error("grouped DeepGEMM requires BF16 or F32 input");
            return 1;
        }

        if (d->output_dtype != GGML_DG_DTYPE_BF16 &&
            d->output_dtype != GGML_DG_DTYPE_F32) {
            set_error("grouped DeepGEMM requires BF16 or F32 output");
            return 1;
        }

        if (d->weight_group_stride != 0 &&
            d->weight_group_stride != d->n * d->k) {
            set_error("non-packed grouped weight stride not implemented");
            return 1;
        }

        cudaSetDevice(g_device);

        cudaDeviceProp prop {};
        if (cudaGetDeviceProperties(&prop, g_device) != cudaSuccess) {
            set_error("cudaGetDeviceProperties failed");
            return -1;
        }

        // This path is deliberately the H100/H200 SM90 path.
        if (prop.major != 9) {
            set_error("GLM FP8 grouped path currently specialized for SM90");
            return 1;
        }

        at::cuda::CUDAStream ext_stream =
            c10::cuda::getStreamFromExternal(
                reinterpret_cast<cudaStream_t>(d->cuda_stream),
                g_device);

        c10::cuda::CUDAStreamGuard guard(ext_stream);

        const auto device = torch::Device(torch::kCUDA, g_device);
        cudaStream_t raw_stream = reinterpret_cast<cudaStream_t>(d->cuda_stream);
        grouped_workspace & ws = grouped_ws_for(raw_stream);
        std::lock_guard<std::mutex> ws_lock(ws.mu);

        const bool device_bounds = d->expert_bounds_device != nullptr;
        int64_t max_m = 0, active_groups = 0;
        const int32_t * offsets_device = nullptr;

        const size_t meta_bytes = (size_t) d->groups * sizeof(int32_t);
        if (meta_bytes > ws.meta_cap) {
            if (ws.counts) cudaFree(ws.counts);
            if (ws.offsets) cudaFree(ws.offsets);
            if (cudaMalloc((void **) &ws.counts, meta_bytes) != cudaSuccess ||
                cudaMalloc((void **) &ws.offsets, meta_bytes) != cudaSuccess) {
                throw std::runtime_error("DeepGEMM metadata cudaMalloc failed");
            }
            ws.meta_cap = meta_bytes;
        }

        if (device_bounds) {
            // Fast production path: mm_ids_helper already emitted prefix bounds
            // on this same CUDA stream.  Derive masked_m on-device and use the
            // prefix array itself as compact-row offsets.  No host sync/copy.
            max_m = d->max_tokens_per_expert_hint;
            active_groups = d->groups; // expected-M hint only; masked_m is exact
            if (ggml_dg_bounds_to_counts(d->expert_bounds_device, ws.counts, (int)d->groups, raw_stream) != 0) {
                set_error("device expert bounds -> counts failed"); return -1;
            }
            offsets_device = d->expert_bounds_device;
        } else {
            int64_t actual_total = 0;
            ws.offsets_host.resize((size_t) d->groups);
            int32_t running = 0;
            for (int64_t g = 0; g < d->groups; ++g) {
                const int64_t count = (int64_t) d->tokens_per_expert_host[g];
                if (count < 0 || count > INT32_MAX) { set_error("invalid tokens_per_expert"); return -1; }
                ws.offsets_host[(size_t) g] = running;
                running += (int32_t) count;
                actual_total += count;
                if (count) { max_m = std::max(max_m, count); active_groups++; }
            }
            if (actual_total != d->m_total || running != d->m_total) {
                set_error("sum(tokens_per_expert_host) does not equal m_total"); return -1;
            }
            if (!max_m) return 0;
            cudaMemcpyAsync(ws.counts, d->tokens_per_expert_host, meta_bytes, cudaMemcpyHostToDevice, raw_stream);
            cudaMemcpyAsync(ws.offsets, ws.offsets_host.data(), meta_bytes, cudaMemcpyHostToDevice, raw_stream);
            offsets_device = ws.offsets;
        }
        if (d->groups > INT32_MAX || max_m > INT32_MAX || d->k > INT32_MAX || d->n > INT32_MAX) {
            set_error("masked grouped dimensions exceed CUDA adapter limits"); return 1;
        }

        // DeepGEMM SM90 masked M-grouped kernels are not reliable for very
        // small physical M extents.  Our cold-prefill tiles commonly have
        // max_m in the 2..32 range even though masked_m itself is exact.
        //
        // Keep the logical per-expert counts unchanged, but pad the PHYSICAL
        // [G,M,K] / [G,M,N] stride to >=64.  The pack kernel zero-fills rows
        // >= counts[g], masked_m still tells DeepGEMM the exact valid row
        // count, and unpack writes only those valid rows.
        //
        // This is a physical-layout compatibility guard, not a semantic pad.
        const int64_t logical_max_m = max_m;
        if (prop.major == 9) {
            // SM90 masked grouped GEMM: keep logical masked_m exact, but use
            // a 64-row physical M quantum for A/D workspace layout.
            max_m = ((max_m + 63) / 64) * 64;
            static std::atomic<uint64_t> r36_pad_calls{0};
            const uint64_t call = r36_pad_calls.fetch_add(1, std::memory_order_relaxed) + 1;
            if (call <= 256) {
                std::fprintf(stderr,
                        "R36_SM90_MASKED_M64 call=%llu groups=%lld m_total=%lld logical_max_m=%lld kernel_max_m=%lld expected_hint=%d dtype=%d\n",
                        (unsigned long long) call,
                        (long long) d->groups,
                        (long long) d->m_total,
                        (long long) logical_max_m,
                        (long long) max_m,
                        (int) d->max_tokens_per_expert_hint,
                        (int) d->weight_dtype);
                std::fflush(stderr);
            }
        }

        const size_t d_bytes = (size_t) d->groups * (size_t) max_m * (size_t) d->n * sizeof(at::BFloat16);
        ensure_cuda(&ws.d_bf16, &ws.d_bf16_cap, d_bytes);

        auto masked_m = torch::from_blob(ws.counts, {d->groups}, [](void *) {},
            torch::TensorOptions().dtype(torch::kInt32).device(device));
        auto d_masked = torch::from_blob(ws.d_bf16, {d->groups, max_m, d->n}, [](void *) {},
            torch::TensorOptions().dtype(torch::kBFloat16).device(device));
        const int expected_m = std::max<int>(1, (int) ((d->m_total + active_groups - 1) / active_groups));

        if (d->weight_dtype == GGML_DG_DTYPE_BF16) {
            const size_t a_bytes = (size_t) d->groups * (size_t) max_m * (size_t) d->k * sizeof(at::BFloat16);
            ensure_cuda(&ws.a_bf16, &ws.a_bf16_cap, a_bytes);
            if (ggml_dg_pack_bf16_masked(d->input, ws.a_bf16, ws.counts, offsets_device,
                    d->input_dtype, (int)d->groups, (int)max_m, (int)d->k, raw_stream) != 0) {
                set_error("masked BF16 pack kernel failed"); return -1;
            }
            auto a_masked = torch::from_blob(ws.a_bf16, {d->groups,max_m,d->k}, [](void *) {},
                torch::TensorOptions().dtype(torch::kBFloat16).device(device));
            auto b = torch::from_blob(const_cast<void *>(d->weights), {d->groups,d->n,d->k}, [](void *) {},
                torch::TensorOptions().dtype(torch::kBFloat16).device(device));
            deep_gemm::gemm::m_grouped_bf16_gemm_nt_masked(a_masked,b,d_masked,masked_m,expected_m,"nk");
        } else if (d->weight_dtype == GGML_DG_DTYPE_F8_E4M3) {
            if (!d->weight_scales || !(d->flags & GGML_DG_FLAG_WEIGHT_SCALE_128X128) ||
                !(d->flags & GGML_DG_FLAG_QUANTIZE_INPUT_FP8)) {
                set_error("FP8 masked grouped path requires 128x128 weight scales and input quantization"); return 1;
            }
            if ((d->n % 128) || (d->k % 128)) { set_error("SM90 masked FP8 requires N,K divisible by 128"); return 1; }
            const int sf_m_aligned = ((int) max_m + 3) & ~3; // DeepGEMM TMA: 16-byte / sizeof(float).
            const int sf_k = (int) d->k / 128;
            const size_t a_bytes = (size_t) d->groups * (size_t) max_m * (size_t) d->k;
            const size_t sf_bytes = (size_t) d->groups * (size_t) sf_m_aligned * (size_t) sf_k * sizeof(float);
            ensure_cuda(&ws.a_fp8, &ws.a_fp8_cap, a_bytes);
            ensure_cuda((void **) &ws.a_sf, &ws.a_sf_cap, sf_bytes);
            if (ggml_dg_quant_e4m3_masked(d->input, ws.a_fp8, ws.a_sf, ws.counts, offsets_device,
                    d->input_dtype, (int)d->groups, (int)max_m, (int)d->k, sf_m_aligned, raw_stream) != 0) {
                set_error("masked direct E4M3 quant kernel failed"); return -1;
            }

            auto afp8 = torch::from_blob(ws.a_fp8, {d->groups,max_m,d->k}, [](void *) {},
                torch::TensorOptions().dtype(torch::kFloat8_e4m3fn).device(device));
            // Supply SFA already in the exact SM90 TMA-aligned MN-major layout.
            // DeepGEMM detects these strides and skips its allocating transpose.
            auto asf = torch::from_blob(ws.a_sf,
                {d->groups,max_m,sf_k},
                {(int64_t)sf_m_aligned*sf_k, 1, sf_m_aligned},
                [](void *) {}, torch::TensorOptions().dtype(torch::kFloat32).device(device));
            auto b = torch::from_blob(const_cast<void *>(d->weights), {d->groups,d->n,d->k}, [](void *) {},
                torch::TensorOptions().dtype(torch::kFloat8_e4m3fn).device(device));
            auto bsf = torch::from_blob(const_cast<float *>(d->weight_scales), {d->groups,d->n/128,d->k/128}, [](void *) {},
                torch::TensorOptions().dtype(torch::kFloat32).device(device));
            std::pair<torch::Tensor,torch::Tensor> qa{afp8,asf}, qb{b,bsf};
            std::optional<std::tuple<int,int>> ra=std::make_tuple(1,128), rb=std::make_tuple(128,128);
            deep_gemm::gemm::m_grouped_fp8_fp4_gemm_nt_masked(qa,qb,d_masked,masked_m,expected_m,std::nullopt,ra,rb,"nk",true);
        } else {
            set_error("grouped GEMM weight dtype combination not implemented"); return 1;
        }

        if (ggml_dg_unpack_bf16_masked(ws.d_bf16, d->output, ws.counts, offsets_device,
                d->output_dtype, (int)d->groups, (int)max_m, (int)d->n, raw_stream) != 0) {
            set_error("masked output unpack kernel failed"); return -1;
        }
        return 0;

    } catch (const c10::Error & e) {
        set_error(e.what_without_backtrace());
        return -1;
    } catch (const std::exception & e) {
        set_error(e.what());
        return -1;
    }
}

const ggml_deepgemm_api_v1 api = {
    GGML_DEEPGEMM_ABI_VERSION,
    sizeof(ggml_deepgemm_api_v1),
    "deepseek-deepgemm-native",
    "6-glm52-sm90-masked-m64-roundup",

    adapter_init,
    adapter_shutdown,
    adapter_capabilities,
    adapter_last_error,

    adapter_dense,
    adapter_grouped,
};

} // namespace

extern "C"
const ggml_deepgemm_api_v1 *
ggml_deepgemm_get_api(uint32_t requested_abi) {
    if (requested_abi != GGML_DEEPGEMM_ABI_VERSION) {
        return nullptr;
    }

    return &api;
}
