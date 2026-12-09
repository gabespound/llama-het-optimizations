#include "deepgemm-promote.h"

#include "convert.cuh"
#include "dequantize.cuh"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-impl.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <regex>
#include <sstream>
#include <unordered_set>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>

namespace {

static long env_i(const char * key, long def) {
    const char * p = std::getenv(key);
    if (!p || !*p) return def;
    char * e = nullptr;
    long v = std::strtol(p, &e, 10);
    return e && *e == 0 ? v : def;
}


struct jlens_policy {
    std::mutex mu;
    bool loaded = false;
    std::string path;
    int top_k = 0;
    std::unordered_set<int> eligible;
    bool active = false;
};

static jlens_policy & jlens() {
    static jlens_policy p;
    return p;
}

static int tensor_layer(const ggml_tensor * t) {
    if (!t || !t->name[0]) return -1;
    // llama GGUF tensor names consistently use blk.<layer>.* for transformer
    // blocks.  Non-block tensors remain eligible because embeddings/output and
    // routers are typically shared/always-hot and are few in number.
    const char * p = std::strstr(t->name, "blk.");
    if (!p) return -1;
    p += 4;
    char * end = nullptr;
    long v = std::strtol(p, &end, 10);
    return end != p && v >= 0 && v < 100000 ? (int) v : -1;
}

static void jlens_load_locked() {
    jlens_policy & p = jlens();
    const char * path_env = std::getenv("GGML_CUDA_DEEPGEMM_PROMOTE_JLENS");
    const std::string path = path_env ? path_env : "";
    const int top_k = (int) std::max<long>(0, env_i("GGML_CUDA_DEEPGEMM_PROMOTE_JLENS_TOP_K", 0));
    if (p.loaded && p.path == path && p.top_k == top_k) return;

    p.loaded = true;
    p.path = path;
    p.top_k = top_k;
    p.eligible.clear();
    p.active = false;
    if (path.empty()) return;

    std::ifstream f(path);
    if (!f) {
        GGML_LOG_WARN("DeepGEMM JLens promotion policy: cannot open %s; continuing without JLens gate\n", path.c_str());
        return;
    }
    std::ostringstream os; os << f.rdbuf();
    const std::string text = os.str();

    // Parse only ranked_layers, deliberately avoiding a JSON dependency inside
    // ggml-cuda.  The produced JLens file is deterministic JSON containing
    // \"ranked_layers\": [0, 1, ...].  We bound the scan to that array.
    const size_t key = text.find("\"ranked_layers\"");
    if (key == std::string::npos) {
        GGML_LOG_WARN("DeepGEMM JLens promotion policy: ranked_layers missing in %s; gate disabled\n", path.c_str());
        return;
    }
    const size_t lb = text.find('[', key);
    const size_t rb = lb == std::string::npos ? std::string::npos : text.find(']', lb + 1);
    if (lb == std::string::npos || rb == std::string::npos) {
        GGML_LOG_WARN("DeepGEMM JLens promotion policy: malformed ranked_layers in %s; gate disabled\n", path.c_str());
        return;
    }

    static const std::regex number_re(R"((-?[0-9]+))");
    const std::string arr = text.substr(lb + 1, rb - lb - 1);
    int rank = 0;
    for (std::sregex_iterator it(arr.begin(), arr.end(), number_re), end; it != end; ++it) {
        const int layer = std::stoi((*it)[1].str());
        if (layer < 0) continue;
        if (top_k > 0 && rank >= top_k) break;
        p.eligible.insert(layer);
        ++rank;
    }
    p.active = !p.eligible.empty();
    if (p.active) {
        GGML_LOG_INFO("DeepGEMM JLens promotion gate: %zu layer(s) eligible from %s%s\n",
                p.eligible.size(), path.c_str(), top_k > 0 ? " (top-k)" : "");
    } else {
        GGML_LOG_WARN("DeepGEMM JLens promotion policy: no ranked layers parsed from %s; gate disabled\n", path.c_str());
    }
}

static bool jlens_allows(const ggml_tensor * t) {
    jlens_policy & p = jlens();
    std::lock_guard<std::mutex> lock(p.mu);
    jlens_load_locked();
    if (!p.active) return true;
    const int layer = tensor_layer(t);
    return layer < 0 || p.eligible.count(layer) != 0;
}

static std::string env_s(const char * key, const char * def) {
    std::string s = std::getenv(key) ? std::getenv(key) : def;
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return (char) std::tolower(c); });
    return s;
}

static bool is_promotable(ggml_type t) {
    switch (t) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_F32:
        // GGML F8 is a scaled QK_F8 block format (float d + 128 encoded
        // bytes), not the raw [N,K] E4M3 byte layout DeepGEMM consumes.
        // It therefore MUST be dequantized/repacked just like IQ/Q weights.
        case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_F8_E5M2:
            return true;
        default:
            return false;
    }
}

struct cache_key {
    int device;
    const void * src;
    ggml_type src_type;
    int64_t k;
    int64_t n;
    int64_t groups;

    bool operator==(const cache_key & o) const {
        return device == o.device && src == o.src && src_type == o.src_type && k == o.k && n == o.n && groups == o.groups;
    }
};

struct key_hash {
    size_t operator()(const cache_key & x) const {
        size_t h = std::hash<const void *>{}(x.src);
        h ^= (size_t) x.device * 0x9e3779b97f4a7c15ull;
        h ^= (size_t) x.src_type * 0xbf58476d1ce4e5b9ull;
        h ^= (size_t) x.k + ((size_t) x.n << 17) + ((size_t) x.groups << 29);
        return h;
    }
};

struct cache_entry {
    void * data = nullptr;
    float * scale = nullptr;
    ggml_type type = GGML_TYPE_COUNT;
    int64_t k = 0;
    int64_t n = 0;
    int64_t scale_n_blocks = 0;
    int64_t scale_k_blocks = 0;
    int64_t groups = 1;
    size_t bytes = 0;
    uint32_t seen = 0;
    bool ready = false;
    bool permanently_rejected = false;
};

struct cache_state {
    std::mutex mu;
    std::unordered_map<cache_key, cache_entry, key_hash> entries;
    size_t bytes = 0;
    std::atomic<uint64_t> hits{0}, misses{0}, promotions{0}, rejected{0};
};

cache_state & cache() {
    static cache_state s;
    return s;
}

// Repack BF16 [G*N,K] into the native SM90 DeepGEMM FP8 layout.
// One FP32 scale is shared by each 128x128 [N,K] tile:
//     real = fp8_value * scale[group, n_block, k_block]
// This is deliberately NOT GGML_TYPE_F8_E4M3's in-memory representation.
// GGML F8 stores a per-QK_F8 block float scale inline with 128 encoded bytes.
// DeepGEMM receives a raw byte matrix plus this separate 128x128 scale tensor.
#if !defined(GGML_USE_HIP) && defined(FP8_AVAILABLE)
static __global__ void bf16_to_e4m3_block128x128(
        const nv_bfloat16 * __restrict__ src,
        uint8_t * __restrict__ dst,
        float * __restrict__ scales,
        int64_t k,
        int64_t n,
        int64_t groups,
        int64_t nb,
        int64_t kb) {
    const int64_t tile = (int64_t) blockIdx.x;
    const int64_t tiles_per_group = nb * kb;
    const int64_t group = tile / tiles_per_group;
    if (group >= groups) return;
    const int64_t rem = tile - group * tiles_per_group;
    const int64_t n_block = rem / kb;
    const int64_t k_block = rem - n_block * kb;
    const int64_t row0 = group * n + n_block * 128;
    const int64_t col0 = k_block * 128;

    float amax = 0.0f;
    for (int64_t linear = threadIdx.x; linear < 128 * 128; linear += blockDim.x) {
        const int64_t rr = linear / 128;
        const int64_t cc = linear - rr * 128;
        if (n_block * 128 + rr < n && col0 + cc < k) {
            amax = fmaxf(amax, fabsf(__bfloat162float(src[(row0 + rr) * k + col0 + cc])));
        }
    }

    // Block-wide max reduction (256 threads = 8 warps).
    for (int d = 16; d > 0; d >>= 1) {
        amax = fmaxf(amax, __shfl_down_sync(0xffffffffu, amax, d));
    }
    __shared__ float warp_max[8];
    if ((threadIdx.x & 31) == 0) warp_max[threadIdx.x >> 5] = amax;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = threadIdx.x < 8 ? warp_max[threadIdx.x] : 0.0f;
        for (int d = 16; d > 0; d >>= 1) {
            v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, d));
        }
        if (threadIdx.x == 0) scales[tile] = v > 0.0f ? v / 448.0f : 1.0f;
    }
    __syncthreads();

    const float inv = 1.0f / scales[tile];
    for (int64_t linear = threadIdx.x; linear < 128 * 128; linear += blockDim.x) {
        const int64_t rr = linear / 128;
        const int64_t cc = linear - rr * 128;
        if (n_block * 128 + rr < n && col0 + cc < k) {
            float v = __bfloat162float(src[(row0 + rr) * k + col0 + cc]) * inv;
            v = fminf(448.0f, fmaxf(-448.0f, v));
            const __nv_fp8_e4m3 q(v);
            dst[(row0 + rr) * k + col0 + cc] = q.__x;
        }
    }
}
#endif

#if !defined(GGML_USE_HIP) && defined(FP8_AVAILABLE)
template <bool SRC_E4M3>
static __device__ __forceinline__ float dg_decode_ggml_f8(uint8_t x) {
    if constexpr (SRC_E4M3) {
        __nv_fp8_e4m3 q; q.__x = x; return (float)q;
    } else {
        __nv_fp8_e5m2 q; q.__x = x; return (float)q;
    }
}

// Convert GGML's row-blocked F8 (one FP32 scale per 128 K values) directly
// into DeepGEMM raw E4M3 plus one FP32 scale per 128x128 [N,K] tile.  This is
// the persistent dense-weight path and intentionally has no BF16 matrix.
template <bool SRC_E4M3>
static __global__ void ggml_f8_to_dg_e4m3_128x128(
        const char * __restrict__ src,
        uint8_t * __restrict__ dst,
        float * __restrict__ scales,
        int64_t k, int64_t n, int64_t groups,
        size_t row_stride, size_t group_stride,
        int64_t nb, int64_t kb) {
    const int64_t tile = (int64_t)blockIdx.x;
    const int64_t tiles_per_group = nb * kb;
    const int64_t group = tile / tiles_per_group;
    if (group >= groups) return;
    const int64_t rem = tile - group*tiles_per_group;
    const int64_t n_block = rem / kb;
    const int64_t k_block = rem - n_block*kb;
    const int64_t row0 = n_block*128;

    float amax = 0.0f;
    for (int64_t linear = threadIdx.x; linear < 128*128; linear += blockDim.x) {
        const int rr = (int)(linear / 128);
        const int cc = (int)(linear - (int64_t)rr*128);
        const int64_t row = row0 + rr;
        if (row < n) {
            const char * rowp = src + (size_t)group*group_stride + (size_t)row*row_stride;
            const char * bp = rowp + (size_t)k_block*sizeof(ggml_fp8_e4m3_t);
            const float d = *(const float *)bp;
            const uint8_t q = (uint8_t)bp[sizeof(float) + cc];
            const float v = d * dg_decode_ggml_f8<SRC_E4M3>(q);
            amax = fmaxf(amax, fabsf(v));
        }
    }
    for (int d = 16; d > 0; d >>= 1) amax = fmaxf(amax, __shfl_down_sync(0xffffffffu, amax, d));
    __shared__ float warp_max[8];
    if ((threadIdx.x & 31) == 0) warp_max[threadIdx.x >> 5] = amax;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = threadIdx.x < 8 ? warp_max[threadIdx.x] : 0.0f;
        for (int d = 16; d > 0; d >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, d));
        if (threadIdx.x == 0) scales[tile] = v > 0.0f ? v/448.0f : 1.0f;
    }
    __syncthreads();
    const float inv = 1.0f/scales[tile];
    for (int64_t linear = threadIdx.x; linear < 128*128; linear += blockDim.x) {
        const int rr = (int)(linear / 128);
        const int cc = (int)(linear - (int64_t)rr*128);
        const int64_t row = row0 + rr;
        if (row < n) {
            const char * rowp = src + (size_t)group*group_stride + (size_t)row*row_stride;
            const char * bp = rowp + (size_t)k_block*sizeof(ggml_fp8_e4m3_t);
            const float d = *(const float *)bp;
            const uint8_t q = (uint8_t)bp[sizeof(float) + cc];
            float v = d * dg_decode_ggml_f8<SRC_E4M3>(q) * inv;
            v = fminf(448.0f, fmaxf(-448.0f, v));
            const __nv_fp8_e4m3 out(v);
            dst[((group*n + row)*k) + k_block*128 + cc] = out.__x;
        }
    }
}
#endif

static bool tensor_host_backed(const ggml_tensor * t) {
    return t && t->buffer && ggml_backend_buffer_is_host(t->buffer);
}

static ggml_type desired_type(int cc) {
    const std::string p = env_s("GGML_CUDA_DEEPGEMM_PROMOTE", "off");
    if (p == "off" || p == "0" || p == "false" || p == "none") return GGML_TYPE_COUNT;
    if (p == "bf16") return GGML_TYPE_BF16;
    if (p == "fp8" || p == "f8" || p == "e4m3") return GGML_TYPE_F8_E4M3;
    if (p == "auto") {
        // Hopper is the first target. Prefer FP8 only when explicitly allowed;
        // BF16 is the universally-correct promotion path and requires no scales.
        return env_i("GGML_CUDA_DEEPGEMM_PROMOTE_FP8", 0) && cc >= GGML_CUDA_CC_HOPPER ? GGML_TYPE_F8_E4M3 : GGML_TYPE_BF16;
    }
    return GGML_TYPE_COUNT;
}

} // namespace

bool ggml_cuda_deepgemm_promote_weight(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * weight,
        int64_t runtime_m,
        ggml_cuda_deepgemm_promoted_weight * out) {
    if (out) *out = {};
    if (!weight || !out || !weight->data || !ggml_is_contiguous(weight)) return false;
    if (weight->ne[2] < 1 || weight->ne[3] != 1 || !is_promotable(weight->type)) return false;
    if (!jlens_allows(weight)) return false;

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (cc < 900 || cc >= 1100) return false; // DeepGEMM promotion is Hopper/Blackwell-datacenter only.
    const ggml_type dst_type = desired_type(cc);
    if (dst_type == GGML_TYPE_COUNT) return false;

    // Promotion creates a persistent representation; tying cache admission to
    // the current decode M prevented precisely the M=1 MoE shapes that need
    // the cache.  Keep an override for experiments but admit decode by default.
    const int64_t min_m = env_i("GGML_CUDA_DEEPGEMM_PROMOTE_MIN_M", 1);
    if (runtime_m < min_m) return false;

    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &capture));

    cache_key key{ctx.device, weight->data, weight->type, weight->ne[0], weight->ne[1], weight->ne[2]};
    cache_state & cs = cache();
    std::lock_guard<std::mutex> lock(cs.mu);
    cache_entry & e = cs.entries[key];
    e.seen++;

    if (e.ready) {
        cs.hits++;
        out->data = e.data;
        out->scale = e.scale;
        out->type = e.type;
        out->k = e.k;
        out->n = e.n;
        out->scale_n_blocks = e.scale_n_blocks;
        out->scale_k_blocks = e.scale_k_blocks;
        out->groups = e.groups;
        out->bytes = e.bytes;
        return true;
    }
    cs.misses++;
    if (e.permanently_rejected || capture != cudaStreamCaptureStatusNone) return false;

    const bool host_backed = tensor_host_backed(weight);
    const uint32_t after_default = host_backed ? 1u : 2u;
    const uint32_t after = (uint32_t) std::max<long>(1, env_i("GGML_CUDA_DEEPGEMM_PROMOTE_AFTER", after_default));
    if (e.seen < after) return false;

    const int64_t k = weight->ne[0], n = weight->ne[1], groups = weight->ne[2];
    const int64_t nb = (n + 127) / 128;
    const int64_t kb = (k + 127) / 128;
    size_t persistent = 0;
    if (dst_type == GGML_TYPE_BF16) persistent = (size_t) k * n * groups * sizeof(nv_bfloat16);
    else persistent = (size_t) k * n * groups + (size_t) groups * nb * kb * sizeof(float);

    const size_t budget = (size_t) std::max<long>(0, env_i("GGML_CUDA_DEEPGEMM_PROMOTE_BUDGET_MB", 24576)) * 1024ull * 1024ull;
    if (budget == 0 || persistent > budget || cs.bytes + persistent > budget) {
        cs.rejected++;
        return false;
    }

    const bool calib = env_i("GGML_CUDA_DEEPGEMM_PROMOTE_CALIBRATE", 0) != 0;
    const size_t bf16_bytes = (size_t)k*n*groups*sizeof(nv_bfloat16);
    size_t mem_free_before = 0, mem_total = 0, mem_free_after_bf16 = 0, mem_free_peak = 0;
    float dequant_ms = 0.0f, fp8_ms = 0.0f;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    const auto wall0 = std::chrono::steady_clock::now();
    if (calib) {
        CUDA_CHECK(cudaMemGetInfo(&mem_free_before, &mem_total));
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));
    }

    // A single-copy dense tensor can remain in CPU mmap storage.  Materialize a
    // temporary device source only for the one-time repack, then free it after
    // the SM90-native representation becomes persistent.
    void * source_tmp = nullptr;
    const void * source_data = weight->data;
    if (host_backed) {
        const size_t source_bytes = ggml_nbytes(weight);
        size_t f = 0, t = 0; CUDA_CHECK(cudaMemGetInfo(&f, &t));
        const size_t guard = (size_t)std::max<long>(512, env_i("GGML_CUDA_DEEPGEMM_FREE_GUARD_MB", 4096))*1024ull*1024ull;
        if (f <= guard || source_bytes > f - guard) { cs.rejected++; return false; }
        CUDA_CHECK(cudaMalloc(&source_tmp, source_bytes));
        CUDA_CHECK(cudaMemcpyAsync(source_tmp, weight->data, source_bytes, cudaMemcpyHostToDevice, ctx.stream()));
        source_data = source_tmp;
    }

#if !defined(GGML_USE_HIP) && defined(FP8_AVAILABLE)
    // Fast path for GLM-5.2's always-used GGML F8 weights: direct row-blocked
    // F8 -> raw E4M3+128x128 scales. No BF16 weight matrix is ever allocated.
    if (dst_type == GGML_TYPE_F8_E4M3 &&
            (weight->type == GGML_TYPE_F8_E4M3 || weight->type == GGML_TYPE_F8_E5M2) &&
            (k % 128) == 0 && (n % 128) == 0) {
        uint8_t * fp8 = nullptr;
        float * scales = nullptr;
        const size_t fp8_bytes = (size_t)k*n*groups;
        const size_t scale_bytes = (size_t)groups*nb*kb*sizeof(float);
        size_t admission_free = 0, admission_total = 0;
        CUDA_CHECK(cudaMemGetInfo(&admission_free, &admission_total));
        const size_t guard = (size_t)std::max<long>(512, env_i("GGML_CUDA_DEEPGEMM_FREE_GUARD_MB", 4096))*1024ull*1024ull;
        if (admission_free <= guard || fp8_bytes + scale_bytes > admission_free - guard) {
            if (source_tmp) CUDA_CHECK(cudaFree(source_tmp));
            cs.rejected++; return false;
        }
        CUDA_CHECK(cudaMalloc((void **)&fp8, fp8_bytes));
        CUDA_CHECK(cudaMalloc((void **)&scales, scale_bytes));
        if (calib) { CUDA_CHECK(cudaMemGetInfo(&mem_free_peak, &mem_total)); CUDA_CHECK(cudaEventRecord(ev0, ctx.stream())); }
        const unsigned tiles = (unsigned)(groups*nb*kb);
        if (weight->type == GGML_TYPE_F8_E4M3) {
            ggml_f8_to_dg_e4m3_128x128<true><<<tiles,256,0,ctx.stream()>>>(
                    (const char *)source_data, fp8, scales, k, n, groups,
                    weight->nb[1], weight->nb[2], nb, kb);
        } else {
            ggml_f8_to_dg_e4m3_128x128<false><<<tiles,256,0,ctx.stream()>>>(
                    (const char *)source_data, fp8, scales, k, n, groups,
                    weight->nb[1], weight->nb[2], nb, kb);
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
        if (calib) { CUDA_CHECK(cudaEventRecord(ev1, ctx.stream())); CUDA_CHECK(cudaEventSynchronize(ev1)); CUDA_CHECK(cudaEventElapsedTime(&fp8_ms, ev0, ev1)); }
        if (source_tmp) CUDA_CHECK(cudaFree(source_tmp));
        e.data=fp8; e.scale=scales; e.type=GGML_TYPE_F8_E4M3;
        e.k=k; e.n=n; e.groups=groups; e.scale_n_blocks=nb; e.scale_k_blocks=kb;
        e.bytes=persistent; e.ready=true;
        GGML_LOG_INFO("DeepGEMM single-copy dense materialized: %s %.2f MiB host=%d -> DG-native %.2f MiB\n",
                weight->name, ggml_nbytes(weight)/1048576.0, host_backed?1:0, e.bytes/1048576.0);
    } else
#endif
    {
        to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(weight->type);
        if (!to_bf16) {
            if (source_tmp) CUDA_CHECK(cudaFree(source_tmp));
            e.permanently_rejected = true; cs.rejected++; return false;
        }
        void * bf16 = nullptr;
        size_t admission_free = 0, admission_total = 0;
        CUDA_CHECK(cudaMemGetInfo(&admission_free, &admission_total));
        const size_t guard_mb = (size_t)std::max<long>(512, env_i("GGML_CUDA_DEEPGEMM_FREE_GUARD_MB",4096));
        const size_t guard_bytes = guard_mb*1024ull*1024ull;
        const size_t peak_extra = bf16_bytes + (dst_type == GGML_TYPE_BF16 ? 0 : persistent);
        if (admission_free <= guard_bytes || peak_extra > admission_free - guard_bytes) {
            if (source_tmp) CUDA_CHECK(cudaFree(source_tmp));
            cs.rejected++; return false;
        }
        CUDA_CHECK(cudaMalloc(&bf16,bf16_bytes));
        if (calib) { CUDA_CHECK(cudaMemGetInfo(&mem_free_after_bf16,&mem_total)); CUDA_CHECK(cudaEventRecord(ev0,ctx.stream())); }
        to_bf16(source_data,(nv_bfloat16 *)bf16,k*n*groups,ctx.stream());
        CUDA_CHECK(cudaGetLastError());
        if (calib) { CUDA_CHECK(cudaEventRecord(ev1,ctx.stream())); CUDA_CHECK(cudaEventSynchronize(ev1)); CUDA_CHECK(cudaEventElapsedTime(&dequant_ms,ev0,ev1)); }

        if (dst_type == GGML_TYPE_BF16) {
            CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
            if (source_tmp) CUDA_CHECK(cudaFree(source_tmp));
            e.data=bf16; e.type=GGML_TYPE_BF16; e.k=k; e.n=n; e.groups=groups;
            e.scale_n_blocks=0; e.scale_k_blocks=0; e.bytes=persistent; e.ready=true;
        } else {
#if !defined(GGML_USE_HIP) && defined(FP8_AVAILABLE)
            uint8_t * fp8=nullptr; float * scales=nullptr;
            const size_t fp8_bytes=(size_t)k*n*groups;
            const size_t scale_bytes=(size_t)groups*nb*kb*sizeof(float);
            CUDA_CHECK(cudaMalloc((void **)&fp8,fp8_bytes)); CUDA_CHECK(cudaMalloc((void **)&scales,scale_bytes));
            if (calib) { CUDA_CHECK(cudaMemGetInfo(&mem_free_peak,&mem_total)); CUDA_CHECK(cudaEventRecord(ev0,ctx.stream())); }
            const unsigned tiles=(unsigned)(groups*nb*kb);
            bf16_to_e4m3_block128x128<<<tiles,256,0,ctx.stream()>>>((const nv_bfloat16 *)bf16,fp8,scales,k,n,groups,nb,kb);
            CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
            if (calib) { CUDA_CHECK(cudaEventRecord(ev1,ctx.stream())); CUDA_CHECK(cudaEventSynchronize(ev1)); CUDA_CHECK(cudaEventElapsedTime(&fp8_ms,ev0,ev1)); }
            CUDA_CHECK(cudaFree(bf16)); if (source_tmp) CUDA_CHECK(cudaFree(source_tmp));
            e.data=fp8; e.scale=scales; e.type=GGML_TYPE_F8_E4M3; e.k=k; e.n=n; e.groups=groups;
            e.scale_n_blocks=nb; e.scale_k_blocks=kb; e.bytes=persistent; e.ready=true;
#else
            CUDA_CHECK(cudaFree(bf16)); if (source_tmp) CUDA_CHECK(cudaFree(source_tmp));
            e.permanently_rejected=true; cs.rejected++; return false;
#endif
        }
    }

    cs.bytes += e.bytes;
    cs.promotions++;
    if (calib) {
        const auto wall1 = std::chrono::steady_clock::now();
        const double total_ms = std::chrono::duration<double, std::milli>(wall1 - wall0).count();
        const size_t peak_delta = mem_free_before > mem_free_peak ? mem_free_before - mem_free_peak : 0;
        const size_t bf16_delta = mem_free_before > mem_free_after_bf16 ? mem_free_before - mem_free_after_bf16 : 0;
        GGML_LOG_INFO(
            "DG_PROMOTE_CALIB src=%s dst=%s k=%lld n=%lld groups=%lld source_bytes=%zu "
            "bf16_bytes=%zu persistent_bytes=%zu free_before=%zu bf16_alloc_delta=%zu peak_alloc_delta=%zu "
            "dequant_ms=%.6f fp8_ms=%.6f total_ms=%.6f\n",
            ggml_type_name(weight->type), ggml_type_name(e.type),
            (long long) k, (long long) n, (long long) groups, ggml_nbytes(weight),
            bf16_bytes, e.bytes, mem_free_before, bf16_delta, peak_delta,
            dequant_ms, fp8_ms, total_ms);
        CUDA_CHECK(cudaEventDestroy(ev0));
        CUDA_CHECK(cudaEventDestroy(ev1));
    }
    GGML_LOG_INFO("DeepGEMM promoted weight %p %s -> %s [%lld,%lld], %.2f MiB cache=%.2f/%.2f MiB\n",
            weight->data, ggml_type_name(weight->type), ggml_type_name(e.type),
            (long long) (n*groups), (long long) k, e.bytes/1048576.0, cs.bytes/1048576.0, budget/1048576.0);

    out->data = e.data;
    out->scale = e.scale;
    out->type = e.type;
    out->k = e.k;
    out->n = e.n;
    out->scale_n_blocks = e.scale_n_blocks;
    out->scale_k_blocks = e.scale_k_blocks;
    out->groups = e.groups;
    out->bytes = e.bytes;
    return true;
}



#if !defined(GGML_USE_HIP) && defined(FP8_AVAILABLE)

template<ggml_type QT>
static __device__ __forceinline__ void dg_dequant_superblock_256(
        const void * row, int64_t ib, float * out) {
    if constexpr (QT == GGML_TYPE_Q2_K) {
        if (threadIdx.x < 64) dequantize_q2_K<float>(row, ib, out, threadIdx.x);
    } else if constexpr (QT == GGML_TYPE_Q4_K) {
        if (threadIdx.x < 32) dequantize_q4_K<float>(row, ib, out, threadIdx.x);
    } else if constexpr (QT == GGML_TYPE_Q5_K) {
        if (threadIdx.x < 64) dequantize_q5_K<float>(row, ib, out, threadIdx.x);
    } else if constexpr (QT == GGML_TYPE_Q6_K) {
        if (threadIdx.x < 64) dequantize_q6_K<float>(row, ib, out, threadIdx.x);
    } else if constexpr (QT == GGML_TYPE_IQ2_S) {
        if (threadIdx.x < 32) dequantize_iq2_s<float>(row, ib, out, threadIdx.x);
    } else if constexpr (QT == GGML_TYPE_IQ3_S) {
        if (threadIdx.x < 32) dequantize_iq3_s<float>(row, ib, out, threadIdx.x);
    } else if constexpr (QT == GGML_TYPE_IQ4_XS) {
        if (threadIdx.x < 32) dequantize_iq4_xs<float>(row, ib, out, threadIdx.x);
    }
}

static __device__ __forceinline__ float dg_warp_max(float v) {
    for (int d = 16; d > 0; d >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, d));
    }
    return v;
}

static __device__ __forceinline__ void dg_atomic_max_nonnegative(float * p, float v) {
    // IEEE754 bit order is monotonic for non-negative finite values.
    atomicMax(reinterpret_cast<unsigned int *>(p), __float_as_uint(v));
}

template<ggml_type QT>
static __global__ void dg_qk_tile_amax(
        const char * __restrict__ src,
        float * __restrict__ scales,
        const int32_t * __restrict__ bounds,
        int group_base,
        int groups,
        int64_t k,
        int64_t n,
        size_t nb1,
        size_t nb2,
        int64_t nb,
        int64_t kb) {
    const int lg = (int) blockIdx.z;
    const int row = (int) blockIdx.y;
    const int sb = (int) blockIdx.x; // 256 K-values / superblock
    if (lg >= groups || row >= n) return;
    const int gg = group_base + lg;
    if (bounds && bounds[gg + 1] == bounds[gg]) return;

    __shared__ float vals[QK_K];
    __shared__ float wm0[2];
    __shared__ float wm1[2];
    const char * rowp = src + (size_t)gg * nb2 + (size_t)row * nb1;
    dg_dequant_superblock_256<QT>(rowp, sb, vals);
    __syncthreads();

    float m0 = 0.0f, m1 = 0.0f;
    for (int c = threadIdx.x; c < 128; c += blockDim.x) {
        m0 = fmaxf(m0, fabsf(vals[c]));
        m1 = fmaxf(m1, fabsf(vals[c + 128]));
    }
    m0 = dg_warp_max(m0);
    m1 = dg_warp_max(m1);
    const int warp = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) {
        wm0[warp] = m0;
        wm1[warp] = m1;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const float a0 = fmaxf(wm0[0], wm0[1]);
        const float a1 = fmaxf(wm1[0], wm1[1]);
        const int64_t nblock = row / 128;
        const int64_t kblock0 = (int64_t)sb * 2;
        const int64_t base = ((int64_t)lg * nb + nblock) * kb;
        if (kblock0 < kb) dg_atomic_max_nonnegative(scales + base + kblock0, a0);
        if (kblock0 + 1 < kb) dg_atomic_max_nonnegative(scales + base + kblock0 + 1, a1);
    }
}

static __global__ void dg_finalize_128x128_scales(float * scales, int64_t nscale) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nscale) return;
    const float a = scales[i];
    scales[i] = a > 0.0f ? a / 448.0f : 1.0f;
}

template<ggml_type QT>
static __global__ void dg_qk_tile_quant(
        const char * __restrict__ src,
        uint8_t * __restrict__ dst,
        const float * __restrict__ scales,
        const int32_t * __restrict__ bounds,
        int group_base,
        int groups,
        int64_t k,
        int64_t n,
        size_t nb1,
        size_t nb2,
        int64_t nb,
        int64_t kb) {
    const int lg = (int) blockIdx.z;
    const int row = (int) blockIdx.y;
    const int sb = (int) blockIdx.x;
    if (lg >= groups || row >= n) return;
    const int gg = group_base + lg;
    if (bounds && bounds[gg + 1] == bounds[gg]) return;

    __shared__ float vals[QK_K];
    const char * rowp = src + (size_t)gg * nb2 + (size_t)row * nb1;
    dg_dequant_superblock_256<QT>(rowp, sb, vals);
    __syncthreads();

    const int64_t nblock = row / 128;
    const int64_t kblock0 = (int64_t)sb * 2;
    const int64_t sbase = ((int64_t)lg * nb + nblock) * kb;
    const float inv0 = kblock0 < kb ? 1.0f / scales[sbase + kblock0] : 0.0f;
    const float inv1 = kblock0 + 1 < kb ? 1.0f / scales[sbase + kblock0 + 1] : 0.0f;
    const int64_t row_out = ((int64_t)lg * n + row) * k + (int64_t)sb * QK_K;

    for (int c = threadIdx.x; c < QK_K; c += blockDim.x) {
        const int64_t kc = (int64_t)sb * QK_K + c;
        if (kc >= k) continue;
        const float inv = c < 128 ? inv0 : inv1;
        float v = fminf(448.0f, fmaxf(-448.0f, vals[c] * inv));
        dst[row_out + c] = __nv_fp8_e4m3(v).__x;
    }
}

template<ggml_type QT>
static bool dg_launch_qk_direct(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * weight,
        int32_t group_base,
        int32_t group_count,
        const int32_t * bounds,
        uint8_t * fp8,
        float * sf) {
    const int64_t k = weight->ne[0];
    const int64_t n = weight->ne[1];
    const int64_t nb = n / 128;
    const int64_t kb = k / 128;
    if ((k % QK_K) != 0 || (n % 128) != 0) return false;
    const int64_t nscale = (int64_t)group_count * nb * kb;
    CUDA_CHECK(cudaMemsetAsync(sf, 0, (size_t)nscale * sizeof(float), ctx.stream()));
    dim3 grid((unsigned)(k / QK_K), (unsigned)n, (unsigned)group_count);
    dg_qk_tile_amax<QT><<<grid, 64, 0, ctx.stream()>>>(
        (const char *)weight->data, sf, bounds, group_base, group_count,
        k, n, weight->nb[1], weight->nb[2], nb, kb);
    CUDA_CHECK(cudaGetLastError());
    dg_finalize_128x128_scales<<<(unsigned)((nscale + 255) / 256), 256, 0, ctx.stream()>>>(sf, nscale);
    CUDA_CHECK(cudaGetLastError());
    dg_qk_tile_quant<QT><<<grid, 64, 0, ctx.stream()>>>(
        (const char *)weight->data, fp8, sf, bounds, group_base, group_count,
        k, n, weight->nb[1], weight->nb[2], nb, kb);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

static bool dg_direct_supported(ggml_type t) {
    switch (t) {
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}

#endif

bool ggml_cuda_deepgemm_promote_weight_transient_tile(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * weight,
        int32_t group_base,
        int32_t group_count,
        const int32_t * expert_bounds_device,
        ggml_cuda_deepgemm_promoted_weight * out) {
    if (out) *out = {};
    if (!weight || !out || !weight->data || !ggml_is_contiguous(weight)) return false;
    if (weight->ne[3] != 1 || group_base < 0 || group_count <= 0 ||
        (int64_t)group_base + group_count > weight->ne[2]) return false;
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (cc < GGML_CUDA_CC_HOPPER || cc >= GGML_CUDA_CC_BLACKWELL) return false;
#if !defined(GGML_USE_HIP) && defined(FP8_AVAILABLE)
    if (!dg_direct_supported(weight->type)) return false;
    const int64_t k = weight->ne[0], n = weight->ne[1];
    if ((k % QK_K) != 0 || (n % 128) != 0 || (k % 128) != 0) return false;
    const int64_t nb = n / 128, kb = k / 128;
    const size_t fp8_bytes = (size_t)k * n * (size_t)group_count;
    const size_t scale_bytes = (size_t)group_count * nb * kb * sizeof(float);
    const size_t cap = (size_t)std::max<long>(256, env_i("GGML_CUDA_DEEPGEMM_TILE_MAX_MB", 2048))*1024ull*1024ull;
    if (fp8_bytes + scale_bytes > cap) return false;

    struct transient_ws { uint8_t * fp8=nullptr; size_t fp8_cap=0; float * sf=nullptr; size_t sf_cap=0; };
    struct transient_state { std::mutex mu; std::unordered_map<uintptr_t, transient_ws> by_stream; };
    static transient_state ts;
    std::lock_guard<std::mutex> lk(ts.mu);
    transient_ws & w = ts.by_stream[(uintptr_t)ctx.stream()];
    auto grow = [](void ** p, size_t & have, size_t need) {
        if (need <= have) return true;
        void * np = nullptr;
        if (cudaMalloc(&np, need) != cudaSuccess) return false;
        if (*p) cudaFree(*p);
        *p=np; have=need; return true;
    };
    if (!grow((void **)&w.fp8,w.fp8_cap,fp8_bytes) ||
        !grow((void **)&w.sf,w.sf_cap,scale_bytes)) return false;

    bool ok = false;
    switch (weight->type) {
        case GGML_TYPE_Q2_K:   ok = dg_launch_qk_direct<GGML_TYPE_Q2_K>(ctx,weight,group_base,group_count,expert_bounds_device,w.fp8,w.sf); break;
        case GGML_TYPE_Q4_K:   ok = dg_launch_qk_direct<GGML_TYPE_Q4_K>(ctx,weight,group_base,group_count,expert_bounds_device,w.fp8,w.sf); break;
        case GGML_TYPE_Q5_K:   ok = dg_launch_qk_direct<GGML_TYPE_Q5_K>(ctx,weight,group_base,group_count,expert_bounds_device,w.fp8,w.sf); break;
        case GGML_TYPE_Q6_K:   ok = dg_launch_qk_direct<GGML_TYPE_Q6_K>(ctx,weight,group_base,group_count,expert_bounds_device,w.fp8,w.sf); break;
        case GGML_TYPE_IQ2_S:  ok = dg_launch_qk_direct<GGML_TYPE_IQ2_S>(ctx,weight,group_base,group_count,expert_bounds_device,w.fp8,w.sf); break;
        case GGML_TYPE_IQ3_S:  ok = dg_launch_qk_direct<GGML_TYPE_IQ3_S>(ctx,weight,group_base,group_count,expert_bounds_device,w.fp8,w.sf); break;
        case GGML_TYPE_IQ4_XS: ok = dg_launch_qk_direct<GGML_TYPE_IQ4_XS>(ctx,weight,group_base,group_count,expert_bounds_device,w.fp8,w.sf); break;
        default: break;
    }
    if (!ok) return false;

    out->data=w.fp8; out->scale=w.sf; out->type=GGML_TYPE_F8_E4M3;
    out->k=k; out->n=n; out->groups=group_count; out->scale_n_blocks=nb; out->scale_k_blocks=kb;
    out->bytes=fp8_bytes+scale_bytes;
    return true;
#else
    GGML_UNUSED(ctx); GGML_UNUSED(weight); GGML_UNUSED(group_base); GGML_UNUSED(group_count);
    GGML_UNUSED(expert_bounds_device); GGML_UNUSED(out);
    return false;
#endif
}

bool ggml_cuda_deepgemm_promote_weight_transient(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * weight,
        ggml_cuda_deepgemm_promoted_weight * out) {
    return ggml_cuda_deepgemm_promote_weight_transient_tile(
        ctx, weight, 0, weight ? (int32_t)weight->ne[2] : 0, nullptr, out);
}


bool ggml_cuda_deepgemm_promote_weight_transient_bf16_oracle(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * weight,
        ggml_cuda_deepgemm_promoted_weight * out) {
    if (out) *out = {};
    if (!weight || !out || !weight->data || !ggml_is_contiguous(weight)) return false;
    if (weight->ne[2] < 1 || weight->ne[3] != 1) return false;

    to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(weight->type);
    if (!to_bf16) return false;

    const int64_t k = weight->ne[0];
    const int64_t n = weight->ne[1];
    const int64_t groups = weight->ne[2];
    const size_t bytes = (size_t) k * (size_t) n * (size_t) groups * sizeof(nv_bfloat16);

    struct bf16_ws {
        void * data = nullptr;
        size_t cap = 0;
    };
    struct bf16_state {
        std::mutex mu;
        std::unordered_map<uintptr_t, bf16_ws> by_stream;
    };
    static bf16_state state;

    std::lock_guard<std::mutex> lock(state.mu);
    bf16_ws & ws = state.by_stream[(uintptr_t) ctx.stream()];
    if (bytes > ws.cap) {
        void * next = nullptr;
        if (cudaMalloc(&next, bytes) != cudaSuccess) return false;
        if (ws.data) cudaFree(ws.data);
        ws.data = next;
        ws.cap = bytes;
    }

    to_bf16(weight->data, (nv_bfloat16 *) ws.data, k * n * groups, ctx.stream());
    CUDA_CHECK(cudaGetLastError());

    out->data = ws.data;
    out->scale = nullptr;
    out->type = GGML_TYPE_BF16;
    out->k = k;
    out->n = n;
    out->groups = groups;
    out->scale_n_blocks = 0;
    out->scale_k_blocks = 0;
    out->bytes = bytes;

    static std::atomic<uint64_t> calls{0};
    const uint64_t call = calls.fetch_add(1, std::memory_order_relaxed) + 1;
    if (call <= 16) {
        GGML_LOG_INFO("R31C_TRANSIENT_BF16 call=%llu weight=%s type=%s groups=%lld n=%lld k=%lld bytes=%zu data=%p\\n",
                (unsigned long long) call, weight->name, ggml_type_name(weight->type),
                (long long) groups, (long long) n, (long long) k, bytes, weight->data);
    }
    return true;
}

void ggml_cuda_deepgemm_promotion_stats(
        uint64_t * hits,
        uint64_t * misses,
        uint64_t * promotions,
        uint64_t * rejected,
        uint64_t * bytes) {
    cache_state & cs = cache();
    if (hits) *hits = cs.hits.load();
    if (misses) *misses = cs.misses.load();
    if (promotions) *promotions = cs.promotions.load();
    if (rejected) *rejected = cs.rejected.load();
    if (bytes) {
        std::lock_guard<std::mutex> lock(cs.mu);
        *bytes = cs.bytes;
    }
}
