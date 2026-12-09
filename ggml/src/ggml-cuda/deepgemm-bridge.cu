#include "deepgemm-bridge.h"
#include "deepgemm-promote.h"

bool ggml_cuda_deepgemm_promote_weight_transient_bf16_oracle(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * weight,
        ggml_cuda_deepgemm_promoted_weight * out);
#include "ggml.h"
#include "ggml-impl.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <cinttypes>
#include <mutex>
#include <string>
#include <unordered_set>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace {
struct dg_state {
    std::mutex mu;
    bool attempted = false;
    void * handle = nullptr;
    const ggml_deepgemm_api_v1 * api = nullptr;
    std::string status = "not initialized";
    std::vector<bool> device_initialized;
    std::unordered_set<uint64_t> warmed_dense;
    std::unordered_set<uint64_t> warmed_grouped;
    std::atomic<uint64_t> dense_hits{0};
    std::atomic<uint64_t> grouped_hits{0};
    std::atomic<uint64_t> fallbacks{0};
    std::atomic<bool> announced{false};
};

dg_state & state() { static dg_state s; return s; }

static thread_local int g_deepgemm_explicit_depth = 0;

struct deepgemm_explicit_scope {
    deepgemm_explicit_scope()  { ++g_deepgemm_explicit_depth; }
    ~deepgemm_explicit_scope() { --g_deepgemm_explicit_depth; }
};


static std::string lower(const char * p, const char * def) {
    std::string s = p ? p : def;
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c){ return (char) std::tolower(c); });
    return s;
}
static long env_i(const char * key, long def) {
    const char * p = std::getenv(key); if (!p || !*p) return def;
    char * e=nullptr; long v=std::strtol(p,&e,10); return e && *e==0 ? v : def;
}
static float env_f(const char * key, float def) {
    const char * p = std::getenv(key); if (!p || !*p) return def;
    char * e=nullptr; float v=std::strtof(p,&e); return e && *e==0 ? v : def;
}

static bool log_rejects_enabled() {
    return env_i("GGML_CUDA_DEEPGEMM_LOG_REJECTS", 0) != 0;
}

static void reject_once(const char * key, const std::string & detail) {
    if (!log_rejects_enabled()) return;
    if (g_deepgemm_explicit_depth > 0) {
        GGML_LOG_INFO("R23_DG_REJECT explicit_depth=%d key=%s detail=%s\n",
                g_deepgemm_explicit_depth, key ? key : "unknown", detail.c_str());
        return;
    }
    static std::mutex reject_mu;
    static std::unordered_set<std::string> seen;
    std::lock_guard<std::mutex> lock(reject_mu);
    if (!seen.insert(key ? key : "unknown").second) return;
    GGML_LOG_INFO("DeepGEMM reject[%s]: %s\n", key ? key : "unknown", detail.c_str());
}

static bool policy_enabled() {
    if (g_deepgemm_explicit_depth > 0) return true;
    const std::string p = lower(std::getenv("GGML_CUDA_GEMM_BACKEND"), "auto");
    return p == "auto" || p == "deepgemm" || p == "dg";
}
static bool policy_required() {
    const std::string p = lower(std::getenv("GGML_CUDA_GEMM_BACKEND"), "auto");
    return p == "deepgemm" || p == "dg";
}

static int dtype(ggml_type t) {
    switch (t) {
        case GGML_TYPE_F32: return GGML_DG_DTYPE_F32;
        case GGML_TYPE_F16: return GGML_DG_DTYPE_F16;
        case GGML_TYPE_BF16: return GGML_DG_DTYPE_BF16;
        case GGML_TYPE_F8_E4M3: return GGML_DG_DTYPE_F8_E4M3;
        case GGML_TYPE_F8_E5M2: return GGML_DG_DTYPE_F8_E5M2;
        default: return -1;
    }
}

static bool ggml_scaled_f8(ggml_type t) {
    // GGML F8 is QK_F8-blocked storage (inline float scale + 128 encoded
    // bytes).  DeepGEMM expects raw E4M3 bytes with a separate scale tensor.
    // Never pass a GGML F8 data pointer directly to the plugin.
    return t == GGML_TYPE_F8_E4M3 || t == GGML_TYPE_F8_E5M2;
}

static void * open_library(const char * path) {
#if defined(_WIN32)
    return (void *) LoadLibraryA(path);
#else
    return dlopen(path, RTLD_NOW | RTLD_LOCAL);
#endif
}
static void * symbol(void * h, const char * n) {
#if defined(_WIN32)
    return (void *) GetProcAddress((HMODULE)h, n);
#else
    return dlsym(h, n);
#endif
}

static bool load_locked() {
#ifndef GGML_CUDA_DEEPGEMM
    state().status = "disabled at build time (GGML_CUDA_DEEPGEMM=OFF)";
    return false;
#else
    auto & s=state();
    if (!policy_enabled()) { s.status="disabled by GGML_CUDA_GEMM_BACKEND"; return false; }
    if (s.attempted) return s.api != nullptr;
    s.attempted = true;

    std::vector<std::string> candidates;
    if (const char * e=std::getenv("GGML_CUDA_DEEPGEMM_LIBRARY"); e && *e) candidates.emplace_back(e);
#ifdef GGML_CUDA_DEEPGEMM_LIBRARY_DEFAULT
    candidates.emplace_back(GGML_CUDA_DEEPGEMM_LIBRARY_DEFAULT);
#endif
#if defined(_WIN32)
    candidates.emplace_back("ggml-deepgemm.dll");
#else
    candidates.emplace_back("libggml-deepgemm.so");
    candidates.emplace_back("libggml-deepgemm.so.1");
#endif
    for (const auto & c: candidates) {
        void * h=open_library(c.c_str()); if (!h) continue;
        auto get=(ggml_deepgemm_get_api_fn)symbol(h,"ggml_deepgemm_get_api");
        if (!get) continue;
        const auto * api=get(GGML_DEEPGEMM_ABI_VERSION);
        if (!api || api->abi_version != GGML_DEEPGEMM_ABI_VERSION || api->struct_size < sizeof(ggml_deepgemm_api_v1)) continue;
        s.handle=h; s.api=api;
        s.status="loaded "+c+" ("+(api->implementation_name?api->implementation_name:"unknown")+")";
        if (log_rejects_enabled()) {
            GGML_LOG_INFO("DeepGEMM diagnostics: %s\n", s.status.c_str());
        }
        return true;
    }
    s.status="DeepGEMM plugin not found";
    if (policy_required()) GGML_LOG_ERROR("DeepGEMM requested but plugin could not be loaded; falling back safely\n");
    reject_once("plugin-not-found", s.status);
    return false;
#endif
}

static bool init_device_locked(int device) {
    auto & s=state();
    if (!load_locked()) return false;
    if ((int)s.device_initialized.size() <= device) s.device_initialized.resize(device+1,false);
    if (s.device_initialized[device]) return true;
    const int cc = ggml_cuda_info().devices[device].cc;
    // The in-tree adapter is validated for SM90/Hopper. DeepGEMM upstream also
    // supports SM100, but this fork intentionally keeps that behind a future
    // adapter validation rather than accidentally executing an SM90 contract on
    // a newer CUDA architecture. Ada/ROCm/Vulkan always fall back.
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_HOPPER || cc >= GGML_CUDA_CC_BLACKWELL) {
        s.status="plugin loaded, device unsupported by validated DeepGEMM bridge (requires SM90)";
        return false;
    }
    ggml_deepgemm_init_params p{};
    p.abi_version=GGML_DEEPGEMM_ABI_VERSION;
    p.cuda_device=device; p.compute_capability=cc;
    p.max_sms=(int32_t)env_i("GGML_CUDA_DEEPGEMM_SMS",0);
    p.tc_util=env_f("GGML_CUDA_DEEPGEMM_TC_UTIL",0.0f);
    p.enable_pdl=(int32_t)env_i("GGML_CUDA_DEEPGEMM_PDL",-1);
    p.cache_dir=std::getenv("GGML_CUDA_DEEPGEMM_CACHE_DIR");
    if (!s.api->init || s.api->init(&p) != 0) {
        s.status="plugin initialization failed";
        if (s.api->last_error) GGML_LOG_WARN("DeepGEMM init failed: %s\n",s.api->last_error());
        return false;
    }
    s.device_initialized[device]=true;
    if (log_rejects_enabled()) {
        const uint64_t caps = s.api->capabilities ? s.api->capabilities(device) : 0;
        GGML_LOG_INFO("DeepGEMM diagnostics: device=%d cc=%d initialized caps=0x%llx\n",
                device, cc, (unsigned long long) caps);
    }
    return true;
}

static bool shape_ok(int64_t m,int64_t n,int64_t k, bool fp8) {
    long min_m=env_i("GGML_CUDA_DEEPGEMM_MIN_M", fp8 ? 1 : 16);
    long min_n=env_i("GGML_CUDA_DEEPGEMM_MIN_N",128);
    long min_k=env_i("GGML_CUDA_DEEPGEMM_MIN_K",128);
    if (min_m <= 0) min_m = fp8 ? 1 : 16;
    if (min_n <= 0) min_n = 128;
    if (min_k <= 0) min_k = 128;
    if (m<min_m || n<min_n || k<min_k) return false;
    // SM90 kernels require Tensor Core/TMA-friendly dimensions. Let plugin make
    // final decision, but avoid obviously bad dispatches and vector decode GEMMs.
    return (k % 16)==0 && (n % 8)==0;
}

static bool grouped_shape_ok(int64_t m_total, int64_t groups, int64_t n, int64_t k, bool fp8) {
    if (m_total <= 0 || groups <= 0) return false;
    const long min_total_m = env_i("GGML_CUDA_DEEPGEMM_GROUPED_MIN_M", 1);
    const long min_n = env_i("GGML_CUDA_DEEPGEMM_MIN_N", 128);
    const long min_k = env_i("GGML_CUDA_DEEPGEMM_MIN_K", 128);
    if (m_total < std::max<long>(1, min_total_m) || n < min_n || k < min_k) return false;
    if ((k % 16) != 0 || (n % 8) != 0) return false;
    if (fp8 && ((k % 128) != 0 || (n % 128) != 0)) return false;

    // The current plugin ABI implements contiguous grouped layout, which is
    // appropriate for prefill.  DeepGEMM's masked grouped kernel is the decode
    // target; until the v2 GPU-mask ABI lands, do not accidentally route tiny
    // decode batches through CPU layout construction + 128-row padding.
    const int64_t avg_m = (m_total + groups - 1) / groups;
    if (avg_m < 8 && !env_i("GGML_CUDA_DEEPGEMM_ALLOW_CONTIGUOUS_DECODE", 0)) return false;
    return true;
}

static uint64_t shape_key(int device, int64_t g, int64_t m, int64_t n, int64_t k, int wd, int ad, int dd) {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](uint64_t x) { h ^= x; h *= 1099511628211ull; };
    mix((uint64_t) device); mix((uint64_t) g); mix((uint64_t) m); mix((uint64_t) n); mix((uint64_t) k);
    mix((uint64_t) wd); mix((uint64_t) ad); mix((uint64_t) dd);
    return h;
}

static void r31_grouped_sync(cudaStream_t stream, const char * where) {
    const char * mode = std::getenv("GGML_CUDA_DEEPGEMM_SYNC_GROUPED");
    if (!mode || !*mode || std::strcmp(mode, "0") == 0 || std::strcmp(mode, "off") == 0) {
        return;
    }
    static std::atomic<uint64_t> calls{0};
    const uint64_t call = calls.fetch_add(1, std::memory_order_relaxed) + 1;
    const uint64_t limit = (uint64_t) std::max<long>(
            0, env_i("GGML_CUDA_DEEPGEMM_SYNC_GROUPED_LIMIT", 0));
    if (limit && call > limit) return;

    cudaError_t rc = cudaSuccess;
    if (std::strcmp(mode, "device") == 0) {
        rc = cudaDeviceSynchronize();
    } else {
        rc = cudaStreamSynchronize(stream);
    }
    std::fprintf(stderr,
            "R31_GROUPED_SYNC call=%llu where=%s mode=%s rc=%d\n",
            (unsigned long long) call, where ? where : "?", mode, (int) rc);
    std::fflush(stderr);
    if (rc != cudaSuccess) {
        GGML_ABORT("R31 grouped synchronization failed");
    }
}

static bool stream_capture_allows(cudaStream_t stream, uint64_t caps, bool warmed) {
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    cudaError_t rc = cudaStreamIsCapturing(stream, &capture);
    if (rc != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (capture == cudaStreamCaptureStatusNone) return true;
    // DeepGEMM is JIT-based. Never compile/allocate on a capture path. A shape
    // may participate in a CUDA graph only after a successful ordinary launch
    // and only if the adapter explicitly claims graph safety.
    return warmed && (caps & GGML_DG_CAP_CUDA_GRAPH);
}

static void announce_once(const ggml_deepgemm_api_v1 * api) {
    bool expected = false;
    if (state().announced.compare_exchange_strong(expected, true)) {
        GGML_LOG_INFO("DeepGEMM dispatch active: %s %s (automatic safe fallback enabled)\n",
                api && api->implementation_name ? api->implementation_name : "unknown",
                api && api->implementation_version ? api->implementation_version : "");
    }
}
} // namespace

bool ggml_cuda_deepgemm_compiled() {
#ifdef GGML_CUDA_DEEPGEMM
    return true;
#else
    return false;
#endif
}

bool ggml_cuda_deepgemm_available(int device) {
    std::lock_guard<std::mutex> g(state().mu);
    return init_device_locked(device);
}
bool ggml_cuda_deepgemm_available_explicit(int device) {
    deepgemm_explicit_scope explicit_scope;
    bool ok = false;
    std::string status;
    {
        std::lock_guard<std::mutex> g(state().mu);
        ok = init_device_locked(device);
        status = state().status;
    }
    static std::atomic<uint64_t> calls{0};
    const uint64_t call = calls.fetch_add(1, std::memory_order_relaxed) + 1;
    if (call <= 64) {
        GGML_LOG_INFO("R23_DG_AVAILABLE call=%" PRIu64 " device=%d ok=%d backend=%s promote=%s status=%s\n",
                call, device, (int) ok,
                std::getenv("GGML_CUDA_GEMM_BACKEND") ? std::getenv("GGML_CUDA_GEMM_BACKEND") : "(unset)",
                std::getenv("GGML_CUDA_DEEPGEMM_PROMOTE") ? std::getenv("GGML_CUDA_DEEPGEMM_PROMOTE") : "(unset)",
                status.c_str());
    }
    return ok;
}
const char * ggml_cuda_deepgemm_status() {
    std::lock_guard<std::mutex> g(state().mu);
    load_locked();
    return state().status.c_str();
}

bool ggml_cuda_deepgemm_dense(ggml_backend_cuda_context & ctx,const ggml_tensor * w,const ggml_tensor * a,ggml_tensor * d) {
    if (!policy_enabled()) { reject_once("dense-policy", "DeepGEMM policy disabled"); return false; }
    if (!w || !a || !d) { reject_once("dense-null", "null tensor argument"); return false; }
    if (!ggml_is_contiguous(w) || !ggml_is_contiguous(a) || !ggml_is_contiguous(d)) { reject_once("dense-noncontiguous", "non-contiguous tensor"); return false; }
    if (w->ne[2]!=1 || w->ne[3]!=1) { reject_once("dense-weight-rank", "dense weight must be 2-D"); return false; }

    // GGML may represent a batch as ne[1]xne[2]xne[3]. DeepGEMM sees a
    // contiguous flat M dimension; preserve the original result shape in GGML.
    const int64_t k=w->ne[0], n=w->ne[1], m=ggml_nrows(a);
    if (a->ne[0]!=k || d->ne[0]!=n || ggml_nrows(d)!=m) { reject_once("dense-shape-mismatch", "input/output shape mismatch"); return false; }

    int wd=dtype(w->type), ad=dtype(a->type), dd=dtype(d->type);
    const void * weight_ptr=w->data;
    const float * weight_scale=nullptr;
    uint64_t flags=0;
    bool promoted=false;

    // Only BF16 has a layout compatible with the plugin as-is.  GGML F8 is a
    // scaled QK_F8 block format, not raw DeepGEMM E4M3, so it must repack too.
    bool fp8 = false;
    if (ggml_scaled_f8(w->type) || wd != GGML_DG_DTYPE_BF16) {
        ggml_cuda_deepgemm_promoted_weight pw{};
        if (!ggml_cuda_deepgemm_promote_weight(ctx,w,m,&pw)) { reject_once("dense-promote", "weight promotion/repack failed or budget rejected"); return false; }
        wd=dtype(pw.type);
        if (wd<0) { reject_once("dense-promoted-dtype", "promoted weight dtype unsupported"); return false; }
        weight_ptr=pw.data;
        weight_scale=pw.scale;
        promoted=true;
        fp8=wd==GGML_DG_DTYPE_F8_E4M3 || wd==GGML_DG_DTYPE_F8_E5M2;
        flags |= GGML_DG_FLAG_PROMOTED_WEIGHT;
        if (fp8 && weight_scale) flags |= GGML_DG_FLAG_WEIGHT_SCALE_128X128;
    }
    if (ad<0 || dd<0 || !(fp8 || wd==GGML_DG_DTYPE_BF16)) { reject_once("dense-dtype", "unsupported input/output/weight dtype combination"); return false; }
    if (!shape_ok(m,n,k,fp8)) { reject_once("dense-shape-threshold", "shape below DeepGEMM threshold/alignment"); return false; }

    const ggml_deepgemm_api_v1 * api=nullptr;
    uint64_t caps=0;
    const uint64_t key = shape_key(ctx.device, 1, m, n, k, wd, ad, dd);
    bool warmed=false;
    {
        std::lock_guard<std::mutex> g(state().mu);
        if (!init_device_locked(ctx.device)) { state().fallbacks++; reject_once("dense-device-init", state().status); return false; }
        api=state().api;
        caps=api->capabilities ? api->capabilities(ctx.device) : 0;
        if (fp8 ? !(caps & GGML_DG_CAP_DENSE_FP8) : !(caps & GGML_DG_CAP_DENSE_BF16)) { state().fallbacks++; reject_once("dense-capability", fp8 ? "adapter lacks dense FP8 capability" : "adapter lacks dense BF16 capability"); return false; }
        warmed = state().warmed_dense.count(key) != 0;
    }
    if (!stream_capture_allows(ctx.stream(), caps, warmed)) { state().fallbacks++; reject_once("dense-stream-capture", "CUDA stream capture forbids cold/JIT dispatch"); return false; }

    // DeepGEMM FP8 kernels require FP8 activations. GGML MUL_MAT usually feeds
    // F32 activations, so only dispatch if the adapter explicitly advertises
    // its fused/input-quantization path. This prevents silently treating F32 as
    // FP8, a correctness bug in early prototypes.
    if (fp8 && !(ad==GGML_DG_DTYPE_F8_E4M3 || ad==GGML_DG_DTYPE_F8_E5M2)) {
        if (!(caps & GGML_DG_CAP_FP8_INPUT_QUANT)) { reject_once("dense-input-quant-cap", "FP8 weights require input quantization capability"); return false; }
        flags |= GGML_DG_FLAG_QUANTIZE_INPUT_FP8;
    }

    ggml_deepgemm_dense_desc x{};
    x.weight=weight_ptr; x.input=a->data; x.output=d->data;
    x.weight_scale=weight_scale;
    x.m=m; x.n=n; x.k=k; x.lda=k; x.ldb=k; x.ldd=n;
    x.weight_dtype=wd; x.input_dtype=ad; x.output_dtype=dd;
    x.cuda_stream=(void*)ctx.stream(); x.flags=flags;
    const int rc=api->dense(&x);
    if (rc==0) {
        { std::lock_guard<std::mutex> g(state().mu); state().warmed_dense.insert(key); }
        state().dense_hits++;
        announce_once(api);
        return true;
    }
    state().fallbacks++;
    if (log_rejects_enabled()) {
        const char * err = api->last_error ? api->last_error() : nullptr;
        reject_once("dense-plugin", std::string("plugin rejected dispatch") + (err && *err ? std::string(": ") + err : std::string()));
    }
    return false;
}


bool ggml_cuda_deepgemm_dense_explicit(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w,
        const ggml_tensor * a,
        ggml_tensor * d) {
    deepgemm_explicit_scope explicit_scope;
    static std::atomic<uint64_t> calls{0};
    const uint64_t call = calls.fetch_add(1, std::memory_order_relaxed) + 1;
    if (call <= 64) {
        GGML_LOG_INFO("R23_DENSE_EXPLICIT_ENTER call=%" PRIu64
                      " w=%s wt=%s W=[%lld,%lld] a=%s at=%s M=%lld"
                      " d=%s dt=%s backend=%s promote=%s\n",
                call,
                w ? w->name : "(null)", w ? ggml_type_name(w->type) : "(null)",
                w ? (long long)w->ne[0] : -1LL, w ? (long long)w->ne[1] : -1LL,
                a ? a->name : "(null)", a ? ggml_type_name(a->type) : "(null)",
                a ? (long long)ggml_nrows(a) : -1LL,
                d ? d->name : "(null)", d ? ggml_type_name(d->type) : "(null)",
                std::getenv("GGML_CUDA_GEMM_BACKEND") ? std::getenv("GGML_CUDA_GEMM_BACKEND") : "(unset)",
                std::getenv("GGML_CUDA_DEEPGEMM_PROMOTE") ? std::getenv("GGML_CUDA_DEEPGEMM_PROMOTE") : "(unset)");
    }
    const bool ok = ggml_cuda_deepgemm_dense(ctx, w, a, d);
    if (call <= 64) {
        GGML_LOG_INFO("R23_DENSE_EXPLICIT_EXIT call=%" PRIu64 " ok=%d status=%s\n",
                call, (int)ok, ggml_cuda_deepgemm_status());
    }
    return ok;
}

bool ggml_cuda_deepgemm_grouped_sorted(ggml_backend_cuda_context & ctx,const ggml_tensor * w,const void * a,ggml_type at,void * d,ggml_type dt,const int32_t * counts,const int32_t * bounds_device,int32_t max_m_hint,int64_t g,int64_t m,int64_t n,int64_t k,cudaStream_t stream) {
    if (!policy_enabled()) { reject_once("grouped-policy", "DeepGEMM policy disabled"); return false; }
    if (!w || !a || !d || (!counts && !bounds_device)) { reject_once("grouped-null", "null grouped argument/routing metadata"); return false; }
    if (bounds_device && max_m_hint <= 0) { reject_once("grouped-device-bounds", "device bounds require max-M hint"); return false; }
    if (!ggml_is_contiguous(w)) { reject_once("grouped-noncontiguous-weight", "expert weight tensor is non-contiguous"); return false; }

    int wd=dtype(w->type), ad=dtype(at), dd=dtype(dt);
    const void * weight_ptr=w->data;
    const float * weight_scales=nullptr;
    uint64_t flags=0;
    bool promoted=false;

    // Production quantized-MoE prefill: never materialize the full 256-expert
    // bank.  mm_ids_helper has already produced full-model prefix bounds on
    // device.  Walk a fixed number of contiguous experts at a time, convert
    // only routed experts in that range directly into one reusable raw-E4M3
    // tile, and invoke masked DeepGEMM with the corresponding bounds subspan.
    // Offsets remain absolute into sorted_input/sorted_output, so no host
    // routing pass or compact-output stitch is required.
    const char * r25_oracle_env = std::getenv("LLAMA_H200_DG_GROUPED_BF16_ORACLE");
    const bool r25_bf16_oracle =
            r25_oracle_env && *r25_oracle_env && std::atoi(r25_oracle_env) != 0 &&
            std::strcmp(w->name, "blk.3.ffn_gate_exps.weight.hot") == 0;
    const char * r31_cold_bf16_env = std::getenv("LLAMA_H200_COLD_BF16_ORACLE");
    const bool r31_cold_bf16_oracle =
            r31_cold_bf16_env && *r31_cold_bf16_env &&
            std::atoi(r31_cold_bf16_env) != 0 &&
            std::strcmp(w->name, "h200.stage.hot") == 0;
    const bool grouped_bf16_oracle = r25_bf16_oracle || r31_cold_bf16_oracle;
    if (r25_bf16_oracle) {
        std::fprintf(stderr,
                "R25_GROUPED_BF16_ORACLE weight=%s wt=%s g=%lld m=%lld n=%lld k=%lld\n",
                w->name, ggml_type_name(w->type),
                (long long)g, (long long)m, (long long)n, (long long)k);
        std::fflush(stderr);
    }

    const char * r30_direct_env = std::getenv("GGML_CUDA_DEEPGEMM_DIRECT_TILED");
    const bool r30_direct_tiled =
            !r30_direct_env || !*r30_direct_env || std::atoi(r30_direct_env) != 0;
    if (bounds_device && dtype(w->type) < 0 && ggml_is_quantized(w->type) &&
            !grouped_bf16_oracle && r30_direct_tiled) {
        if (ad < 0 || dd < 0) { reject_once("grouped-tile-dtype", "unsupported activation/output dtype"); return false; }
        if ((k % 128) || (n % 128)) { reject_once("grouped-tile-align", "quantized tiled DG requires N,K divisible by 128"); return false; }

        const ggml_deepgemm_api_v1 * api = nullptr;
        uint64_t caps = 0;
        {
            std::lock_guard<std::mutex> lk(state().mu);
            if (!init_device_locked(ctx.device)) { state().fallbacks++; reject_once("grouped-tile-init", state().status); return false; }
            api = state().api;
            caps = api->capabilities ? api->capabilities(ctx.device) : 0;
        }
        if (!(caps & GGML_DG_CAP_GROUPED_FP8) || !(caps & GGML_DG_CAP_FP8_INPUT_QUANT)) {
            state().fallbacks++; reject_once("grouped-tile-cap", "adapter lacks masked grouped FP8/input-quant capability"); return false;
        }

        int tile_groups = (int) env_i("GGML_CUDA_DEEPGEMM_TILE_GROUPS", 32);
        tile_groups = (int) std::max<int64_t>(1, std::min<int64_t>(64, std::min<int64_t>(tile_groups, g)));
        for (int64_t base = 0; base < g; base += tile_groups) {
            const int32_t tg = (int32_t) std::min<int64_t>(tile_groups, g - base);
            ggml_cuda_deepgemm_promoted_weight pw{};
            if (!ggml_cuda_deepgemm_promote_weight_transient_tile(
                    ctx, w, (int32_t)base, tg, bounds_device, &pw)) {
                state().fallbacks++; reject_once("grouped-tile-convert", "direct quant->E4M3 expert-tile conversion failed"); return false;
            }
            const uint64_t key = shape_key(ctx.device, tg, max_m_hint, n, k,
                    GGML_DG_DTYPE_F8_E4M3, ad, dd);
            bool warmed = false;
            { std::lock_guard<std::mutex> lk(state().mu); warmed = state().warmed_grouped.count(key) != 0; }
            if (!stream_capture_allows(stream, caps, warmed)) {
                state().fallbacks++; reject_once("grouped-tile-capture", "tiled grouped dispatch not warm/graph-safe"); return false;
            }

            ggml_deepgemm_grouped_desc x{};
            x.weights = pw.data;
            x.weight_scales = pw.scale;
            x.input = a;
            x.output = d;
            x.expert_bounds_device = bounds_device + base;
            x.max_tokens_per_expert_hint = max_m_hint;
            x.groups = tg;
            // Device bounds carry exact counts/absolute offsets. m_total is
            // only an expected-M tuning hint in this adapter mode.
            x.m_total = std::max<int64_t>(1, (m * tg + g - 1) / g);
            x.n = n; x.k = k; x.weight_group_stride = n*k;
            x.weight_dtype = GGML_DG_DTYPE_F8_E4M3;
            x.input_dtype = ad; x.output_dtype = dd; x.cuda_stream = (void *)stream;
            x.flags = GGML_DG_FLAG_PROMOTED_WEIGHT | GGML_DG_FLAG_WEIGHT_SCALE_128X128 | GGML_DG_FLAG_QUANTIZE_INPUT_FP8;
            const int rc = api->grouped(&x);
            if (rc == 0) {
                r31_grouped_sync(stream, "direct-tile");
            }
            if (rc != 0) {
                state().fallbacks++;
                if (log_rejects_enabled()) {
                    const char * err = api->last_error ? api->last_error() : nullptr;
                    reject_once("grouped-tile-plugin", std::string("masked tile rejected") +
                            (err && *err ? std::string(": ") + err : std::string()));
                }
                return false;
            }
            { std::lock_guard<std::mutex> lk(state().mu); state().warmed_grouped.insert(key); }
            state().grouped_hits++;
        }
        announce_once(api);
        return true;
    }

    if (bounds_device && dtype(w->type) < 0 && ggml_is_quantized(w->type)) {
        static std::atomic<uint64_t> r30_policy_calls{0};
        const uint64_t pc = r30_policy_calls.fetch_add(1, std::memory_order_relaxed) + 1;
        if (pc <= 128) {
            std::fprintf(stderr,
                    "R30_DIRECT_TILE_POLICY call=%llu weight=%s direct_tiled=%d groups=%lld m=%lld max_m=%d\n",
                    (unsigned long long)pc, w->name, (int)r30_direct_tiled,
                    (long long)g, (long long)m, (int)max_m_hint);
            std::fflush(stderr);
        }
    }

    if (r31_cold_bf16_oracle) {
        std::fprintf(stderr,
                "R31_COLD_BF16_ORACLE_ENTER weight=%s groups=%lld m=%lld n=%lld k=%lld max_m=%d\n",
                w->name, (long long)g, (long long)m, (long long)n,
                (long long)k, (int)max_m_hint);
        std::fflush(stderr);
    }

    bool fp8=false;
    static std::mutex grouped_transient_mu;
    std::unique_lock<std::mutex> grouped_transient_lock;
    // As in dense dispatch, GGML F8 must be explicitly repacked; direct F8
    // pointer use would interpret inline QK_F8 scales as FP8 data.
    if (ggml_scaled_f8(w->type) || wd != GGML_DG_DTYPE_BF16) {
        ggml_cuda_deepgemm_promoted_weight pw{};
        // Prefill walks every MoE layer. Persistently promoting each layer's
        // grouped bank recreates the v1c HBM failure, so use one bounded
        // per-stream transient FP8 workspace by default. The dispatch mutex is
        // intentionally held until the plugin has enqueued its GEMM: the
        // workspace may then be safely reused in the same stream order.
        const bool transient = env_i("GGML_CUDA_DEEPGEMM_GROUPED_TRANSIENT", 1) != 0;
        bool promoted_ok = false;
        if (r31_cold_bf16_oracle) {
            grouped_transient_lock = std::unique_lock<std::mutex>(grouped_transient_mu);
            promoted_ok = ggml_cuda_deepgemm_promote_weight_transient_bf16_oracle(ctx,w,&pw);
        } else if (transient) {
            grouped_transient_lock = std::unique_lock<std::mutex>(grouped_transient_mu);
            promoted_ok = ggml_cuda_deepgemm_promote_weight_transient(ctx,w,&pw);
        } else {
            promoted_ok = ggml_cuda_deepgemm_promote_weight(ctx,w,std::max<int64_t>(m/g,1),&pw);
        }
        if (!promoted_ok) { reject_once("grouped-promote", "expert weight transient/persistent promotion failed or budget rejected"); return false; }
        wd=dtype(pw.type);
        if (wd<0) { reject_once("grouped-promoted-dtype", "promoted expert dtype unsupported"); return false; }
        weight_ptr=pw.data;
        weight_scales=pw.scale;
        promoted=true;
        fp8=wd==GGML_DG_DTYPE_F8_E4M3||wd==GGML_DG_DTYPE_F8_E5M2;
        flags |= GGML_DG_FLAG_PROMOTED_WEIGHT;
        if (fp8 && weight_scales) flags |= GGML_DG_FLAG_WEIGHT_SCALE_128X128;
    }
    if(ad<0||dd<0 || !(fp8 || wd==GGML_DG_DTYPE_BF16)) { reject_once("grouped-dtype", "unsupported grouped input/output/weight dtype combination"); return false; }
    if(!grouped_shape_ok(m,g,n,k,fp8)) {
        const int64_t avg_m = g > 0 ? (m + g - 1) / g : 0;
        reject_once("grouped-shape-threshold", "shape/alignment rejected: g=" + std::to_string(g) + " m=" + std::to_string(m) + " avg_m=" + std::to_string(avg_m) + " n=" + std::to_string(n) + " k=" + std::to_string(k));
        return false;
    }

    const ggml_deepgemm_api_v1 * api=nullptr;
    uint64_t caps=0;
    const uint64_t key=shape_key(ctx.device,g,m,n,k,wd,ad,dd);
    bool warmed=false;
    {
        std::lock_guard<std::mutex> lk(state().mu);
        if(!init_device_locked(ctx.device)) { state().fallbacks++; reject_once("grouped-device-init", state().status); return false; }
        api=state().api;
        caps=api->capabilities?api->capabilities(ctx.device):0;
        if(fp8 ? !(caps&GGML_DG_CAP_GROUPED_FP8) : !(caps&GGML_DG_CAP_GROUPED_BF16)) { state().fallbacks++; reject_once("grouped-capability", fp8 ? "adapter lacks grouped FP8 capability" : "adapter lacks grouped BF16 capability"); return false; }
        warmed=state().warmed_grouped.count(key)!=0;
    }
    if (!stream_capture_allows(stream,caps,warmed)) { state().fallbacks++; reject_once("grouped-stream-capture", "CUDA stream capture forbids cold/JIT grouped dispatch"); return false; }

    if (fp8 && !(ad==GGML_DG_DTYPE_F8_E4M3 || ad==GGML_DG_DTYPE_F8_E5M2)) {
        if (!(caps & GGML_DG_CAP_FP8_INPUT_QUANT)) { state().fallbacks++; reject_once("grouped-input-quant-cap", "FP8 grouped weights require input quantization capability"); return false; }
        flags |= GGML_DG_FLAG_QUANTIZE_INPUT_FP8;
    }

    ggml_deepgemm_grouped_desc x{};
    x.weights=weight_ptr; x.weight_scales=weight_scales; x.input=a; x.output=d;
    x.tokens_per_expert_host=counts; x.expert_bounds_device=bounds_device;
    x.max_tokens_per_expert_hint=max_m_hint;
    x.groups=g; x.m_total=m; x.n=n; x.k=k; x.weight_group_stride=n*k;
    x.weight_dtype=wd; x.input_dtype=ad; x.output_dtype=dd; x.cuda_stream=(void*)stream; x.flags=flags;
    const int rc=api->grouped(&x);
    if (rc==0) {
        r31_grouped_sync(stream, "generic");
        { std::lock_guard<std::mutex> lk(state().mu); state().warmed_grouped.insert(key); }
        state().grouped_hits++;
        announce_once(api);
        return true;
    }
    state().fallbacks++;
    if (log_rejects_enabled()) {
        const char * err = api->last_error ? api->last_error() : nullptr;
        reject_once("grouped-plugin", std::string("plugin rejected grouped dispatch") + (err && *err ? std::string(": ") + err : std::string()));
    }
    return false;
}

bool ggml_cuda_deepgemm_grouped_sorted_explicit(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w,
        const void * a,
        ggml_type at,
        void * d,
        ggml_type dt,
        const int32_t * counts,
        const int32_t * bounds_device,
        int32_t max_m_hint,
        int64_t g,
        int64_t m,
        int64_t n,
        int64_t k,
        cudaStream_t stream) {
    deepgemm_explicit_scope explicit_scope;
    static std::atomic<uint64_t> calls{0};
    const uint64_t call = calls.fetch_add(1, std::memory_order_relaxed) + 1;
    if (call <= 128) {
        GGML_LOG_INFO("R23_GROUPED_EXPLICIT_ENTER call=%" PRIu64
                      " w=%s wt=%s g=%lld m=%lld n=%lld k=%lld max_m=%d"
                      " at=%s dt=%s bounds=%d backend=%s promote=%s\n",
                call, w ? w->name : "(null)", w ? ggml_type_name(w->type) : "(null)",
                (long long)g, (long long)m, (long long)n, (long long)k, (int)max_m_hint,
                ggml_type_name(at), ggml_type_name(dt), bounds_device != nullptr,
                std::getenv("GGML_CUDA_GEMM_BACKEND") ? std::getenv("GGML_CUDA_GEMM_BACKEND") : "(unset)",
                std::getenv("GGML_CUDA_DEEPGEMM_PROMOTE") ? std::getenv("GGML_CUDA_DEEPGEMM_PROMOTE") : "(unset)");
    }
    const bool ok = ggml_cuda_deepgemm_grouped_sorted(
        ctx, w, a, at, d, dt, counts, bounds_device, max_m_hint, g, m, n, k, stream);
    if (call <= 128) {
        GGML_LOG_INFO("R23_GROUPED_EXPLICIT_EXIT call=%" PRIu64 " ok=%d status=%s\n",
                call, (int)ok, ggml_cuda_deepgemm_status());
    }
    return ok;
}

