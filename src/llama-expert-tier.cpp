#include "llama-expert-tier.h"

#include "llama-impl.h"
#include "llama-model.h"
#include "llama-kernel-atlas.h"

#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include "ggml-expert-cold.h"

#include "llama-expert-stager.h"

#include "../common/numa-affinity.h"

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cinttypes>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <queue>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include <cerrno>
#include <climits>
#include <fstream>
#include <sstream>
#include <sys/mman.h>
#include <unistd.h>

#if !defined(_WIN32)
#include <sys/mman.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/stat.h>
#else
#define NOMINMAX
#include <malloc.h>
#include <intrin.h>
#include <windows.h>
#include <BaseTsd.h> // SSIZE_T
typedef SSIZE_T ssize_t; // POSIX type not provided on Windows
#endif

// expert tiering hooks live in the CPU backend (ggml-cpu.c). Under
// GGML_BACKEND_DL the backend is a runtime-loaded .so, so libllama cannot
// link the setters directly; resolve them once from the backend registry
// (same pattern as llama-context.cpp for ggml_backend_cpu_set_threadpool).
typedef void (*moe_predict_hook_fn)(const ggml_tensor *, const ggml_tensor *);
typedef const char * (*moe_addr_hook_fn)(const void *, int64_t, const char *);
typedef const char * (*moe_fast_weight_hook_fn)(const void *, int64_t, int *);

typedef void (*moe_set_predict_fn)(moe_predict_hook_fn);
typedef void (*moe_set_addr_fn)(moe_addr_hook_fn);
typedef void (*moe_set_fast_weight_fn)(moe_fast_weight_hook_fn);
typedef void (*moe_set_route_fn)(FILE *, int);
typedef uint64_t (*moe_timer_fn)(void);

static moe_set_predict_fn g_fn_predict = NULL;
static moe_set_addr_fn    g_fn_probe   = NULL;
static moe_set_addr_fn    g_fn_fetch   = NULL;
static moe_set_fast_weight_fn g_fn_fast_weight = NULL;
static moe_set_route_fn   g_fn_route   = NULL;
static moe_timer_fn       g_fn_timer   = NULL;
static moe_timer_fn       g_fn_moe_cold_calls = NULL;
static moe_timer_fn       g_fn_mmid_cold_calls = NULL;

static void tier_resolve_moe_hooks(void) {
    if (g_fn_predict) {
        return;
    }
    ggml_backend_t backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!backend_cpu) {
        return;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(backend_cpu);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (!reg) {
        return;
    }
    g_fn_predict = (moe_set_predict_fn) ggml_backend_reg_get_proc_address(reg, "ggml_set_moe_predict_hook");
    g_fn_probe   = (moe_set_addr_fn)    ggml_backend_reg_get_proc_address(reg, "ggml_set_moe_probe_hook");
    g_fn_fetch   = (moe_set_addr_fn)    ggml_backend_reg_get_proc_address(reg, "ggml_set_moe_fetch_hook");
    g_fn_fast_weight = (moe_set_fast_weight_fn) ggml_backend_reg_get_proc_address(reg, "ggml_set_moe_fast_weight_hook");
    g_fn_route   = (moe_set_route_fn)   ggml_backend_reg_get_proc_address(reg, "ggml_set_route_trace");
    g_fn_timer   = (moe_timer_fn)       ggml_backend_reg_get_proc_address(reg, "ggml_moe_cold_timer_us");
    g_fn_moe_cold_calls = (moe_timer_fn) ggml_backend_reg_get_proc_address(reg, "ggml_moe_cold_call_count");
    g_fn_mmid_cold_calls = (moe_timer_fn) ggml_backend_reg_get_proc_address(reg, "ggml_mul_mat_id_cold_call_count");
}

#define MOE_PREDICT_HOOK(fn)   do { if (g_fn_predict) g_fn_predict((fn)); } while (0)
#define MOE_PROBE_HOOK(fn)     do { if (g_fn_probe)   g_fn_probe((fn));   } while (0)
#define MOE_FETCH_HOOK(fn)     do { if (g_fn_fetch)   g_fn_fetch((fn));   } while (0)
#define MOE_FAST_WEIGHT_HOOK(fn) do { if (g_fn_fast_weight) g_fn_fast_weight((fn)); } while (0)
#define MOE_ROUTE_HOOK(f, n)   do { if (g_fn_route)   g_fn_route((f), (n)); } while (0)
#define MOE_TIMER_HOOK()       (g_fn_timer ? g_fn_timer() : 0)
#define MOE_COLD_CALLS_HOOK()  (g_fn_moe_cold_calls ? g_fn_moe_cold_calls() : 0)
#define MMID_COLD_CALLS_HOOK() (g_fn_mmid_cold_calls ? g_fn_mmid_cold_calls() : 0)

// portable atomic access to single i32s inside plain buffers (lut_host must
// stay a plain i32 vector: it is uploaded wholesale into the GPU lut tensor)
static inline int32_t tier_atomic_load_i32(const int32_t * p) {
#if defined(_MSC_VER)
    return _InterlockedExchangeAdd((volatile long *) p, 0);
#else
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
#endif
}

static inline void tier_atomic_store_i32(int32_t * p, int32_t v) {
#if defined(_MSC_VER)
    _InterlockedExchange((volatile long *) p, (long) v);
#else
    __atomic_store_n(p, v, __ATOMIC_RELEASE);
#endif
}

// tier status must print at default verbosity; libllama INFO requires -v
#define TIER_LOG(...) fprintf(stderr, __VA_ARGS__)

// Forward declarations for NUMA and staging (defined later in file)
extern "C" {
#include "../common/numa-affinity.h"
}

// NUMA globals (defined later, used by tier_numa_alloc and tier_get_layer_numa_node)
static llama_cpu_topology g_numa_topo = {};
static bool g_numa_initialized = false;
static int g_numa_policy = LLAMA_CPU_POLICY_NUMA_LOCAL;

// page hints on mmap'd source weights: drop = free the file-backed pages of a
// GPU-resident expert (bytes refault from the model file on next touch).
// never call on malloc'd buffers - DONTNEED would zero anonymous pages.
static void tier_madvise(const void * p, size_t len, bool drop) {
#if !defined(_WIN32)
    static const long page = sysconf(_SC_PAGESIZE);
    const uintptr_t a = (uintptr_t) p & ~(uintptr_t) (page - 1);
    const uintptr_t b = ((uintptr_t) p + len + page - 1) & ~(uintptr_t) (page - 1);
    if (b > a) {
        madvise((void *) a, b - a, drop ? MADV_DONTNEED : MADV_WILLNEED);
    }
#else
    (void) p; (void) len; (void) drop;
#endif
}

// NUMA-aware allocation helper: allocate aligned memory on specified NUMA node
// Returns nullptr on failure or if NUMA is not initialized
static void * tier_numa_alloc(size_t align, size_t bytes, int numa_node) {
    if (!g_numa_initialized || !g_numa_topo.valid || bytes == 0) {
        void * p = nullptr;
#if defined(_WIN32)
        p = _aligned_malloc(bytes, align);
#else
        if (posix_memalign(&p, align, bytes) != 0) {
            p = nullptr;
        }
#endif
        return p;
    }

    // Clamp numa_node to valid range
    if (numa_node < 0 || numa_node >= g_numa_topo.n_nodes) {
        numa_node = 0;
    }

    void * p = nullptr;
#if defined(_WIN32)
    p = _aligned_malloc(bytes, align);
#else
    if (posix_memalign(&p, align, bytes) != 0) {
        p = nullptr;
    }
#endif
    if (!p) {
        return nullptr;
    }

    // Bind memory to NUMA node if policy requires it
    if (g_numa_policy >= LLAMA_CPU_POLICY_NUMA_BIND) {
        if (llama_cpu_mbind(p, bytes, numa_node) != 0) {
            TIER_LOG("%s: mbind failed for %zu bytes on node %d, falling back to default policy\n",
                    __func__, bytes, numa_node);
        }
    }

    return p;
}

// Determine preferred NUMA node for a given layer
// Uses GPU-to-NUMA mapping if available, otherwise returns first node
static int tier_get_layer_numa_node(int layer_idx, int n_layers) {
    if (!g_numa_initialized || !g_numa_topo.valid) {
        return 0;
    }
    if (g_numa_topo.n_nodes <= 1) {
        return 0;
    }

    // Simple round-robin distribution across NUMA nodes for layers
    // In a more sophisticated implementation, we could use layer-to-GPU affinity
    return layer_idx % g_numa_topo.n_nodes;
}

// pread helper: portable persistent read for demand fetch
// POSIX: pread() on a shared read-only fd (thread-safe)
// Windows: ReadFile+OVERLAPPED (compile-guarded, marked UNTESTED)
static int g_pread_fd = -1;
#if defined(_WIN32)
static HANDLE g_pread_handle = INVALID_HANDLE_VALUE;
#endif
static bool g_pread_disabled = false; // KAT failure or mmap-off disables the path

static bool tier_pread_init(const char * path) {
    if (g_pread_disabled) {
        return false;
    }
#if !defined(_WIN32)
    g_pread_fd = open(path, O_RDONLY);
    if (g_pread_fd < 0) {
        TIER_LOG("%s: pread open failed: %s\n", __func__, strerror(errno));
        g_pread_disabled = true;
        return false;
    }
#else
    g_pread_handle = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (g_pread_handle == INVALID_HANDLE_VALUE) {
        TIER_LOG("%s: pread CreateFileA failed\n", __func__);
        g_pread_disabled = true;
        return false;
    }
#endif
    return true;
}

static void tier_pread_close() {
#if !defined(_WIN32)
    if (g_pread_fd >= 0) {
        close(g_pread_fd);
        g_pread_fd = -1;
    }
#else
    if (g_pread_handle != INVALID_HANDLE_VALUE) {
        CloseHandle(g_pread_handle);
        g_pread_handle = INVALID_HANDLE_VALUE;
    }
#endif
}

// pread a list of (offset, size) pairs into dest; returns total bytes read or -1 on error
// coalesces adjacent reads (offset + size == next offset) into a single call
static ssize_t tier_pread_list(void * dest, const std::vector<std::pair<size_t, size_t>> & spans) {
    if (g_pread_disabled || spans.empty()) {
        return -1;
    }
    char * dp = (char *) dest;
    ssize_t total = 0;
    size_t i = 0;
    while (i < spans.size()) {
        size_t off = spans[i].first;
        size_t sz = spans[i].second;
        size_t j = i + 1;
        while (j < spans.size() && spans[j].first == off + sz) {
            sz += spans[j].second;
            j++;
        }
#if !defined(_WIN32)
        ssize_t n = pread(g_pread_fd, dp, sz, off);
        if (n != (ssize_t) sz) {
            return -1;
        }
#else
        OVERLAPPED ov = {};
        ov.Offset = (DWORD) off;
        ov.OffsetHigh = (DWORD) (off >> 32);
        DWORD n = 0;
        if (!ReadFile(g_pread_handle, dp, (DWORD) sz, &n, &ov)) {
            return -1;
        }
        if (n != (DWORD) sz) {
            return -1;
        }
#endif
        dp += sz;
        total += (ssize_t) sz;
        i = j;
    }
    return total;
}

// KAT: pread the first 4 KiB of a host expert tensor, byte-compare vs the
// mmap. offset 0 is unusable: the loader munmaps the metadata fragment after
// load (llama_model_loader::load_all_data), so the header pages are no
// longer backed by the file mapping. the tensor span also validates the
// (data - mmap_base) offset math the fetch path relies on.
static bool tier_pread_kat(const void * tensor_data, size_t file_off) {
    if (g_pread_disabled || !tensor_data) {
        return false;
    }
    const size_t K = 4096;
    char buf[K];
    ssize_t n = tier_pread_list(buf, {{file_off, K}});
    if (n != (ssize_t) K) {
        TIER_LOG("%s: KAT pread failed\n", __func__);
        g_pread_disabled = true;
        return false;
    }
    if (memcmp(buf, tensor_data, K) != 0) {
        TIER_LOG("%s: KAT byte mismatch\n", __func__);
        g_pread_disabled = true;
        return false;
    }
    return true;
}

namespace llama_expert_tier {

static bool env_truthy(const char * key, bool def) {
    const char * e = std::getenv(key);
    if (!e || !*e) return def;
    return std::atoi(e) != 0;
}

static bool r47_enabled() {
    return env_truthy("LLAMA_R47", false);
}

bool h200_engine_enabled() {
    // Fail closed by default so other CUDA/ROCm deployments keep their exact
    // historical graph. The H200 production launcher sets LLAMA_H200_ENGINE=1.
    return env_truthy("LLAMA_H200_ENGINE", false);
}

bool h200_moe_graph_enabled(bool semantically_eligible, int layer_id) {
    return h200_engine_enabled() && semantically_eligible && layer_id >= 0;
}

ggml_tensor * build_h200_moe_routed(ggml_context * ctx, ggml_tensor * x,
        ggml_tensor * ids, int layer_id, int64_t n_out) {
    GGML_ASSERT(h200_engine_enabled());
    return ggml_h200_moe_routed(ctx, x, ids, layer_id, n_out);
}

bool h200_dense_dg_graph_enabled(const ggml_tensor * w) {
    if (!h200_engine_enabled() || !env_truthy("LLAMA_H200_DG_SINGLE_COPY", true) || !w) return false;
    if (w->type != GGML_TYPE_F8_E4M3 && w->type != GGML_TYPE_F8_E5M2) return false;
    if (w->ne[2] != 1 || w->ne[3] != 1 || (w->ne[0] % 128) || (w->ne[1] % 128)) return false;
    if (!w->buffer || !ggml_backend_buffer_is_host(w->buffer)) return false;
    // Expert banks are handled by H200_MOE_ROUTED. Embeddings are gathered, not GEMM'd.
    const std::string n = w->name;
    if (n.find("_exps") != std::string::npos || n.find("token_embd") != std::string::npos) return false;
    return true;
}

ggml_tensor * build_h200_dense_dg(ggml_context * ctx, ggml_tensor * w, ggml_tensor * x) {
    GGML_ASSERT(h200_dense_dg_graph_enabled(w));
    return ggml_h200_dg_matmul(ctx, w, x);
}


// Runtime state machine for prefill/decode memory reprioritization.
// States: IDLE -> PREFILL -> TRANSITION -> DECODE -> (optional) PREFILL for reuse.
// Each state has its own memory profile controlling expert cache, scratch, KV budgets.
enum runtime_state {
    RUNTIME_IDLE,
    RUNTIME_PREFILL,
    RUNTIME_TRANSITION,
    RUNTIME_DECODE,
};

struct runtime_memory_profile {
    // Per-device budgets (in bytes, 0 = use default/auto)
    size_t expert_cache_budget_per_device = 0;
    size_t graph_scratch_budget_per_device = 0;
    size_t kv_budget = 0;
    size_t staging_budget = 0;
    // CPU MoE policy: 0 = off, >0 = number of CPU-MoE layers
    int cpu_moe_count = 0;
    // Batch parameters
    int batch = 0;
    int ubatch = 0;
    int threads = 0;
    int threads_batch = 0;
};

// Global runtime state and profiles
static runtime_state g_runtime_state = RUNTIME_IDLE;
static runtime_memory_profile g_prefill_profile;
static runtime_memory_profile g_decode_profile;

struct store {
    ggml_tensor * w_hot  = nullptr; // [ne0, ne1, n_slots] on GPU, sentinel slot zeroed
    enum ggml_type hot_type = GGML_TYPE_COUNT; // backend execution representation
    size_t canonical_slice_bytes = 0;
    size_t hot_slice_bytes = 0;
    bool hot_converted = false;

    // R4.4.1 strict partial residency:
    // CPU-cold execution must never depend on a GGUF file mapping after
    // materialization. Partial stores own a permanent host backend buffer
    // containing the complete canonical tensor.
    ggml_backend_buffer_t canonical_host_buffer = nullptr;
    void * canonical_host_base = nullptr;
    size_t canonical_host_bytes = 0;
    ggml_tensor * lut    = nullptr; // i32 [n_expert] on GPU: expert -> hot slot | canonical sentinel
    // R4.6.0: route-position-specific LUT. Partial residency historically mapped
    // every cold route to one zero sentinel, creating duplicate IDs inside each
    // token. That forces the slow repeat-safe MMID path on CUDA and permanently
    // selects Vulkan's vector-ID kernel even for large prefill batches.  This LUT
    // maps a cold route at top-k position r to zero slot sentinel+r instead.
    // Real resident experts retain their compact slot. Thus every ID within a
    // token is unique and ordinary fast MMID kernels are semantically valid.
    ggml_tensor * route_lut = nullptr; // i32 [1,n_expert,n_route_sentinels]
    int route_sentinels = 1;
    mutable bool r460_fast_ids_logged = false;
    ggml_tensor * mask   = nullptr; // i32 [n_expert] on CPU: 1 = primary-cold
    ggml_tensor * decode_mask = nullptr; // R4.7: also excludes static remote residents
    ggml_tensor * counts = nullptr; // i32 [n_expert+1] on CPU: selection stats
    ggml_tensor * ptrs   = nullptr; // i64 [n_expert] on CPU: weight source address (pool slot | mmap)
    int  il      = -1;
    int  device_index = -1;
    bool is_down = false;
    bool discardable = false; // mmap-backed and not mlocked: pages may be dropped
    bool poolable    = false; // weights_discardable regardless of LLAMA_EXPERT_MADVISE
    size_t pool_off = 0;      // offset of this tensor's slice within a pool slot
};

// One destination-bound promotion transaction. While active, the hot slot
// is intentionally unreachable from both the old and new expert. The stager
// owns DMA/completion; expert-tier alone publishes residency after completion.
struct pending_promotion {
    bool active = false;
    int slot = -1;
    int expert_new = -1;
    int expert_old = -1;
    llama_expert_stager_slot_id stage_slot = -1;
};

// per-layer grouping for stats and online repin
struct layer_tier {
    int il       = -1;
    int n_expert = 0;
    int device_index = -1;
    size_t expert_bytes = 0; // hot H2D bytes for one expert across all routed matrices
    size_t canonical_expert_bytes = 0; // CPU pool/mmap bytes for one expert
    int n_slots  = 0; // incl. sentinel slot
    int sentinel = 0;
    bool full_resident = false; // all experts resident: identity layout, no cold/sentinel path
    store * sd = nullptr; // store holding the down weight (counts source)
    std::vector<std::pair<const ggml_tensor *, store *>> ws;
    std::vector<int32_t> slot_expert; // [n_slots], -1 = empty
    std::vector<int32_t> lut_host;    // [n_expert]
    std::vector<float>   score;       // [n_expert], cumulative (LLAMA_EXPERT_DECAY)
    std::vector<uint64_t> cum;        // [n_expert], exact counts for persistence
    std::vector<int32_t> dwell;       // [n_slots]
    // Residency value vs quantization importance separation:
    // score[] is residency value (frequency * miss_penalty / bytes).
    // jlens[] is quantization importance (JLens or static heuristic).
    // They must not be conflated: a rare expert can be high-precision but cold.
    std::vector<float>   jlens;       // [n_expert], quantization importance (0.0 = unknown)
    // Segmented cache replacement:
    // slot_state[]: 0 = probationary, 1 = protected (hot set)
    // Protected slots resist eviction unless score drops below protected_threshold.
    std::vector<int32_t> slot_state;  // [n_slots], 0=probationary, 1=protected
    // Prefill vs decode tracking for pollution protection:
    // cum_prefill[e] counts expert usage during large prefill batches.
    // cum_decode[e] counts expert usage during decode batches.
    // Prefill routing statistics and decode routing statistics tracked separately.
    // A 100K-token prefill must not evict the entire stable decode hot set.
    std::vector<uint64_t> cum_prefill; // [n_expert], runtime counts during prefill
    std::vector<uint64_t> cum_decode;  // [n_expert], runtime counts during decode
    // Offline phase-local priors.  GLM-5.2 prefill and decode have materially
    // different hot sets (~39% optimal overlap), so never collapse these into
    // a single ranking.  The priors steer initial placement and online
    // replacement while runtime counters remain exact measurements.
    std::vector<float> prefill_seed;   // [n_expert], normalized 0..1
    std::vector<float> decode_seed;    // [n_expert], normalized 0..1
    // Request-local decode recency. This is intentionally short-lived and
    // complements the permanent phase prior plus transition predictor.
    std::vector<float> decode_recent;  // [n_expert], exponentially decayed request heat
    uint64_t cum_cold = 0, cum_total = 0, cum_graphs = 0;
    // Recent cold-routing pressure. This is deliberately separate from the
    // cumulative counters used for persistence/stats: adaptive replacement
    // should react to current workload drift, not an ancient prompt mix.
    float cold_ewma = 0.0f;
    bool  cold_ewma_initialized = false;
    float routed_m_ewma = 0.0f; // selected-token rows per active expert, phase-local workload proxy
    // RAM pool: slot = one expert across all tiered tensors of this layer
    char * pool = nullptr;
    size_t pool_slot_bytes = 0;
    int    n_pool_slots = 0;
    std::vector<int32_t> pool_slot_expert; // [n_pool_slots], -1 = empty
    std::vector<int32_t> pool_dwell;       // [n_pool_slots]
    // residency contract: 0 free / 1 filling / 2 ready / 3 resident.
    // the update() window owns FREE/READY/RESIDENT transitions; the prefetch
    // worker only claims FREE->FILLING->READY mid-step (atomic CAS).
    std::unique_ptr<std::atomic<int32_t>[]> pool_slot_state; // [n_pool_slots]
    std::unique_ptr<std::atomic<int32_t>[]> pool_lut;        // [n_expert], -1 = not pooled
    // spec pool (prefetch): worker-only cache for predicted experts, probe-served
    char * poolB = nullptr;
    int    n_slotsB = 0;
    std::vector<int32_t> ownersB;                // [n_slotsB], -1 = empty
    std::unique_ptr<std::atomic<int32_t>[]> stateB; // [n_slotsB] 0 free/1 filling/2 ready/3 resident
    std::unique_ptr<std::atomic<int32_t>[]> lutB;   // [n_expert], -1 = not in B
    std::unique_ptr<std::atomic<int64_t>[]> lastB;  // [n_slotsB] last-predicted step
    // GPU staging: async transfer of cold expert weights from CPU pool to GPU.
    // Implements double-buffered staging (transfer(next) || compute(current)).
    llama_expert_stager * stager = nullptr;
    pending_promotion pending;

    // Opaque CUDA-side fused cold-MoE registration.  The handle is graph-safe:
    // it refers to host pointer tables/masks owned for model lifetime, while the
    // CUDA backend owns bounded reusable staging/workspace.
    int64_t gpu_cold_handle = 0;
    bool gpu_cold_attempted = false;
    bool h200_registered = false;
    // Optional UVA mapped-medium pointers, filled after the RAM medium tier is
    // allocated. They are device aliases, not host virtual addresses.
    std::vector<uint64_t> mapped_gate_device;
    std::vector<uint64_t> mapped_up_device;
    std::vector<uint64_t> mapped_down_device;
    const ggml_tensor * gate_src = nullptr;
    const ggml_tensor * up_src   = nullptr;
    const ggml_tensor * down_src = nullptr;
    uint64_t mapped_pool_device_base = 0;
    size_t mapped_pool_bytes = 0;
    bool mapped_pool_registered = false;
};

// Forward declarations for staging functions (defined later in file)
static llama_expert_stager * create_stager_for_device(
    ggml_backend_dev_t dev, size_t max_slot_bytes, int max_slots);
static bool stage_expert_to_gpu(layer_tier & L, int hot_slot, int expert);
static void publish_pending_promotion(layer_tier & L);
static void cleanup_stagers();

// Global stagers per device tier
static std::vector<llama_expert_stager *> g_device_stagers;

static int  g_S        = 16;
static int  g_tmax     = 16;
static bool g_adapt    = false;

// Online adaptation currently promotes experts with synchronous backend
// tensor copies. Keep score collection at full frequency, but heavily
// amortize actual repins so decode cannot trigger a multi-layer H2D storm.
static int   g_adapt_interval        = 128;
static int   g_adapt_warmup          = 128;
static int   g_adapt_min_dwell       = 64;
static float g_adapt_promotion_ratio = 1.5f;

// Cold-pressure-aware adaptive cadence. With a good sidecar most layers are
// already solved; spending replacement scans there is pure overhead. The
// default cadence is intentionally conservative and can be overridden.
static bool  g_adapt_cold_gate        = true;
static float g_adapt_cold_ewma_alpha  = 0.05f;
static float g_adapt_cold_low         = 0.02f;
static float g_adapt_cold_mid         = 0.05f;
static float g_adapt_cold_high        = 0.10f;
static int   g_adapt_interval_low     = 512;
static int   g_adapt_interval_mid     = 256;
static int   g_adapt_interval_high    = 128;
static int   g_adapt_interval_urgent  = 64;

// Sidecar-driven variable per-layer residency. When no manual S is supplied
// and useful heat exists, the fixed per-device budget is allocated by
// marginal covered heat / byte rather than forcing every layer to the same S.
static bool  g_layer_balance          = true;
static int   g_layer_min_slots        = 64;
static float g_layer_heat_prior       = 0.01f; // fraction of mean heat/expert
static float g_prefill_initial_fraction = 0.65f; // initial HBM ranking mixture
static float g_decode_initial_fraction  = 0.35f; // preserve decode set during prefill
static float g_phase_seed_strength      = 4.0f;  // online phase-prior multiplier
static float g_request_recent_strength  = 8.0f;  // request-local HBM cache pressure
static float g_request_recent_decay     = 0.85f; // per decode graph
static int   g_decode_promotions_per_graph = 3; // bounded by shared H2D staging ring

static uint64_t g_adapt_windows  = 0;
static uint64_t g_adapt_deferred = 0;

// Destination-bound async promotion. Default ON when ADAPT is enabled and the
// owning GPU can create a stager. LLAMA_EXPERT_ASYNC_PROMOTE=0 retains the old
// synchronous copy path for A/B testing and emergency fallback.
static bool g_async_promote = true;
static uint64_t g_async_submit = 0;
static uint64_t g_async_publish = 0;
static uint64_t g_async_busy = 0;
static uint64_t g_async_submit_fail = 0;
static uint64_t g_async_pending_steps = 0;

// Generation-1 deterministic co-optimizer. It does not guess current-token
// placement: it uses measured/estimated finish time to decide whether residency
// changes amortize their PCIe cost over the observed routing distribution.
static bool   g_gen1_lft = true;
static double g_gen1_promotion_margin = 1.20;
static double g_gen1_decode_horizon_events = 4096.0;
static double g_gen1_prefill_horizon_events = 32768.0;
static double g_gen1_hot_convert_gbps = 8.0; // conservative host requantization bandwidth
static double g_gen1_graph_ewma_us = 0.0;
static double g_gen1_cpu_cold_ewma_us = 0.0;
static uint64_t g_gen1_prev_cold_timer_us = 0;
static uint64_t g_gen1_graph_samples = 0;
static uint64_t g_gen1_promote_accept = 0;
static uint64_t g_gen1_promote_reject = 0;
static FILE * g_gen1_trace = nullptr;

static bool g_madvise  = true; // LLAMA_EXPERT_MADVISE=0 disables page hints
static bool g_hot_only = false; // set by build_moe_cold per layer
static int64_t g_active_gpu_cold_handle = 0;

// R4.7 CPU execution packs. Each selected tensor stores every CPU-cold expert
// in one backend-measured execution encoding. The map is immutable after init
// and keyed by the existing ptr-table data identity used by MOE_COLD.
struct r47_cpu_pack {
    const void * key = nullptr;
    enum ggml_type type = GGML_TYPE_COUNT;
    size_t slice_bytes = 0;
    void * mapping = nullptr;
    size_t mapping_bytes = 0;
    std::vector<const char *> expert_ptrs;
    ~r47_cpu_pack() {
#if !defined(_WIN32)
        if (mapping && mapping_bytes) munmap(mapping, mapping_bytes);
#endif
    }
};
static std::vector<std::unique_ptr<r47_cpu_pack>> g_r47_cpu_pack_owner;
static std::unordered_map<const void *, const r47_cpu_pack *> g_r47_cpu_pack_by_key;
static size_t g_r47_cpu_pack_bytes = 0;

static ggml_cuda_expert_cold_register_v1_fn  g_fn_gpu_cold_register = nullptr;
static ggml_cuda_expert_cold_available_v1_fn g_fn_gpu_cold_available = nullptr;
static ggml_cuda_h200_moe_register_v2_fn  g_fn_h200_register = nullptr;
static ggml_cuda_h200_moe_available_v2_fn g_fn_h200_available = nullptr;
using h200_host_map_fn = bool (*)(void *, size_t, void **);
using h200_host_unmap_fn = void (*)(void *);
static h200_host_map_fn   g_fn_h200_host_map = nullptr;
static h200_host_unmap_fn g_fn_h200_host_unmap = nullptr;

static bool tier_resolve_gpu_cold_hooks(ggml_backend_dev_t dev) {
    if (g_fn_gpu_cold_register && g_fn_gpu_cold_available) return true;
    static bool logged_no_reg = false;
    static bool logged_no_hooks = false;
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (!reg) {
        if (!logged_no_reg) { TIER_LOG("expert tier: GPU-cold unavailable: owning backend has no registry\n"); logged_no_reg = true; }
        return false;
    }
    g_fn_gpu_cold_register = (ggml_cuda_expert_cold_register_v1_fn)
        ggml_backend_reg_get_proc_address(reg, "ggml_cuda_expert_cold_register_v1");
    g_fn_gpu_cold_available = (ggml_cuda_expert_cold_available_v1_fn)
        ggml_backend_reg_get_proc_address(reg, "ggml_cuda_expert_cold_available_v1");
    const bool ok = g_fn_gpu_cold_register && g_fn_gpu_cold_available;
    if (!ok && !logged_no_hooks) {
        TIER_LOG("expert tier: GPU-cold unavailable: CUDA backend hooks register=%d available=%d\n",
                g_fn_gpu_cold_register ? 1 : 0, g_fn_gpu_cold_available ? 1 : 0);
        logged_no_hooks = true;
    }
    return ok;
}


static bool tier_resolve_h200_hooks(ggml_backend_dev_t dev) {
    if (g_fn_h200_register && g_fn_h200_available) return true;
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (!reg) return false;
    g_fn_h200_register = (ggml_cuda_h200_moe_register_v2_fn)
        ggml_backend_reg_get_proc_address(reg, "ggml_cuda_h200_moe_register_v2");
    g_fn_h200_available = (ggml_cuda_h200_moe_available_v2_fn)
        ggml_backend_reg_get_proc_address(reg, "ggml_cuda_h200_moe_available_v2");
    g_fn_h200_host_map = (h200_host_map_fn)
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_register_host_buffer_mapped");
    g_fn_h200_host_unmap = (h200_host_unmap_fn)
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_unregister_host_buffer_mapped");
    if (!g_fn_h200_register || !g_fn_h200_available) {
        TIER_LOG("expert tier: H200 runtime hooks unavailable register=%d available=%d\n",
                g_fn_h200_register ? 1 : 0, g_fn_h200_available ? 1 : 0);
        return false;
    }
    return true;
}


static const char * hot_projection_name(const ggml_tensor * w) {
    if (!w) return "other";
    const char * n = w->name;
    if (std::strstr(n, "ffn_gate_exps")) return "gate";
    if (std::strstr(n, "ffn_up_exps"))   return "up";
    if (std::strstr(n, "ffn_down_exps")) return "down";
    if (std::strstr(n, "ffn_gate_up_exps")) return "gate_up";
    return "other";
}

static enum ggml_type hot_type_from_name(const std::string & raw) {
    std::string n = raw;
    std::transform(n.begin(), n.end(), n.begin(), [](unsigned char c) { return (char) std::tolower(c); });
    for (int i = 0; i < GGML_TYPE_COUNT; ++i) {
        const auto t = (enum ggml_type) i;
        const char * tn = ggml_type_name(t);
        if (tn && n == tn) return t;
    }
    return GGML_TYPE_COUNT;
}

static bool hot_type_shape_compatible(const ggml_tensor * w, enum ggml_type type) {
    if (!w || type < 0 || type >= GGML_TYPE_COUNT) return false;
    const int64_t bs = ggml_blck_size(type);
    if (bs <= 0 || (w->ne[0] % bs) != 0) return false;
    if (type != w->type && ggml_quantize_requires_imatrix(type)) return false;
    const ggml_type_traits * src = ggml_get_type_traits(w->type);
    const ggml_type_traits * dst = ggml_get_type_traits(type);
    const bool src_ok = w->type == GGML_TYPE_F32 || (src && src->to_float);
    const bool dst_ok = type == GGML_TYPE_F32 || (dst && dst->from_float_ref);
    return type == w->type || (src_ok && dst_ok);
}

static size_t hot_slice_bytes_for(const ggml_tensor * w, enum ggml_type type) {
    if (!hot_type_shape_compatible(w, type)) return 0;
    return ggml_row_size(type, w->ne[0]) * (size_t) w->ne[1];
}

static std::string upper_ascii(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return (char) std::toupper(c); });
    return s;
}

static bool hot_type_known_on_backend(llama_kernel_atlas::backend_kind bk, enum ggml_type t) {
    // Canonical native type is always accepted by the tier; this whitelist is
    // for an explicitly converted representation. Keep it to formats with
    // mature CPU/CUDA-family/Vulkan row converters and matmul implementations.
    switch (t) {
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            return bk == llama_kernel_atlas::backend_kind::cuda ||
                   bk == llama_kernel_atlas::backend_kind::hip ||
                   bk == llama_kernel_atlas::backend_kind::vulkan ||
                   bk == llama_kernel_atlas::backend_kind::cpu;
        default:
            return false;
    }
}

static enum ggml_type choose_hot_type(const ggml_tensor * w, ggml_backend_dev_t dev) {
    if (!w || !dev) return w ? w->type : GGML_TYPE_COUNT;
    const auto bk = llama_kernel_atlas::backend_of(dev);
    const std::string b = upper_ascii(llama_kernel_atlas::backend_name(bk));
    const std::string p = upper_ascii(hot_projection_name(w));
    const std::string keys[] = {
        "LLAMA_EXPERT_HOT_TYPE_" + b + "_" + p,
        "LLAMA_EXPERT_HOT_TYPE_" + b,
        "LLAMA_EXPERT_HOT_TYPE",
    };
    std::string policy = "auto";
    for (const auto & k : keys) {
        if (const char * e = std::getenv(k.c_str()); e && *e) { policy = e; break; }
    }
    std::string lower_policy = policy;
    std::transform(lower_policy.begin(), lower_policy.end(), lower_policy.begin(), [](unsigned char c) { return (char) std::tolower(c); });
    if (lower_policy == "native" || lower_policy == "same" || lower_policy == "off") return w->type;

    auto valid = [&](enum ggml_type t) {
        return t == w->type || (hot_type_known_on_backend(bk, t) && hot_type_shape_compatible(w, t));
    };

    if (lower_policy != "auto") {
        const enum ggml_type t = hot_type_from_name(lower_policy);
        if (t == GGML_TYPE_COUNT || !valid(t)) {
            TIER_LOG("expert tier: rejecting unsupported hot type '%s' for %s [%lld,%lld] on %s; using %s\\n",
                    policy.c_str(), w->name, (long long)w->ne[0], (long long)w->ne[1],
                    ggml_backend_dev_name(dev), ggml_type_name(w->type));
            return w->type;
        }
        return t;
    }

    // Automatic promotion never selects a smaller representation. It may use
    // Q8/F16 only when local measurements exist for BOTH decode and prefill
    // for both native and candidate formats and the candidate wins both.
    const double min_speedup = std::max(1.0, std::getenv("LLAMA_EXPERT_HOT_TYPE_MIN_SPEEDUP") ?
            std::atof(std::getenv("LLAMA_EXPERT_HOT_TYPE_MIN_SPEEDUP")) : 1.15);
    const double max_ratio = std::max(1.0, std::getenv("LLAMA_EXPERT_HOT_TYPE_MAX_BYTES_RATIO") ?
            std::atof(std::getenv("LLAMA_EXPERT_HOT_TYPE_MAX_BYTES_RATIO")) : 4.0);
    const size_t native_bytes = hot_slice_bytes_for(w, w->type);
    enum ggml_type best = w->type;
    double best_score = 1.0;
    for (enum ggml_type cand : {
            GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1,
            GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K,
            GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_F16, GGML_TYPE_BF16 }) {
        if (!valid(cand) || cand == w->type) continue;
        const size_t cb = hot_slice_bytes_for(w, cand);
        if (!cb || cb < native_bytes || (double)cb > (double)native_bytes * max_ratio) continue;
        const auto nd = llama_kernel_atlas::estimate_matmul(dev, llama_kernel_atlas::phase::decode,
                "moe_expert", w->type, 1, w->ne[1], w->ne[0], native_bytes);
        const auto np = llama_kernel_atlas::estimate_matmul(dev, llama_kernel_atlas::phase::prefill,
                "moe_expert", w->type, 64, w->ne[1], w->ne[0], native_bytes);
        const auto cd = llama_kernel_atlas::estimate_matmul(dev, llama_kernel_atlas::phase::decode,
                "moe_expert", cand, 1, w->ne[1], w->ne[0], cb);
        const auto cp = llama_kernel_atlas::estimate_matmul(dev, llama_kernel_atlas::phase::prefill,
                "moe_expert", cand, 64, w->ne[1], w->ne[0], cb);
        if (!(nd.measured && np.measured && cd.measured && cp.measured)) continue;
        const double sd = nd.kernel_us / std::max(cd.kernel_us, 1e-9);
        const double sp = np.kernel_us / std::max(cp.kernel_us, 1e-9);
        const double byte_ratio = (double) cb / (double) std::max<size_t>(native_bytes, 1);
        // R4.3: cache capacity is part of the objective. A representation that
        // is 2.5x larger must save at least 2.5x kernel time before it can beat
        // native at equal route heat; otherwise the lost resident experts cost
        // more cold misses than the faster individual kernel saves.
        const double capacity_score = std::min(sd, sp) / std::max(1.0, byte_ratio);
        if (sd >= min_speedup && sp >= min_speedup && capacity_score > best_score) {
            best = cand;
            best_score = capacity_score;
        }
    }
    return best;
}

static bool convert_expert_slice(const ggml_tensor * w, enum ggml_type dst_type,
        const void * src_slice, std::vector<uint8_t> & out) {
    if (!w || !src_slice || !hot_type_shape_compatible(w, dst_type)) return false;
    const size_t src_row = ggml_row_size(w->type, w->ne[0]);
    const size_t dst_row = ggml_row_size(dst_type, w->ne[0]);
    const size_t dst_bytes = dst_row * (size_t)w->ne[1];
    out.resize(dst_bytes);
    if (dst_type == w->type) {
        std::memcpy(out.data(), src_slice, dst_bytes);
        return true;
    }
    const ggml_type_traits * st = ggml_get_type_traits(w->type);
    const ggml_type_traits * dt = ggml_get_type_traits(dst_type);
    if ((w->type != GGML_TYPE_F32 && (!st || !st->to_float)) ||
        (dst_type != GGML_TYPE_F32 && (!dt || !dt->from_float_ref))) return false;
    std::vector<float> row((size_t)w->ne[0]);
    for (int64_t r = 0; r < w->ne[1]; ++r) {
        const uint8_t * sr = (const uint8_t *)src_slice + (size_t)r * src_row;
        uint8_t * dr = out.data() + (size_t)r * dst_row;
        if (w->type == GGML_TYPE_F32) std::memcpy(row.data(), sr, (size_t)w->ne[0]*sizeof(float));
        else st->to_float(sr, row.data(), w->ne[0]);
        if (dst_type == GGML_TYPE_F32) std::memcpy(dr, row.data(), (size_t)w->ne[0]*sizeof(float));
        else dt->from_float_ref(row.data(), dr, w->ne[0]);
    }
    return true;
}

static bool r47_conversion_nrmse_ok(
        const ggml_tensor * w,
        enum ggml_type dst_type,
        const void * src_slice,
        const std::vector<uint8_t> & converted,
        double max_nrmse) {
    if (!w || !src_slice || converted.empty() || dst_type == w->type) return true;
    const ggml_type_traits * st = ggml_get_type_traits(w->type);
    const ggml_type_traits * dt = ggml_get_type_traits(dst_type);
    if (!st || !st->to_float || !dt || !dt->to_float) return false;
    const size_t src_row = ggml_row_size(w->type, w->ne[0]);
    const size_t dst_row = ggml_row_size(dst_type, w->ne[0]);
    std::vector<float> a((size_t)w->ne[0]);
    std::vector<float> b((size_t)w->ne[0]);
    double se = 0.0, sr = 0.0;
    const int64_t samples = std::min<int64_t>(4, w->ne[1]);
    for (int64_t si = 0; si < samples; ++si) {
        const int64_t r = samples == 1 ? 0 : si*(w->ne[1] - 1)/(samples - 1);
        st->to_float((const uint8_t *)src_slice + (size_t)r*src_row, a.data(), w->ne[0]);
        dt->to_float(converted.data() + (size_t)r*dst_row, b.data(), w->ne[0]);
        for (int64_t i = 0; i < w->ne[0]; ++i) {
            const double d = (double)b[(size_t)i] - (double)a[(size_t)i];
            se += d*d;
            sr += (double)a[(size_t)i]*(double)a[(size_t)i];
        }
    }
    const double nrmse = std::sqrt(se/std::max(sr, 1e-30));
    return std::isfinite(nrmse) && nrmse <= max_nrmse;
}

static enum ggml_type r47_cpu_explicit_type(const char * role) {
    std::string key = std::string("LLAMA_R47_CPU_FAST_TYPE_") + role;
    const char * e = std::getenv(key.c_str());
    if (!e || !*e || std::strcmp(e, "auto") == 0) return GGML_TYPE_COUNT;
    if (std::strcmp(e, "off") == 0 || std::strcmp(e, "native") == 0) return GGML_TYPE_COUNT;
    return hot_type_from_name(e);
}

static std::pair<enum ggml_type, double> r47_cpu_best_type(
        const ggml_tensor * w,
        const char * role,
        double min_speedup) {
    if (!w) return { GGML_TYPE_COUNT, 0.0 };
    const auto explicit_type = r47_cpu_explicit_type(role);
    if (explicit_type != GGML_TYPE_COUNT) {
        if (hot_type_known_on_backend(llama_kernel_atlas::backend_kind::cpu, explicit_type) &&
            hot_type_shape_compatible(w, explicit_type)) {
            return { explicit_type, 1.0 };
        }
        TIER_LOG("R4.7: rejecting CPU fast type %s for %s\n", ggml_type_name(explicit_type), w->name);
        return { GGML_TYPE_COUNT, 0.0 };
    }

    const size_t native_bytes = hot_slice_bytes_for(w, w->type);
    const auto native = llama_kernel_atlas::estimate_cpu_matmul(
            llama_kernel_atlas::phase::decode, "moe_expert", w->type,
            1, w->ne[1], w->ne[0], native_bytes);
    if (!native.measured) return { GGML_TYPE_COUNT, 0.0 };

    enum ggml_type best = GGML_TYPE_COUNT;
    double best_us = native.kernel_us;
    for (enum ggml_type cand : {
            GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1,
            GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K,
            GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_F16, GGML_TYPE_BF16 }) {
        if (cand == w->type ||
            !hot_type_known_on_backend(llama_kernel_atlas::backend_kind::cpu, cand) ||
            !hot_type_shape_compatible(w, cand)) continue;
        const size_t bytes = hot_slice_bytes_for(w, cand);
        const auto c = llama_kernel_atlas::estimate_cpu_matmul(
                llama_kernel_atlas::phase::decode, "moe_expert", cand,
                1, w->ne[1], w->ne[0], bytes);
        if (!c.measured || !(c.kernel_us > 0.0)) continue;
        if (native.kernel_us/c.kernel_us >= min_speedup && c.kernel_us < best_us) {
            best = cand;
            best_us = c.kernel_us;
        }
    }
    return { best, best == GGML_TYPE_COUNT ? 0.0 : native.kernel_us - best_us };
}

static const char * r47_cpu_fast_lookup(const void * key, int64_t expert, int * exec_type) {
    const auto it = g_r47_cpu_pack_by_key.find(key);
    if (it == g_r47_cpu_pack_by_key.end() || !it->second) return nullptr;
    const r47_cpu_pack * p = it->second;
    if (exec_type) *exec_type = (int)p->type;
    if (expert < 0) return nullptr;
    if ((size_t)expert >= p->expert_ptrs.size()) return nullptr;
    return p->expert_ptrs[(size_t)expert];
}

static void r47_cpu_fast_cleanup() {
#if !defined(_WIN32)
    for (auto & p : g_r47_cpu_pack_owner) {
        if (p && p->mapping && p->mapping_bytes) {
            munmap(p->mapping, p->mapping_bytes);
            p->mapping = nullptr;
            p->mapping_bytes = 0;
        }
    }
#endif
    g_r47_cpu_pack_by_key.clear();
    g_r47_cpu_pack_owner.clear();
    g_r47_cpu_pack_bytes = 0;
}

static std::unique_ptr<r47_cpu_pack> r47_build_cpu_pack(
        const ggml_tensor * w,
        const store & st,
        enum ggml_type type,
        const int32_t * cold_mask,
        int n_expert,
        double max_nrmse) {
#if defined(_WIN32)
    (void)w; (void)st; (void)type; (void)cold_mask; (void)n_expert; (void)max_nrmse;
    return nullptr;
#else
    if (!w || !st.ptrs || !st.ptrs->data || !cold_mask || n_expert <= 0 ||
        type == GGML_TYPE_COUNT || type == w->type) return nullptr;
    const size_t slice = hot_slice_bytes_for(w, type);
    if (!slice) return nullptr;
    int cold_count = 0;
    for (int e = 0; e < n_expert; ++e) cold_count += cold_mask[e] != 0;
    if (cold_count == 0) return nullptr;

    const long ps0 = sysconf(_SC_PAGESIZE);
    const size_t ps = ps0 > 0 ? (size_t)ps0 : 4096;
    const size_t raw = slice*(size_t)cold_count;
    const size_t bytes = (raw + ps - 1) & ~(ps - 1);
    void * map = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (map == MAP_FAILED) return nullptr;

    auto out = std::make_unique<r47_cpu_pack>();
    out->key = st.ptrs->data;
    out->type = type;
    out->slice_bytes = slice;
    out->mapping = map;
    out->mapping_bytes = bytes;
    out->expert_ptrs.assign((size_t)n_expert, nullptr);

    const int64_t * pt = (const int64_t *)st.ptrs->data;
    size_t off = 0;
    std::vector<uint8_t> payload;
    for (int e = 0; e < n_expert; ++e) {
        if (!cold_mask[e]) continue;
        const void * src = pt[e] ? (const void *)(uintptr_t)pt[e]
                                  : (const uint8_t *)w->data + (size_t)e*st.canonical_slice_bytes;
        if (!src || !convert_expert_slice(w, type, src, payload) || payload.size() != slice ||
            !r47_conversion_nrmse_ok(w, type, src, payload, max_nrmse)) {
            munmap(map, bytes);
            return nullptr;
        }
        std::memcpy((uint8_t *)map + off, payload.data(), slice);
        out->expert_ptrs[(size_t)e] = (const char *)map + off;
        off += slice;
    }
    if (mlock(map, bytes) != 0) {
        TIER_LOG("R4.7: mlock CPU fast pack failed for %s: %s\n", w->name, std::strerror(errno));
        munmap(map, bytes);
        return nullptr;
    }
    if (mprotect(map, bytes, PROT_READ) != 0) {
        TIER_LOG("R4.7: mprotect CPU fast pack failed for %s: %s\n", w->name, std::strerror(errno));
        munlock(map, bytes);
        munmap(map, bytes);
        return nullptr;
    }
    return out;
#endif
}


static bool make_zero_hot_slice(const ggml_tensor * w, enum ggml_type dst_type, std::vector<uint8_t> & out) {
    if (!w || !hot_type_shape_compatible(w, dst_type)) return false;
    const size_t dst_row = ggml_row_size(dst_type, w->ne[0]);
    out.resize(dst_row * (size_t)w->ne[1]);
    if (dst_type == GGML_TYPE_F32) { std::memset(out.data(), 0, out.size()); return true; }
    const ggml_type_traits * dt = ggml_get_type_traits(dst_type);
    if (!dt || !dt->from_float_ref) return false;
    std::vector<float> zero((size_t)w->ne[0], 0.0f);
    for (int64_t r = 0; r < w->ne[1]; ++r) dt->from_float_ref(zero.data(), out.data() + (size_t)r*dst_row, w->ne[0]);
    return true;
}


// R4.2.1: a partial hot bank still uses the legacy zero-sentinel route. Test
// the encoded representation, not merely whether a quantizer exists: IQ2 can
// quantize an all-zero float row while decoding it back to a non-zero codebook
// value. FULL_RESIDENT banks never need this sentinel and stay canonical/native.
static bool r43_make_exact_zero_hot_slice(const ggml_tensor * w, enum ggml_type t, std::vector<uint8_t> & out) {
    if (!w || !hot_type_shape_compatible(w, t)) return false;
    const size_t row_bytes = ggml_row_size(t, w->ne[0]);
    if (!row_bytes) return false;

    // IQ2_XXS has a useful native all-zero encoded block even though its generic
    // float->quant reference path does not necessarily choose that block for a
    // zero input. Construct the encoded zero directly, then verify the backend's
    // canonical decoder returns exact zeros. This keeps the sentinel native and
    // avoids the old IQ2_XXS -> Q8_0 expansion.
    if (t == GGML_TYPE_IQ2_XXS) {
        out.assign(row_bytes * (size_t) w->ne[1], 0);
    } else if (!make_zero_hot_slice(w, t, out)) {
        return false;
    }

    if (t == GGML_TYPE_F32) return true;
    const ggml_type_traits * tt = ggml_get_type_traits(t);
    if (!tt || !tt->to_float || out.size() != row_bytes * (size_t) w->ne[1]) return false;
    std::vector<float> decoded((size_t) w->ne[0]);
    for (int64_t r = 0; r < w->ne[1]; ++r) {
        tt->to_float(out.data() + (size_t) r * row_bytes, decoded.data(), w->ne[0]);
        for (float v : decoded) {
            if (v != 0.0f) return false;
        }
    }
    return true;
}

static enum ggml_type r421_partial_hot_type(const ggml_tensor * w, ggml_backend_dev_t dev) {
    enum ggml_type t = choose_hot_type(w, dev);
    std::vector<uint8_t> encoded_zero;
    if (r43_make_exact_zero_hot_slice(w, t, encoded_zero)) return t;

    for (enum ggml_type cand : { GGML_TYPE_Q8_0, GGML_TYPE_F16, GGML_TYPE_F32 }) {
        if (!hot_type_shape_compatible(w, cand)) continue;
        if (cand != w->type && !hot_type_known_on_backend(llama_kernel_atlas::backend_of(dev), cand)) continue;
        encoded_zero.clear();
        if (!r43_make_exact_zero_hot_slice(w, cand, encoded_zero)) continue;
        TIER_LOG("resident: R4.3.4 partial sentinel fallback %s %s -> %s on %s\n",
                w->name, ggml_type_name(t), ggml_type_name(cand), ggml_backend_dev_name(dev));
        return cand;
    }

    GGML_ABORT("R4.3.4: no exact-zero partial hot representation for %s (%s) on %s",
            w->name, ggml_type_name(t), ggml_backend_dev_name(dev));
}

struct device_tier {
    ggml_backend_dev_t dev = nullptr;
    ggml_context * ctx = nullptr;                  // owned for process lifetime
    ggml_backend_buffer_t buffer = nullptr;        // owned for process lifetime
    size_t bytes_per_slot = 0;       // one expert across all owned layers (residency cost)
    size_t stage_bytes_per_slot = 0; // largest one-layer expert payload (H2D transaction)
    size_t allocated_bytes = 0;
    int n_tensors = 0;
    int n_layers = 0;
    int slots = 0;                                 // max hot experts on any owned layer
    int min_slots = 0;                             // min hot experts on any owned layer
    size_t hot_budget = 0;                         // primary hot bytes after reserves
    size_t remote_budget = 0;                      // R4.7 explicit foreign-layer reserve
    // Runtime memory profile budgets (set during prefill/decode transitions)
    size_t expert_cache_budget = SIZE_MAX;         // max bytes for expert cache on this device
    size_t graph_scratch_budget = SIZE_MAX;        // max bytes for graph scratch on this device
    size_t kv_budget = SIZE_MAX;                   // max bytes for KV cache on this device
};
static std::vector<device_tier> g_device_tiers;
static ggml_context * g_ctx_cpu = nullptr;

struct r47_remote_layer {
    bool active = false;
    int il = -1;
    int owner_device = -1;
    int remote_device = -1;
    int n_expert = 0;
    int n_route_sentinels = 0;
    int sentinel_base = -1;
    enum ggml_type gate_type = GGML_TYPE_COUNT;
    enum ggml_type up_type   = GGML_TYPE_COUNT;
    enum ggml_type down_type = GGML_TYPE_COUNT;
    ggml_tensor * gate = nullptr;
    ggml_tensor * up   = nullptr;
    ggml_tensor * down = nullptr;
    ggml_tensor * route_lut = nullptr; // [1,n_expert,n_route_sentinels]
    std::vector<int32_t> experts;
    double predicted_saving_us = 0.0;
};
struct r47_remote_device_store {
    int device_index = -1;
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    size_t bytes = 0;
    std::vector<int> layers;
};
static std::vector<r47_remote_layer> g_r47_remote_layers;
static std::vector<r47_remote_device_store> g_r47_remote_devices;

static void r47_remote_cleanup() {
    for (auto & ds : g_r47_remote_devices) {
        if (ds.buffer) {
            ggml_backend_buffer_free(ds.buffer);
            ds.buffer = nullptr;
        }
        if (ds.ctx) {
            ggml_free(ds.ctx);
            ds.ctx = nullptr;
        }
        ds.layers.clear();
        ds.bytes = 0;
    }
    g_r47_remote_devices.clear();
    g_r47_remote_layers.clear();
}

// Primary store/layer registries are declared here because the R4.7 static
// remote planner consumes the completed primary plan later during init().
static std::unordered_map<const ggml_tensor *, store> g_stores;
static std::vector<layer_tier> g_layers;

static bool r47_device_alias(ggml_backend_dev_t a, ggml_backend_dev_t b) {
    if (!a || !b || a == b) return a == b;
    ggml_backend_dev_props pa{}, pb{};
    ggml_backend_dev_get_props(a, &pa);
    ggml_backend_dev_get_props(b, &pb);
    if (pa.device_id && pb.device_id && *pa.device_id && *pb.device_id) {
        return std::strcmp(pa.device_id, pb.device_id) == 0;
    }
    // Conservative fallback for dynamic backends that do not expose PCI IDs.
    // Same description plus same VRAM is much more likely to be HIP/Vulkan
    // aliases than two intentionally duplicated physical devices.
    return pa.description && pb.description &&
        std::strcmp(pa.description, pb.description) == 0 &&
        pa.memory_total != 0 && pa.memory_total == pb.memory_total;
}

static bool r47_remote_pair_eligible() {
    if (!r47_enabled() || g_device_tiers.size() != 2) return false;
    if (r47_device_alias(g_device_tiers[0].dev, g_device_tiers[1].dev)) {
        bool requested = false;
        for (const char * key : { "LLAMA_R47_REMOTE_FRACTION",
                                 "LLAMA_R47_REMOTE_FRACTION_0",
                                 "LLAMA_R47_REMOTE_FRACTION_1" }) {
            const char * rf = getenv(key);
            requested = requested || (rf && atof(rf) > 0.0);
        }
        if (requested) {
            GGML_ABORT("R4.7: remote residency requested but accelerator devices alias the same physical GPU");
        }
        return false;
    }
    return true;
}

static double r47_env_double(const char * key, double fallback) {
    const char * e = std::getenv(key);
    if (!e || !*e) return fallback;
    char * end = nullptr;
    const double v = std::strtod(e, &end);
    return end && *end == '\0' && std::isfinite(v) ? v : fallback;
}

static std::string r47_remote_type_policy(const ggml_tensor * w, ggml_backend_dev_t dev) {
    const std::string backend = upper_ascii(llama_kernel_atlas::backend_name(llama_kernel_atlas::backend_of(dev)));
    const std::string role = upper_ascii(hot_projection_name(w));
    const std::string keys[] = {
        "LLAMA_R47_REMOTE_TYPE_" + backend + "_" + role,
        "LLAMA_R47_REMOTE_TYPE_" + backend,
        "LLAMA_R47_REMOTE_TYPE",
    };
    for (const auto & key : keys) {
        if (const char * e = std::getenv(key.c_str()); e && *e) return e;
    }
    return "auto";
}

static int r47_remote_group_bucket(int groups) {
    static const int buckets[] = { 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512 };
    int best = buckets[0];
    int best_d = std::abs(groups - best);
    for (int b : buckets) {
        const int d = std::abs(groups - b);
        if (d < best_d) { best = b; best_d = d; }
    }
    return best;
}

static std::string r47_remote_atlas_op(int groups) {
    return "moe_expert_g" + std::to_string(r47_remote_group_bucket(groups));
}

struct r47_remote_type_cost {
    enum ggml_type type = GGML_TYPE_COUNT;
    double us = 0.0;
    size_t slice_bytes = 0;
};

static bool r47_remote_type_quality_ok(
        const ggml_tensor * w,
        enum ggml_type type,
        const std::vector<int32_t> & experts,
        double max_nrmse) {
    if (!w || !w->data || type == GGML_TYPE_COUNT || !hot_type_shape_compatible(w, type)) return false;

    // Every partial remote bank needs exact-zero route-position sentinels.
    // Validate the encoded zero slice for native types too: several ultra-low
    // bit formats cannot represent exact zero byte-for-byte in the way the
    // partial MMID sentinel contract requires. Never select such a type and
    // discover the incompatibility after primary residency is committed.
    std::vector<uint8_t> zero_slice;
    if (!r43_make_exact_zero_hot_slice(w, type, zero_slice)) return false;

    if (type == w->type) return true;
    const size_t canonical_slice = ggml_nbytes(w)/(size_t)w->ne[2];
    std::vector<uint8_t> converted;
    for (int32_t e : experts) {
        if (e < 0 || e >= w->ne[2]) return false;
        const void * src = (const uint8_t *)w->data + canonical_slice*(size_t)e;
        if (!convert_expert_slice(w, type, src, converted) ||
            !r47_conversion_nrmse_ok(w, type, src, converted, max_nrmse)) {
            return false;
        }
    }
    return true;
}

static r47_remote_type_cost r47_remote_best_type(
        const ggml_tensor * w,
        ggml_backend_dev_t dev,
        const std::vector<int32_t> & validation_experts,
        double max_nrmse,
        bool require_atlas,
        int groups) {
    r47_remote_type_cost none;
    if (!w || !dev || validation_experts.empty()) return none;
    const auto bk = llama_kernel_atlas::backend_of(dev);

    std::string policy = r47_remote_type_policy(w, dev);
    std::transform(policy.begin(), policy.end(), policy.begin(), [](unsigned char c) { return (char)std::tolower(c); });
    if (policy == "off") return none;
    const bool has_explicit = policy != "auto";
    enum ggml_type explicit_type = GGML_TYPE_COUNT;
    if (has_explicit) {
        explicit_type = (policy == "native" || policy == "same") ? w->type : hot_type_from_name(policy);
        if (explicit_type == GGML_TYPE_COUNT) {
            TIER_LOG("R4.7: invalid remote type policy '%s' for %s on %s\n",
                    policy.c_str(), w->name, ggml_backend_dev_name(dev));
            return none;
        }
    }
    std::vector<enum ggml_type> candidates;
    if (has_explicit) {
        candidates.push_back(explicit_type);
    } else {
        candidates = {
            GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1,
            GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K,
            GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_F16, GGML_TYPE_BF16,
            w->type,
        };
    }

    std::vector<r47_remote_type_cost> measured;
    for (enum ggml_type t : candidates) {
        if (t == GGML_TYPE_COUNT || !hot_type_shape_compatible(w, t)) continue;
        if (t != w->type && !hot_type_known_on_backend(bk, t)) continue;
        const size_t bytes = hot_slice_bytes_for(w, t);
        if (!bytes) continue;
        const std::string atlas_op = r47_remote_atlas_op(groups);
        const auto c = llama_kernel_atlas::estimate_matmul(
                dev, llama_kernel_atlas::phase::decode, atlas_op.c_str(), t,
                1, w->ne[1], w->ne[0], bytes);
        if (require_atlas && !c.measured) continue;
        if (!(c.kernel_us > 0.0) || !std::isfinite(c.kernel_us)) continue;
        measured.push_back({t, c.kernel_us, bytes});
    }
    std::stable_sort(measured.begin(), measured.end(), [](const auto & a, const auto & b) {
        if (a.us != b.us) return a.us < b.us;
        return a.slice_bytes < b.slice_bytes;
    });

    for (const auto & c : measured) {
        if (r47_remote_type_quality_ok(w, c.type, validation_experts, max_nrmse)) {
            return c;
        }
        TIER_LOG("R4.7: remote type %s rejected by quality guard for %s on %s\n",
                ggml_type_name(c.type), w->name, ggml_backend_dev_name(dev));
        if (has_explicit) break;
    }
    return none;
}

struct r47_remote_choice {
    int il = -1;
    int owner_device = -1;
    int remote_device = -1;
    int hot_count = 0;
    int n_route_sentinels = 0;
    enum ggml_type gate_type = GGML_TYPE_COUNT;
    enum ggml_type up_type = GGML_TYPE_COUNT;
    enum ggml_type down_type = GGML_TYPE_COUNT;
    size_t approx_bytes = 0;
    double saving_us = 0.0;
    std::vector<int32_t> experts;
};

static double r47_remote_projection_us(
        const ggml_tensor * w,
        enum ggml_type type,
        ggml_backend_dev_t dev,
        bool cpu,
        bool require_atlas,
        bool * measured_ok,
        int groups = 0) {
    if (!w || type == GGML_TYPE_COUNT) {
        if (measured_ok) *measured_ok = false;
        return 0.0;
    }
    const size_t bytes = hot_slice_bytes_for(w, type);
    const std::string op = (!cpu && groups > 0) ? r47_remote_atlas_op(groups) : "moe_expert";
    const auto c = cpu
        ? llama_kernel_atlas::estimate_cpu_matmul(
            llama_kernel_atlas::phase::decode, op.c_str(), type,
            1, w->ne[1], w->ne[0], bytes)
        : llama_kernel_atlas::estimate_matmul(
            dev, llama_kernel_atlas::phase::decode, op.c_str(), type,
            1, w->ne[1], w->ne[0], bytes);
    if (measured_ok) *measured_ok = !require_atlas || c.measured;
    return c.kernel_us;
}

static size_t r47_remote_choice_bytes(
        const llama_layer & layer,
        const r47_remote_choice & c,
        int n_expert) {
    const int slots = c.hot_count + c.n_route_sentinels;
    size_t bytes = 0;
    if (layer.ffn_gate_exps) bytes += hot_slice_bytes_for(layer.ffn_gate_exps, c.gate_type)*(size_t)slots;
    if (layer.ffn_up_exps)   bytes += hot_slice_bytes_for(layer.ffn_up_exps,   c.up_type)*(size_t)slots;
    if (layer.ffn_down_exps) bytes += hot_slice_bytes_for(layer.ffn_down_exps, c.down_type)*(size_t)slots;
    bytes += (size_t)n_expert*(size_t)c.n_route_sentinels*sizeof(int32_t);
    return bytes;
}

static size_t r47_remote_exact_bytes_for_device(
        const llama_model & model,
        int remote_device,
        const std::vector<r47_remote_choice> & choices) {
    if (remote_device < 0 || remote_device >= (int)g_device_tiers.size()) return SIZE_MAX;
    size_t n = 0;
    for (const auto & c : choices) if (c.remote_device == remote_device && c.hot_count > 0) ++n;
    if (!n) return 0;
    struct ggml_init_params ip = {
        /*.mem_size   =*/ ggml_tensor_overhead()*4*n + 1024*1024,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) return SIZE_MAX;
    for (const auto & c : choices) {
        if (c.remote_device != remote_device || c.hot_count <= 0) continue;
        const llama_layer & l = model.layers[c.il];
        const int slots = c.hot_count + c.n_route_sentinels;
        (void)ggml_new_tensor_3d(ctx, c.gate_type, l.ffn_gate_exps->ne[0], l.ffn_gate_exps->ne[1], slots);
        (void)ggml_new_tensor_3d(ctx, c.up_type,   l.ffn_up_exps->ne[0],   l.ffn_up_exps->ne[1],   slots);
        (void)ggml_new_tensor_3d(ctx, c.down_type, l.ffn_down_exps->ne[0], l.ffn_down_exps->ne[1], slots);
        (void)ggml_new_tensor_3d(ctx, GGML_TYPE_I32, 1, model.hparams.n_expert, c.n_route_sentinels);
    }
    const size_t bytes = ggml_backend_alloc_ctx_tensors_from_buft_size(
            ctx, ggml_backend_dev_buffer_type(g_device_tiers[(size_t)remote_device].dev));
    ggml_free(ctx);
    return bytes;
}

static std::vector<r47_remote_choice> r47_remote_knapsack(
        const llama_model & model,
        int remote_device,
        const std::vector<std::vector<r47_remote_choice>> & per_layer,
        size_t budget) {
    if (!budget || per_layer.empty()) return {};
    const size_t quantum_mb = (size_t)std::max(1.0, r47_env_double("LLAMA_R47_REMOTE_DP_QUANTUM_MB", 1.0));
    const size_t quantum = quantum_mb << 20;
    const int cap = (int)std::max<size_t>(1, budget/quantum);
    const int nl = (int)per_layer.size();
    const double neg = -1.0e300;
    std::vector<std::vector<double>> dp((size_t)nl + 1, std::vector<double>((size_t)cap + 1, neg));
    std::vector<std::vector<int>> pick((size_t)nl + 1, std::vector<int>((size_t)cap + 1, -1));
    std::vector<std::vector<int>> prev((size_t)nl + 1, std::vector<int>((size_t)cap + 1, -1));
    dp[0][0] = 0.0;
    for (int li = 0; li < nl; ++li) {
        for (int b = 0; b <= cap; ++b) {
            if (dp[(size_t)li][(size_t)b] <= neg/2) continue;
            if (dp[(size_t)li + 1][(size_t)b] < dp[(size_t)li][(size_t)b]) {
                dp[(size_t)li + 1][(size_t)b] = dp[(size_t)li][(size_t)b];
                pick[(size_t)li + 1][(size_t)b] = -1;
                prev[(size_t)li + 1][(size_t)b] = b;
            }
            for (int oi = 0; oi < (int)per_layer[(size_t)li].size(); ++oi) {
                const auto & c = per_layer[(size_t)li][(size_t)oi];
                const int q = (int)((c.approx_bytes + quantum - 1)/quantum);
                if (q <= 0 || b + q > cap) continue;
                const double v = dp[(size_t)li][(size_t)b] + c.saving_us;
                if (v > dp[(size_t)li + 1][(size_t)(b + q)]) {
                    dp[(size_t)li + 1][(size_t)(b + q)] = v;
                    pick[(size_t)li + 1][(size_t)(b + q)] = oi;
                    prev[(size_t)li + 1][(size_t)(b + q)] = b;
                }
            }
        }
    }
    int best_b = 0;
    for (int b = 1; b <= cap; ++b) if (dp[(size_t)nl][(size_t)b] > dp[(size_t)nl][(size_t)best_b]) best_b = b;
    std::vector<r47_remote_choice> out;
    int b = best_b;
    for (int li = nl; li > 0; --li) {
        const int oi = pick[(size_t)li][(size_t)b];
        if (oi >= 0) out.push_back(per_layer[(size_t)li - 1][(size_t)oi]);
        b = prev[(size_t)li][(size_t)b];
        if (b < 0 && li > 1) break;
    }
    std::reverse(out.begin(), out.end());

    // The DP uses a bounded memory quantum. Verify the real backend allocator
    // footprint, including alignment/padding, and prune the least valuable
    // package until the exact allocation fits the carved reserve.
    for (;;) {
        const size_t exact = r47_remote_exact_bytes_for_device(model, remote_device, out);
        if (exact != SIZE_MAX && exact <= budget) break;
        if (out.empty()) break;
        auto it = std::min_element(out.begin(), out.end(), [](const auto & a, const auto & b) {
            const double va = a.saving_us/(double)std::max<size_t>(a.approx_bytes, 1);
            const double vb = b.saving_us/(double)std::max<size_t>(b.approx_bytes, 1);
            return va < vb;
        });
        TIER_LOG("R4.7: pruning remote layer=%d to satisfy exact allocator budget\n", it->il);
        out.erase(it);
    }
    return out;
}

static void r47_init_remote_layers(const llama_model & model) {
    g_r47_remote_layers.assign(model.hparams.n_layer(), {});
    g_r47_remote_devices.assign(g_device_tiers.size(), {});
    if (!r47_remote_pair_eligible()) return;
    const int n_expert = (int)model.hparams.n_expert;
    const int n_used = std::max(1, (int)model.hparams.n_expert_used());
    const bool require_atlas = env_truthy("LLAMA_R47_REMOTE_REQUIRE_ATLAS", true);
    const double max_nrmse = std::max(0.0, r47_env_double("LLAMA_R47_MAX_NRMSE", 0.08));
    const double min_saving = std::max(0.0, r47_env_double("LLAMA_R47_REMOTE_MIN_SAVING_US", 0.5));

    std::vector<r47_remote_choice> selected_all;
    for (int rd = 0; rd < (int)g_device_tiers.size(); ++rd) {
        const size_t budget = g_device_tiers[(size_t)rd].remote_budget;
        if (!budget) continue;
        ggml_backend_dev_t remote_dev = g_device_tiers[(size_t)rd].dev;
        std::vector<std::vector<r47_remote_choice>> per_layer;

        for (const layer_tier & L : g_layers) {
            if (L.il < 0 || L.full_resident || L.device_index < 0 || L.device_index == rd ||
                !L.sd || !L.sd->mask || !L.sd->mask->data) continue;
            const llama_layer & layer = model.layers[L.il];
            if (!layer.ffn_gate_exps || !layer.ffn_up_exps || !layer.ffn_down_exps ||
                layer.ffn_gate_exps == layer.ffn_up_exps) continue;

            const int32_t * primary_mask = (const int32_t *)L.sd->mask->data;
            double total_heat = 0.0;
            double cold_heat = 0.0;
            std::vector<int32_t> cold;
            for (int e = 0; e < n_expert; ++e) {
                const double h = e < (int)L.decode_seed.size() ? std::max(0.0f, L.decode_seed[(size_t)e]) : 0.0;
                total_heat += h;
                if (primary_mask[e]) {
                    cold_heat += h;
                    if (h > 0.0) cold.push_back(e);
                }
            }
            if (!(total_heat > 0.0) || !(cold_heat > 0.0) || cold.empty()) continue;
            std::stable_sort(cold.begin(), cold.end(), [&](int32_t a, int32_t b) {
                const float ha = L.decode_seed[(size_t)a];
                const float hb = L.decode_seed[(size_t)b];
                return ha == hb ? a < b : ha > hb;
            });

            bool ok = true, one = true;
            const auto isg = g_stores.find(layer.ffn_gate_exps);
            const auto isu = g_stores.find(layer.ffn_up_exps);
            const auto isd = g_stores.find(layer.ffn_down_exps);
            if (isg == g_stores.end() || isu == g_stores.end() || isd == g_stores.end()) continue;
            const store & sg = isg->second;
            const store & su = isu->second;
            const store & sd = isd->second;
            double owner_us = 0.0;
            const int owner_gate_groups = sg.w_hot ? (int)sg.w_hot->ne[2] : 0;
            const int owner_up_groups   = su.w_hot ? (int)su.w_hot->ne[2] : 0;
            const int owner_down_groups = sd.w_hot ? (int)sd.w_hot->ne[2] : 0;
            owner_us += r47_remote_projection_us(layer.ffn_gate_exps, sg.hot_type, g_device_tiers[(size_t)L.device_index].dev, false, require_atlas, &one, owner_gate_groups); ok &= one;
            owner_us += r47_remote_projection_us(layer.ffn_up_exps,   su.hot_type, g_device_tiers[(size_t)L.device_index].dev, false, require_atlas, &one, owner_up_groups); ok &= one;
            owner_us += r47_remote_projection_us(layer.ffn_down_exps, sd.hot_type, g_device_tiers[(size_t)L.device_index].dev, false, require_atlas, &one, owner_down_groups); ok &= one;
            double cpu_full_us = 0.0;
            cpu_full_us += r47_remote_projection_us(layer.ffn_gate_exps, layer.ffn_gate_exps->type, nullptr, true, require_atlas, &one); ok &= one;
            cpu_full_us += r47_remote_projection_us(layer.ffn_up_exps,   layer.ffn_up_exps->type,   nullptr, true, require_atlas, &one); ok &= one;
            cpu_full_us += r47_remote_projection_us(layer.ffn_down_exps, layer.ffn_down_exps->type, nullptr, true, require_atlas, &one); ok &= one;
            if (!ok) continue;

            const size_t in_bytes = (size_t)layer.ffn_gate_exps->ne[0]*sizeof(float) +
                (size_t)n_used*sizeof(int32_t);
            const size_t out_bytes = (size_t)layer.ffn_down_exps->ne[1]*(size_t)n_used*sizeof(float);
            const double io_override = r47_env_double("LLAMA_R47_REMOTE_IO_US", -1.0);
            const ggml_backend_dev_t owner_dev = g_device_tiers[(size_t)L.device_index].dev;
            // CUDA<->Vulkan has no portable peer-copy contract in ggml. Model
            // the conservative staged path as source-device->host plus
            // host->destination for both activation dispatch and result return.
            // LLAMA_R47_REMOTE_IO_US may replace this with a directly measured
            // round-trip value from the target machine.
            const double io_us = io_override >= 0.0 ? io_override :
                llama_kernel_atlas::estimate_host_to_device_us(owner_dev,  in_bytes) +
                llama_kernel_atlas::estimate_host_to_device_us(remote_dev, in_bytes) +
                llama_kernel_atlas::estimate_host_to_device_us(remote_dev, out_bytes) +
                llama_kernel_atlas::estimate_host_to_device_us(owner_dev,  out_bytes);
            const double cold_share = cold_heat/total_heat;
            const double baseline = std::max(owner_us, cpu_full_us*cold_share);

            // Quant/kernel choice is compact-bank-size aware. Cache by the
            // nearest calibrated matrix-count bucket so quality conversion is
            // performed once per projection/bucket, not once per candidate S.
            std::unordered_map<int, r47_remote_type_cost> gate_costs, up_costs, down_costs;
            std::vector<r47_remote_choice> opts;
            double off_heat = 0.0;
            for (int s_count = 1; s_count <= (int)cold.size(); ++s_count) {
                off_heat += std::max(0.0f, L.decode_seed[(size_t)cold[(size_t)s_count - 1]]);
                const int groups = s_count + n_used;
                const int bucket = r47_remote_group_bucket(groups);
                auto get_cost = [&](std::unordered_map<int, r47_remote_type_cost> & cache, const ggml_tensor * w) {
                    auto ci = cache.find(bucket);
                    if (ci != cache.end()) return ci->second;
                    const auto cost = r47_remote_best_type(w, remote_dev, cold, max_nrmse, require_atlas, bucket);
                    cache.emplace(bucket, cost);
                    return cost;
                };
                const auto tg = get_cost(gate_costs, layer.ffn_gate_exps);
                const auto tu = get_cost(up_costs,   layer.ffn_up_exps);
                const auto td = get_cost(down_costs, layer.ffn_down_exps);
                if (tg.type == GGML_TYPE_COUNT || tu.type == GGML_TYPE_COUNT || td.type == GGML_TYPE_COUNT) continue;
                const double remote_us = tg.us + tu.us + td.us + io_us;
                const double remaining = std::max(0.0, cold_share - off_heat/total_heat);
                const double with_remote = std::max({owner_us, remote_us, cpu_full_us*remaining});
                const double saving = baseline - with_remote;
                if (!(saving >= min_saving)) continue;
                r47_remote_choice c;
                c.il = L.il;
                c.owner_device = L.device_index;
                c.remote_device = rd;
                c.hot_count = s_count;
                c.n_route_sentinels = n_used;
                c.gate_type = tg.type;
                c.up_type = tu.type;
                c.down_type = td.type;
                c.saving_us = saving;
                c.experts.assign(cold.begin(), cold.begin() + s_count);
                c.approx_bytes = r47_remote_choice_bytes(layer, c, n_expert);
                if (c.approx_bytes <= budget) opts.push_back(std::move(c));
            }
            if (!opts.empty()) per_layer.push_back(std::move(opts));
        }

        auto picked = r47_remote_knapsack(model, rd, per_layer, budget);
        if (picked.empty()) {
            GGML_ABORT("R4.7: %.2f MiB remote reserve on %s produced no profitable measured plan; disable LLAMA_R47_REMOTE_FRACTION_%d or regenerate the local Qwen atlas",
                    (double)budget/(1<<20), ggml_backend_dev_name(remote_dev), rd);
        }
        const size_t exact = r47_remote_exact_bytes_for_device(model, rd, picked);
        TIER_LOG("R4.7: remote planner %s budget=%.2f MiB selected_layers=%zu exact=%.2f MiB\n",
                ggml_backend_dev_name(remote_dev), (double)budget/(1<<20), picked.size(),
                exact == SIZE_MAX ? -1.0 : (double)exact/(1<<20));
        selected_all.insert(selected_all.end(), picked.begin(), picked.end());
    }

    if (selected_all.empty()) return;

    // Build one immutable foreign-layer context per destination GPU.
    for (int rd = 0; rd < (int)g_device_tiers.size(); ++rd) {
        std::vector<const r47_remote_choice *> picks;
        for (const auto & c : selected_all) if (c.remote_device == rd) picks.push_back(&c);
        if (picks.empty()) continue;
        struct ggml_init_params ip = {
            /*.mem_size   =*/ ggml_tensor_overhead()*4*picks.size() + 1024*1024,
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context * ctx = ggml_init(ip);
        if (!ctx) GGML_ABORT("R4.7: remote metadata context allocation failed");
        r47_remote_device_store & DS = g_r47_remote_devices[(size_t)rd];
        DS.device_index = rd;
        DS.ctx = ctx;

        for (const r47_remote_choice * cp : picks) {
            const auto & c = *cp;
            const llama_layer & l = model.layers[c.il];
            r47_remote_layer & R = g_r47_remote_layers[(size_t)c.il];
            R.il = c.il;
            R.owner_device = c.owner_device;
            R.remote_device = c.remote_device;
            R.n_expert = n_expert;
            R.n_route_sentinels = c.n_route_sentinels;
            R.sentinel_base = c.hot_count;
            R.gate_type = c.gate_type;
            R.up_type = c.up_type;
            R.down_type = c.down_type;
            R.experts = c.experts;
            R.predicted_saving_us = c.saving_us;
            const int slots = c.hot_count + c.n_route_sentinels;
            R.gate = ggml_new_tensor_3d(ctx, c.gate_type, l.ffn_gate_exps->ne[0], l.ffn_gate_exps->ne[1], slots);
            R.up   = ggml_new_tensor_3d(ctx, c.up_type,   l.ffn_up_exps->ne[0],   l.ffn_up_exps->ne[1],   slots);
            R.down = ggml_new_tensor_3d(ctx, c.down_type, l.ffn_down_exps->ne[0], l.ffn_down_exps->ne[1], slots);
            R.route_lut = ggml_new_tensor_3d(ctx, GGML_TYPE_I32, 1, n_expert, c.n_route_sentinels);
            ggml_set_name(R.gate, ("r47.remote.gate.L" + std::to_string(c.il)).c_str());
            ggml_set_name(R.up,   ("r47.remote.up.L" + std::to_string(c.il)).c_str());
            ggml_set_name(R.down, ("r47.remote.down.L" + std::to_string(c.il)).c_str());
            ggml_set_name(R.route_lut, ("r47.remote.lut.L" + std::to_string(c.il)).c_str());
            DS.layers.push_back(c.il);
        }

        const size_t exact = ggml_backend_alloc_ctx_tensors_from_buft_size(
                ctx, ggml_backend_dev_buffer_type(g_device_tiers[(size_t)rd].dev));
        if (exact > g_device_tiers[(size_t)rd].remote_budget) {
            GGML_ABORT("R4.7: exact remote allocation %.2f MiB exceeds reserved %.2f MiB on %s",
                    (double)exact/(1<<20), (double)g_device_tiers[(size_t)rd].remote_budget/(1<<20),
                    ggml_backend_dev_name(g_device_tiers[(size_t)rd].dev));
        }
        DS.buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_dev_buffer_type(g_device_tiers[(size_t)rd].dev));
        if (!DS.buffer) GGML_ABORT("R4.7: remote GPU allocation failed on %s", ggml_backend_dev_name(g_device_tiers[(size_t)rd].dev));
        ggml_backend_buffer_set_usage(DS.buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        DS.bytes = exact;
        static bool remote_cleanup_registered = false;
        if (!remote_cleanup_registered) {
            std::atexit(r47_remote_cleanup);
            remote_cleanup_registered = true;
        }

        for (const r47_remote_choice * cp : picks) {
            const auto & c = *cp;
            const llama_layer & l = model.layers[c.il];
            r47_remote_layer & R = g_r47_remote_layers[(size_t)c.il];
            const int slots = c.hot_count + c.n_route_sentinels;
            (void)slots;
            std::unordered_map<int32_t, int32_t> slot_of;
            for (int i = 0; i < c.hot_count; ++i) slot_of[c.experts[(size_t)i]] = i;
            std::vector<int32_t> lut((size_t)n_expert*(size_t)c.n_route_sentinels);
            for (int r = 0; r < c.n_route_sentinels; ++r) {
                for (int e = 0; e < n_expert; ++e) {
                    auto it = slot_of.find(e);
                    lut[(size_t)r*(size_t)n_expert + (size_t)e] =
                        it == slot_of.end() ? c.hot_count + r : it->second;
                }
            }
            ggml_backend_tensor_set(R.route_lut, lut.data(), 0, lut.size()*sizeof(int32_t));

            auto fill = [&](const ggml_tensor * src_w, ggml_tensor * dst_w, enum ggml_type type) {
                const size_t canonical_slice = ggml_nbytes(src_w)/(size_t)n_expert;
                const size_t dst_slice = hot_slice_bytes_for(src_w, type);
                std::vector<uint8_t> payload;
                std::vector<uint8_t> zero;
                if (!r43_make_exact_zero_hot_slice(src_w, type, zero) || zero.size() != dst_slice) {
                    GGML_ABORT("R4.7: remote exact-zero sentinel unavailable for %s -> %s",
                            src_w->name, ggml_type_name(type));
                }
                for (int r = 0; r < c.n_route_sentinels; ++r) {
                    ggml_backend_tensor_set(dst_w, zero.data(), dst_slice*(size_t)(c.hot_count + r), dst_slice);
                }
                for (int i = 0; i < c.hot_count; ++i) {
                    const int e = c.experts[(size_t)i];
                    const void * src = (const uint8_t *)src_w->data + canonical_slice*(size_t)e;
                    if (!convert_expert_slice(src_w, type, src, payload) || payload.size() != dst_slice ||
                        !r47_conversion_nrmse_ok(src_w, type, src, payload, max_nrmse)) {
                        GGML_ABORT("R4.7: remote conversion failed quality guard layer=%d tensor=%s expert=%d type=%s",
                                c.il, src_w->name, e, ggml_type_name(type));
                    }
                    ggml_backend_tensor_set(dst_w, payload.data(), dst_slice*(size_t)i, dst_slice);
                }
            };
            fill(l.ffn_gate_exps, R.gate, c.gate_type);
            fill(l.ffn_up_exps,   R.up,   c.up_type);
            fill(l.ffn_down_exps, R.down, c.down_type);

            // Decode-only CPU authority removes exactly the experts whose base
            // contribution is now supplied by this immutable remote branch.
            layer_tier & L = g_layers[(size_t)c.il];
            std::vector<int32_t> decode_mask((size_t)n_expert);
            std::memcpy(decode_mask.data(), L.sd->mask->data, (size_t)n_expert*sizeof(int32_t));
            for (int32_t e : c.experts) decode_mask[(size_t)e] = 0;
            for (auto & kv : L.ws) {
                if (!kv.second || !kv.second->decode_mask) GGML_ABORT("R4.7: decode mask missing layer=%d", c.il);
                ggml_backend_tensor_set(kv.second->decode_mask, decode_mask.data(), 0, decode_mask.size()*sizeof(int32_t));
            }
            R.active = true;
            TIER_LOG("R4.7: remote layer=%d owner=%s remote=%s experts=%d types=%s/%s/%s saving=%.3f us\n",
                    c.il,
                    ggml_backend_dev_name(g_device_tiers[(size_t)c.owner_device].dev),
                    ggml_backend_dev_name(g_device_tiers[(size_t)c.remote_device].dev),
                    c.hot_count, ggml_type_name(c.gate_type), ggml_type_name(c.up_type), ggml_type_name(c.down_type),
                    c.saving_us);
        }
    }
}

static double gen1_layer_pipeline_us_raw(
        const llama_layer & l,
        int n_expert,
        ggml_backend_dev_t dev,
        llama_kernel_atlas::phase phase,
        int64_t m,
        bool cpu) {
    double us = 0.0;
    for (ggml_tensor * w : { l.ffn_gate_exps, l.ffn_up_exps, l.ffn_down_exps, l.ffn_gate_up_exps }) {
        if (!w || n_expert <= 0 || w->ne[2] != n_expert) continue;
        const size_t wb = ggml_nbytes(w) / (size_t)n_expert;
        const int64_t k = w->ne[0];
        const int64_t n = w->ne[1];
        const auto c = cpu
            ? llama_kernel_atlas::estimate_cpu_matmul(phase, "moe_expert", w->type, m, n, k, wb)
            : llama_kernel_atlas::estimate_matmul(dev, phase, "moe_expert", w->type, m, n, k, wb);
        us += c.kernel_us;
    }
    return us;
}

static double gen1_layer_pipeline_us(
        const layer_tier & L,
        ggml_backend_dev_t dev,
        llama_kernel_atlas::phase phase,
        int64_t m,
        bool cpu) {
    double us = 0.0;
    for (const auto & kv : L.ws) {
        const ggml_tensor * w = kv.first;
        if (!w || L.n_expert <= 0) continue;
        const store * st = kv.second;
        const size_t wb = cpu ? st->canonical_slice_bytes : st->hot_slice_bytes;
        const enum ggml_type exec_type = cpu ? w->type : st->hot_type;
        const int64_t k = w->ne[0];
        const int64_t n = w->ne[1];
        const auto c = cpu
            ? llama_kernel_atlas::estimate_cpu_matmul(phase, "moe_expert", exec_type, m, n, k, wb)
            : llama_kernel_atlas::estimate_matmul(dev, phase, "moe_expert", exec_type, m, n, k, wb);
        us += c.kernel_us;
    }
    return us;
}

static double gen1_route_share(const layer_tier & L, int e) {
    if (e < 0 || e >= L.n_expert) return 0.0;
    const bool prefill = g_runtime_state == RUNTIME_PREFILL;
    const auto & counts = prefill ? L.cum_prefill : L.cum_decode;
    uint64_t total = 0;
    for (uint64_t v : counts) total += v;
    if (total > 0) {
        // Add-one smoothing prevents new/rare experts from becoming impossible
        // to promote after a workload shift.
        return ((double)counts[e] + 1.0) / ((double)total + (double)L.n_expert);
    }
    const auto & seed = prefill ? L.prefill_seed : L.decode_seed;
    double st = 0.0;
    for (float v : seed) st += std::max(0.0f, v);
    if (st > 0.0) return std::max(0.0f, seed[e]) / st;
    return 1.0 / std::max(1, L.n_expert);
}

static bool gen1_promotion_profitable(const layer_tier & L, int e) {
    if (!g_gen1_lft || !llama_kernel_atlas::enabled()) return true;
    if (L.device_index < 0 || L.device_index >= (int)g_device_tiers.size() || L.expert_bytes == 0) return true;
    const auto & D = g_device_tiers[L.device_index];
    const bool prefill = g_runtime_state == RUNTIME_PREFILL;
    const auto phase = prefill ? llama_kernel_atlas::phase::prefill : llama_kernel_atlas::phase::decode;
    // Expert-local routed M is usually far smaller than ubatch M. Use the
    // observed per-layer selected-token density when available; otherwise use
    // the regime's conservative crossover point.
    int64_t m = prefill ? 32 : 1;
    if (L.routed_m_ewma > 0.0f) m = std::max<int64_t>(1, (int64_t)std::llround(L.routed_m_ewma));

    const double gpu_us = gen1_layer_pipeline_us(L, D.dev, phase, m, false);
    const double cpu_us = gen1_layer_pipeline_us(L, nullptr, phase, m, true);
    const double save_us = cpu_us - gpu_us;
    if (!(save_us > 0.0)) return false;

    const double horizon = prefill ? g_gen1_prefill_horizon_events : g_gen1_decode_horizon_events;
    const double expected_hits = std::max(0.0, horizon * gen1_route_share(L, e));
    double setup_us = llama_kernel_atlas::estimate_host_to_device_us(D.dev, L.expert_bytes);
    bool converted = false;
    for (const auto & kv : L.ws) {
        if (kv.second && kv.second->hot_converted) { converted = true; break; }
    }
    if (converted && L.canonical_expert_bytes > 0 && g_gen1_hot_convert_gbps > 0.0) {
        // Conversion reads canonical bytes and writes the hot representation.
        // Use a conservative aggregate host bandwidth estimate so a widened
        // cache entry must amortize both requantization and PCIe DMA.
        const double moved = (double)L.canonical_expert_bytes + (double)L.expert_bytes;
        setup_us += moved / (g_gen1_hot_convert_gbps * 1.0e9) * 1.0e6;
    }
    return expected_hits * save_us >= g_gen1_promotion_margin * setup_us;
}

// R4.6.0: publish the current canonical LUT into the route-position LUT.
// The first sentinel stays L.sentinel; each additional top-k position gets a
// distinct, exact-zero weight slot. This is metadata-only and never moves
// expert weights.
static void r460_refresh_route_lut(store & st, const layer_tier & L) {
    if (!st.route_lut || st.route_sentinels <= 1 || L.full_resident || L.sentinel < 0) {
        return;
    }
    GGML_ASSERT(st.route_lut->ne[0] == 1);
    GGML_ASSERT(st.route_lut->ne[1] == L.n_expert);
    GGML_ASSERT(st.route_lut->ne[2] == st.route_sentinels);

    std::vector<int32_t> route_lut((size_t) L.n_expert * (size_t) st.route_sentinels);
    for (int r = 0; r < st.route_sentinels; ++r) {
        for (int e = 0; e < L.n_expert; ++e) {
            int32_t slot = L.lut_host[(size_t) e];
            if (slot == L.sentinel) {
                slot = L.sentinel + r;
            }
            route_lut[(size_t) r * (size_t) L.n_expert + (size_t) e] = slot;
        }
    }
    ggml_backend_tensor_set(st.route_lut, route_lut.data(), 0, route_lut.size()*sizeof(int32_t));
}

static uint64_t g_repins = 0; // hot-set changes since init

static size_t   g_pool_bytes = 0; // LLAMA_EXPERT_RAMPOOL budget in bytes (0 = off)
static size_t   g_pool_alloc = 0; // resident pool bytes
static size_t   g_pool_fill_budget = 0; // remaining budget in current update()
static size_t   g_pool_fill_budget_per_update = 32ULL << 20; // R41: global, not per-layer
static uint64_t g_pool_fills = 0, g_pool_evictions = 0;
static uint64_t g_pool_hits = 0, g_pool_cold = 0;

static uint64_t g_fetch_us = 0;   // cumulative wall time in pool_fill() memcpy
static uint64_t g_steps = 0;      // update() calls (= graph computes)
static FILE *   g_route_log = nullptr; // actual-routing trace (co-opened with pred log)

// pre-gate predictor: immutable CPU mirrors of each MoE layer's router and
// ffn norm weights. The fused cold op reports its router input x through the
// predict hook; running the NEXT MoE layer's router on x (with its norm
// exactly reconstructed as w_next * (x / w_cur)) predicts that layer's
// experts one layer ahead of demand. No learned parameters: the predictor
// is the model's own gating function applied early.
struct pred_layer {
    int il = -1;
    int n_routed = 0;
    std::vector<float> norm;
    std::vector<float> gate;
};

static std::vector<pred_layer> g_pred;
static std::unordered_map<const void *, int> g_pred_ix; // counts->data -> g_pred index
static bool g_predict = false; // LLAMA_EXPERT_PREDICT=1 enables
static FILE * g_pred_log = nullptr; // LLAMA_EXPERT_PREDICT_LOG (debug)
static uint64_t g_pred_pushes = 0;

// prefetch probe: lets a cold op read an expert straight from a READY
// (fully memcpy'd, not yet published) pool slot instead of the mmap source.
// keyed by the store's ptrs->data; content is byte-identical either way, so
// a probe miss costs speed, never correctness.
struct probe_ctx {
    const std::atomic<int32_t> * lut;
    const std::atomic<int32_t> * states;
    const int32_t * owners;
    const char * pool;
    int64_t slot_bytes;
    int64_t pool_off;
};
static std::unordered_map<const void *, probe_ctx> g_probe_ix; // ptrs->data -> ctx
static std::atomic<uint64_t> g_probe_hits{0}, g_probe_miss{0};

static bool g_dirty = false;
static std::string g_sidecar_path;
static uint64_t g_fingerprint = 0;
static uint64_t g_legacy_fingerprint = 0;
static constexpr uint32_t TIER_SIDECAR_VERSION = 3; // R40_SIDECAR_V3
static bool g_sidecar_migration_pending = false;

static const char * pregate_probe(const void * key, int64_t e, const char * fallback) {
    auto it = g_probe_ix.find(key);
    if (it == g_probe_ix.end()) {
        return fallback;
    }
    const probe_ctx & c = it->second;
    const int32_t k = c.lut[e].load(std::memory_order_acquire);
    if (k >= 0 && c.states[k].load(std::memory_order_acquire) >= 2 && c.owners[k] == (int32_t) e) {
        g_probe_hits.fetch_add(1, std::memory_order_relaxed);
        return c.pool + (size_t) k*c.slot_bytes + c.pool_off;
    }
    g_probe_miss.fetch_add(1, std::memory_order_relaxed);
    return fallback;
}

static uint64_t fnv1a_64(const void * data, size_t len, uint64_t h = 14695981039346656037ULL) {
    const uint8_t * p = (const uint8_t *) data;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t) p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t fnv1a_64_str(const char * s, uint64_t h = 14695981039346656037ULL) {
    return fnv1a_64(s, strlen(s), h);
}

static uint64_t fnv1a_64_u64(uint64_t v, uint64_t h = 14695981039346656037ULL) {
    return fnv1a_64(&v, sizeof(v), h);
}

static int sidecar_layer_count(const llama_model & model) {
    const int n_main = model.hparams.n_layer();
    return h200_engine_enabled()
        ? std::min<int>((int) model.layers.size(),
                n_main + (int) model.hparams.n_layer_nextn)
        : n_main;
}

static uint64_t compute_legacy_fingerprint(const llama_model & model) {
    uint64_t h = 14695981039346656037ULL;
    const char * arch = llm_arch_name(model.arch);
    h = fnv1a_64_str(arch ? arch : "unknown", h);
    h = fnv1a_64_u64((uint64_t) model.size(), h);
    h = fnv1a_64_u64((uint64_t) model.n_tensors(), h);
    for (const auto & kv : model.tensors_by_name) {
        h = fnv1a_64_str(kv.first.c_str(), h);
        const ggml_tensor * t = kv.second;
        for (int i = 0; i < GGML_MAX_DIMS; i++) {
            h = fnv1a_64_u64((uint64_t) t->ne[i], h);
        }
    }
    return h;
}

static uint64_t compute_fingerprint(const llama_model & model) {
    uint64_t h = 14695981039346656037ULL;
    const char * arch = llm_arch_name(model.arch);
    h = fnv1a_64_str(arch ? arch : "unknown", h);
    h = fnv1a_64_u64((uint64_t) model.n_tensors(), h);
    h = fnv1a_64_u64((uint64_t) sidecar_layer_count(model), h);
    h = fnv1a_64_u64((uint64_t) model.hparams.n_layer_nextn, h);
    h = fnv1a_64_u64((uint64_t) model.hparams.n_expert, h);

    std::vector<std::pair<std::string, const ggml_tensor *>> schema;
    schema.reserve(model.tensors_by_name.size());
    for (const auto & kv : model.tensors_by_name) {
        schema.emplace_back(kv.first, kv.second);
    }
    std::sort(schema.begin(), schema.end(),
            [](const auto & a, const auto & b) { return a.first < b.first; });

    for (const auto & kv : schema) {
        h = fnv1a_64_str(kv.first.c_str(), h);
        const ggml_tensor * t = kv.second;
        h = fnv1a_64_u64((uint64_t) t->type, h);
        for (int i = 0; i < GGML_MAX_DIMS; i++) {
            h = fnv1a_64_u64((uint64_t) t->ne[i], h);
        }
    }
    return h;
}

static void save_sidecar();

static std::vector<std::vector<float>> load_sidecar(const llama_model & model) {
    std::vector<std::vector<float>> result;
    if (g_sidecar_path.empty()) {
        return result;
    }
    std::ifstream in(g_sidecar_path, std::ios::binary);
    if (!in) {
        TIER_LOG("%s: no sidecar at %s\n", __func__, g_sidecar_path.c_str());
        return result;
    }
    uint32_t version = 0;
    uint64_t fp = 0;
    in.read((char *) &version, sizeof(version));
    in.read((char *) &fp, sizeof(fp));
    if (!in || version < 1 || version > TIER_SIDECAR_VERSION) {
        TIER_LOG("%s: sidecar version mismatch (got %u, support 1..%u), ignoring\n",
                __func__, version, TIER_SIDECAR_VERSION);
        return result;
    }

    const int expected_layers = sidecar_layer_count(model);
    const int expected_experts = model.hparams.n_expert;
    uint32_t file_layers = 0;
    uint32_t file_experts = 0;

    if (version >= 3) {
        in.read((char *) &file_layers, sizeof(file_layers));
        in.read((char *) &file_experts, sizeof(file_experts));
        if (!in) {
            TIER_LOG("%s: truncated v3 sidecar header, ignoring\n", __func__);
            return result;
        }
    } else {
        // v1/v2 had no explicit shape. Infer rows exactly from the payload.
        const std::streampos body_pos = in.tellg();
        in.seekg(0, std::ios::end);
        const std::streamoff bytes = (std::streamoff) in.tellg();
        in.seekg(body_pos);
        const std::streamoff payload = bytes - (std::streamoff)(sizeof(uint32_t)+sizeof(uint64_t));
        const std::streamoff row_bytes =
                (std::streamoff) expected_experts * (std::streamoff) sizeof(float);
        if (payload < 0 || row_bytes <= 0 || payload % row_bytes != 0) {
            TIER_LOG("%s: legacy sidecar payload is not an integral [layer][expert] matrix, ignoring\n", __func__);
            return result;
        }
        file_layers = (uint32_t)(payload / row_bytes);
        file_experts = (uint32_t)expected_experts;
    }

    if ((int)file_layers != expected_layers || (int)file_experts != expected_experts) {
        TIER_LOG("%s: sidecar shape mismatch rows=%u/%d experts=%u/%d, ignoring\n",
                __func__, file_layers, expected_layers, file_experts, expected_experts);
        return result;
    }

    if (version == TIER_SIDECAR_VERSION) {
        if (fp != g_fingerprint) {
            TIER_LOG("%s: sidecar v3 fingerprint mismatch (got %016llx, want %016llx), ignoring\n",
                    __func__, (unsigned long long)fp,
                    (unsigned long long)g_fingerprint);
            return result;
        }
    } else {
        // Legacy identity was placement-sensitive (v1) or lacked explicit
        // NextN row metadata (early v2). Exact model-adjacent matrix shape is
        // sufficient for one-time migration; heat changes performance only.
        const bool legacy_match = fp == g_legacy_fingerprint;
        TIER_LOG("%s: R40_SIDECAR_V3 migrate v%u rows=%u experts=%u fp=%016llx legacy_match=%d -> stable=%016llx\n",
                __func__, version, file_layers, file_experts,
                (unsigned long long)fp, legacy_match ? 1 : 0,
                (unsigned long long)g_fingerprint);
        g_sidecar_migration_pending = true;
        g_dirty = true;
    }

    const int n_layer = (int)file_layers;
    const int n_expert = (int)file_experts;
    result.resize(n_layer);
    for (int il = 0; il < n_layer; il++) {
        result[il].resize(n_expert);
        in.read((char *) result[il].data(), n_expert * sizeof(float));
        if (!in) {
            TIER_LOG("%s: sidecar truncated at layer %d, ignoring\n", __func__, il);
            result.clear();
            return result;
        }
    }
    TIER_LOG("%s: loaded sidecar %s (version %u fingerprint %016llx stable %016llx)\n",
            __func__, g_sidecar_path.c_str(), version,
            (unsigned long long) fp, (unsigned long long) g_fingerprint);
    return result;
}

static void save_sidecar() {
    if (!g_dirty || g_sidecar_path.empty() || g_fingerprint == 0) {
        return;
    }
    const std::string tmp = g_sidecar_path + ".tmp";
    std::ofstream out(tmp, std::ios::binary);
    if (!out) {
        TIER_LOG("%s: cannot create %s\n", __func__, tmp.c_str());
        return;
    }
    const uint32_t version = TIER_SIDECAR_VERSION;
    const uint32_t file_layers = (uint32_t) g_layers.size();
    uint32_t file_experts = 0;
    for (const auto & L : g_layers) {
        if (!L.score.empty()) {
            file_experts = (uint32_t)L.score.size();
            break;
        }
    }
    out.write((const char *) &version, sizeof(version));
    out.write((const char *) &g_fingerprint, sizeof(g_fingerprint));
    out.write((const char *) &file_layers, sizeof(file_layers));
    out.write((const char *) &file_experts, sizeof(file_experts));
    // Sidecar is a dense [n_layer][n_expert] array.  The loader reads one
    // row for every transformer layer, including non-MoE layers.  Do not skip
    // empty layers or every following layer becomes shifted and the file is
    // eventually reported as truncated.
    const size_t sidecar_n_expert = (size_t)file_experts;
    std::vector<float> empty_score(sidecar_n_expert, 0.0f);

    for (const auto & L : g_layers) {
        if (L.score.size() == sidecar_n_expert) {
            out.write((const char *) L.score.data(),
                      L.score.size() * sizeof(float));
        } else {
            out.write((const char *) empty_score.data(),
                      empty_score.size() * sizeof(float));
        }
    }
    out.close();
    if (!out) {
        TIER_LOG("%s: write failed for %s\n", __func__, tmp.c_str());
        std::remove(tmp.c_str());
        return;
    }
#if defined(_WIN32)
    const bool ok = MoveFileExA(tmp.c_str(), g_sidecar_path.c_str(), MOVEFILE_REPLACE_EXISTING) != 0;
#else
    const bool ok = std::rename(tmp.c_str(), g_sidecar_path.c_str()) == 0;
#endif
    if (!ok) {
        TIER_LOG("%s: rename failed for %s\n", __func__, g_sidecar_path.c_str());
        std::remove(tmp.c_str());
    } else {
        g_dirty = false;
        g_sidecar_migration_pending = false;
        TIER_LOG("%s: R40_SIDECAR_V3 saved sidecar %s rows=%u experts=%u fingerprint=%016llx\n",
                __func__, g_sidecar_path.c_str(), file_layers, file_experts,
                (unsigned long long)g_fingerprint);
    }
}

// demand-fetch staging ring (LLAMA_EXPERT_PREAD): bounded, page-aligned,
// owned by the cold path, separate from the score-managed demand pool. the
// first compute thread to touch a pool-miss expert claims a slot and preads
// the expert's slices (all tiered tensors of its layer) from the model file;
// threads claiming different experts pread in parallel; a thread needing an
// in-flight expert waits on the slot word. a slot is reclaimable only by a
// claim from a different layer's op: cold ops are serialized by the
// threadpool, so a slot keyed by another layer has no live readers. no
// pool/lut/score metadata is touched here; update() stays the single writer.
// slot word: bits [0:2) state (0 free / 1 claimed / 2 ready), [2:34) expert,
// [34:64) layer - one atomic word so claim+key is a single CAS.
static char * g_stage_base = nullptr;
static size_t g_stage_stride = 0; // page-aligned slot stride
static int    g_stage_n = 0;
static std::unique_ptr<std::atomic<uint64_t>[]> g_stage_word; // [g_stage_n]
static const char * g_stage_mmap = nullptr; // model mmap base (offset math)
static std::atomic<uint64_t> g_stage_fetches{0}, g_stage_bytes{0};
static std::atomic<uint64_t> g_stage_stalls{0}, g_stage_fallbacks{0}, g_stage_fails{0};
static bool g_stage_fail_test = false; // LLAMA_EXPERT_PREAD_FAIL (test-only)

struct stage_ctx {
    int          il;
    int64_t      pool_off; // this tensor's offset within a slot
    const char * w_data;   // mmap base of the tensor (residency check)
    int64_t      slice;    // per-expert bytes of this tensor
};
static std::unordered_map<const void *, stage_ctx> g_stage_ix; // ptrs->data -> ctx

static uint64_t stage_word(int il, int64_t e, uint64_t st) {
    return ((uint64_t) il << 34) | ((uint64_t) e << 2) | st;
}

static const char * stage_fetch(const void * key, int64_t e, const char * fallback) {
    auto it = g_stage_ix.find(key);
    if (it == g_stage_ix.end()) {
        return fallback;
    }
    const stage_ctx & c = it->second;
    if (fallback != c.w_data + e*c.slice) {
        return fallback; // resident: demand pool or a READY spec slot
    }
    const uint64_t mykey = stage_word(c.il, e, 0);
    for (int attempt = 0; attempt < 4; attempt++) {
        int cand = -1;
        uint64_t candw = 0;
        for (int k = 0; k < g_stage_n; k++) {
            const uint64_t w = g_stage_word[k].load(std::memory_order_acquire);
            const uint64_t st = w & 3;
            if (st != 0 && (w & ~3ull) == mykey) {
                if (st == 2) {
                    return g_stage_base + (size_t) k*g_stage_stride + c.pool_off;
                }
                // claimed by another thread: wait for the fill to finish
                g_stage_stalls.fetch_add(1, std::memory_order_relaxed);
                uint64_t v = w;
                int spins = 0;
                while ((v = g_stage_word[k].load(std::memory_order_acquire)) == w) {
                    if ((++spins & 0x3FF) == 0) {
                        std::this_thread::yield();
                    }
                }
                if ((v & ~3ull) == mykey && (v & 3) == 2) {
                    return g_stage_base + (size_t) k*g_stage_stride + c.pool_off;
                }
                g_stage_fallbacks.fetch_add(1, std::memory_order_relaxed);
                return fallback; // fill failed: mmap fallback
            }
            if (cand < 0 && (st == 0 || (st == 2 && (int) (w >> 34) != c.il))) {
                cand  = k;
                candw = w;
            }
        }
        if (cand < 0) {
            break; // ring full of live slots: mmap fallback
        }
        if (!g_stage_word[cand].compare_exchange_strong(candw, mykey | 1,
                std::memory_order_acq_rel, std::memory_order_acquire)) {
            continue; // lost the claim race: rescan
        }
        char * slot = g_stage_base + (size_t) cand*g_stage_stride;
        size_t total = 0;
        bool ok = !g_stage_fail_test;
        if (ok) {
            const layer_tier & L = g_layers[c.il];
            for (const auto & kv : L.ws) {
                const size_t slice = ggml_nbytes(kv.first)/L.n_expert;
                const size_t off = (size_t) ((const char *) kv.first->data - g_stage_mmap) + (size_t) e*slice;
                if (tier_pread_list(slot + kv.second->pool_off, {{off, slice}}) != (ssize_t) slice) {
                    ok = false;
                    break;
                }
                total += slice;
            }
        }
        if (ok) {
            g_stage_word[cand].store(mykey | 2, std::memory_order_release);
            g_stage_fetches.fetch_add(1, std::memory_order_relaxed);
            g_stage_bytes.fetch_add(total, std::memory_order_relaxed);
            return slot + c.pool_off;
        }
        g_stage_word[cand].store(0, std::memory_order_release);
        const uint64_t nf = g_stage_fails.fetch_add(1, std::memory_order_relaxed) + 1;
        if (nf <= 3 || (nf & (nf - 1)) == 0) { // rate-limited
            TIER_LOG("%s: pread failed (%llu total), mmap fallback\n", __func__, (unsigned long long) nf);
        }
        return fallback;
    }
    g_stage_fallbacks.fetch_add(1, std::memory_order_relaxed);
    return fallback;
}

// prefetch worker: drains predicted (layer, expert) pairs mid-step, claiming
// FREE pool slots via CAS (FILLING), memcpy'ing from the mmap source, then
// release-storing READY. owns state 1 only; the update() window owns 0/2/3.
static std::deque<std::pair<int32_t, int32_t>> g_work_q; // (g_pred target index, expert)
static std::mutex g_work_mu;
static std::condition_variable g_work_cv;
static bool g_work_exit = false;
static std::vector<std::thread> g_workers;
static std::atomic<int64_t> g_work_inflight{0};
static int64_t g_work_budget = 64*1024*1024; // LLAMA_EXPERT_PREFETCH_MB
static size_t g_poolB_bytes = 0;   // LLAMA_EXPERT_PREFETCH_GB (default 0 = off)
static size_t g_poolB_alloc = 0;
static int g_n_workers = 2;        // LLAMA_EXPERT_PREFETCH_THREADS (clamp 1..8)
static int g_numa_preferred_node = 0; // preferred NUMA node for CPU expert pages

static std::atomic<uint64_t> g_pred_step{0}; // window tick for lastB timestamps
static uint64_t g_predB_evict = 0; // timestamp evictions by the window
static uint64_t g_pred_fills = 0, g_pred_published = 0;
static uint64_t g_pred_drop_hot = 0, g_pred_drop_dup = 0, g_pred_drop_budget = 0, g_pred_drop_full = 0;

static void prefetch_fill(int pi, int e) {
    layer_tier & L = g_layers[g_pred[pi].il];
    if (!L.poolB) {
        return;
    }
    if (tier_atomic_load_i32(&L.lut_host[e]) != L.sentinel) {
        g_pred_drop_hot++;
        return; // hot already
    }
    if (L.pool_lut[e].load(std::memory_order_acquire) >= 0) {
        g_pred_drop_dup++;
        return; // in the demand pool already
    }
    const int64_t step = (int64_t) g_pred_step.load(std::memory_order_relaxed);
    const int32_t k0 = L.lutB[e].load(std::memory_order_acquire);
    if (k0 >= 0) {
        L.lastB[k0].store(step, std::memory_order_release); // refresh on re-prediction
        g_pred_drop_dup++;
        return;
    }
    if (g_work_inflight.load(std::memory_order_relaxed) + (int64_t) L.pool_slot_bytes > g_work_budget) {
        g_pred_drop_budget++;
        return;
    }
    // claim a FREE slot; never evict - the window keeps ~25% of slots free
    int k = -1;
    for (int i = 0; i < L.n_slotsB; i++) {
        int32_t free_state = 0;
        if (L.stateB[i].compare_exchange_strong(free_state, 1, std::memory_order_acquire)) {
            k = i;
            break;
        }
    }
    if (k < 0) {
        g_pred_drop_full++;
        return;
    }
    int32_t expect = -1;
    if (!L.lutB[e].compare_exchange_strong(expect, k, std::memory_order_release)) {
        // another worker won; free the slot, refresh the winner's timestamp
        L.stateB[k].store(0, std::memory_order_release);
        L.lastB[expect].store(step, std::memory_order_release);
        g_pred_drop_dup++;
        return;
    }
    L.ownersB[k] = e;
    L.lastB[k].store(step, std::memory_order_relaxed);
    g_work_inflight.fetch_add((int64_t) L.pool_slot_bytes, std::memory_order_relaxed);
    for (auto & kv : L.ws) {
        store & st = *kv.second;
        const size_t slice = ggml_nbytes(kv.first)/L.n_expert;
        memcpy(L.poolB + (size_t) k*L.pool_slot_bytes + st.pool_off, (const char *) kv.first->data + slice*e, slice);
    }
    L.stateB[k].store(2, std::memory_order_release);
    g_work_inflight.fetch_sub((int64_t) L.pool_slot_bytes, std::memory_order_relaxed);
    g_pred_fills++;
}

static void prefetch_worker(int numa_node) {
    // Set thread affinity to the specified NUMA node (Phase 9)
    if (g_numa_initialized && numa_node >= 0 && numa_node < g_numa_topo.n_nodes) {
        llama_cpu_mask_t mask;
        llama_cpu_mask_from_numa_node(&mask, &g_numa_topo, numa_node);
        if (llama_cpu_mask_count(&mask) > 0) {
            llama_cpu_set_affinity_current(&mask);
        }
    }

    std::unique_lock<std::mutex> lk(g_work_mu);
    for (;;) {
        g_work_cv.wait(lk, [] { return g_work_exit || !g_work_q.empty(); });
        if (g_work_exit) {
            return;
        }
        const auto req = g_work_q.front();
        g_work_q.pop_front();
        lk.unlock();
        prefetch_fill(req.first, req.second);
        lk.lock();
    }
}

static void pred_shutdown() {
    if (!g_workers.empty()) {
        { std::lock_guard<std::mutex> lk(g_work_mu); g_work_exit = true; }
        g_work_cv.notify_all();
        for (auto & t : g_workers) {
            t.join();
        }
    }
}

// called from ggml_compute_forward_moe_cold at ith==0
static void pregate_hook(const ggml_tensor * counts, const ggml_tensor * x) {
    static uint64_t seq = 0;
    const uint64_t cur_seq = seq++; // unconditional: one per op call, aligned with the trace seq
    if (!counts || !counts->data || x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float)) {
        return;
    }
    auto it = g_pred_ix.find(counts->data);
    if (it == g_pred_ix.end() || it->second + 1 >= (int) g_pred.size()) {
        return;
    }
    const pred_layer & cur = g_pred[it->second];
    const pred_layer & nxt = g_pred[it->second + 1];
    const int64_t ne0 = x->ne[0];
    if ((int64_t) cur.norm.size() != ne0 || (int64_t) nxt.norm.size() != ne0) {
        return;
    }
    const int64_t n_exp = (int64_t) (nxt.gate.size()/ne0);
    thread_local std::vector<float> hv, lg;
    thread_local std::vector<int32_t> idx;
    hv.resize(ne0);
    lg.resize(n_exp);
    idx.resize(n_exp);
    const int K = nxt.n_routed;
    for (int64_t t = 0; t < x->ne[1]; t++) {
        const float * xt = (const float *) ((const char *) x->data + t*x->nb[1]);
        for (int64_t i = 0; i < ne0; i++) {
            const float w = cur.norm[i];
            hv[i] = nxt.norm[i]*(w*w > 1e-12f ? xt[i]/w : 0.0f);
        }
        for (int64_t e = 0; e < n_exp; e++) {
            const float * g = nxt.gate.data() + (size_t) e*ne0;
            float s = 0.0f;
            for (int64_t i = 0; i < ne0; i++) {
                s += g[i]*hv[i];
            }
            lg[e] = s;
        }
        for (int64_t e = 0; e < n_exp; e++) {
            idx[e] = (int32_t) e;
        }
        std::partial_sort(idx.begin(), idx.begin() + K, idx.end(),
                [&](int32_t a, int32_t b) { return lg[a] > lg[b]; });
        if (g_pred_log) {
            fprintf(g_pred_log, "%llu,%lld,%d", (unsigned long long) cur_seq, (long long) x->ne[1], nxt.il);
            for (int k = 0; k < K; k++) {
                fprintf(g_pred_log, ",%d", idx[k]);
            }
            fprintf(g_pred_log, "\n");
        }
        if (!g_workers.empty()) {
            std::lock_guard<std::mutex> lk(g_work_mu);
            if (g_work_q.size() < 4096) {
                layer_tier & LT = g_layers[nxt.il];
                for (int k = 0; k < K; k++) {
                    if (LT.pool_lut && LT.pool_lut[idx[k]].load(std::memory_order_relaxed) >= 0) {
                        continue; // already in demand pool
                    }
                    g_work_q.emplace_back((int32_t) (it->second + 1), idx[k]);
                }
            }
        }
        g_pred_pushes++;
    }
    if (!g_workers.empty()) {
        g_work_cv.notify_one();
    }
}

static void pred_init(const llama_model & model) {
    if (!g_predict) {
        return;
    }
    if (h200_engine_enabled()) {
        // The current predictor callback is emitted only by CPU MOE_COLD.
        // H200_MOE_ROUTED executes in CUDA and never reaches that hook.
        TIER_LOG("%s: R42 predictor disabled: CPU pregate hook is unreachable under H200_MOE_ROUTED\n",
                __func__);
        return;
    }
    const int n_layer = model.hparams.n_layer();
    std::vector<float> raw;
    size_t mirror_bytes = 0;
    for (int il = 0; il < n_layer; il++) {
        if (g_layers[il].ws.empty() || !g_layers[il].sd) {
            continue;
        }
        const ggml_tensor * gate = model.layers[il].ffn_gate_inp;
        // pre-router norm: ffn_norm on classic archs, attn_post_norm on the
        // hybrid qwen35/qwen36 archs (GGUF post_attention_norm)
        const ggml_tensor * norm = model.layers[il].ffn_norm;
        if (!norm) {
            norm = model.layers[il].attn_post_norm;
        }
        if (!gate || !norm || gate->type != GGML_TYPE_F32 || norm->type != GGML_TYPE_F32) {
            continue;
        }
        const int64_t ne0 = gate->ne[0];
        const int64_t n_exp = gate->ne[1];
        if (n_exp != g_layers[il].n_expert || norm->ne[0] != ne0) {
            continue;
        }
        pred_layer pl;
        pl.il = il;
        pl.n_routed = model.hparams.n_expert_used();
        pl.norm.resize(ne0);
        pl.gate.resize((size_t) n_exp*ne0);
        ggml_backend_tensor_get(norm, pl.norm.data(), 0, ne0*sizeof(float));
        ggml_backend_tensor_get(gate, pl.gate.data(), 0, (size_t) n_exp*ne0*sizeof(float));
        g_pred_ix[g_layers[il].sd->counts->data] = (int) g_pred.size();
        g_pred.push_back(std::move(pl));
        mirror_bytes += (size_t) (n_exp + 1)*ne0*sizeof(float);
    }
    const bool want_worker = g_predict && g_poolB_bytes > 0 && g_pred.size() >= 2;
    if (g_pred.size() >= 2 && (g_pred_log || want_worker)) {
        tier_resolve_moe_hooks();
        MOE_PREDICT_HOOK(pregate_hook);
    }
    if (want_worker) {
        for (auto & kv : g_stores) {
            store & st = kv.second;
            if (!st.ptrs || !st.ptrs->data) {
                continue;
            }
            layer_tier & L = g_layers[st.il];
            if (!L.poolB || L.n_slotsB <= 0) {
                continue;
            }
            probe_ctx c{ L.lutB.get(), L.stateB.get(), L.ownersB.data(),
                         L.poolB, (int64_t) L.pool_slot_bytes, (int64_t) st.pool_off };
            g_probe_ix[st.ptrs->data] = c;
        }
        tier_resolve_moe_hooks();
        MOE_PROBE_HOOK(pregate_probe);
        for (int i = 0; i < g_n_workers; i++) {
            // Distribute workers across NUMA nodes (round-robin)
            int numa_node = g_numa_initialized ? (i % g_numa_topo.n_nodes) : -1;
            g_workers.emplace_back(prefetch_worker, numa_node);
        }
        atexit(pred_shutdown); // registered after dump_stats: runs first (reverse order)
    }
    char wrk[64] = "";
    if (want_worker) {
        snprintf(wrk, sizeof(wrk), ", prefetching (%d threads)", g_n_workers);
    }
    TIER_LOG("%s: pre-gate predictor: %zu layers, %.1f MiB mirrors%s\n", __func__,
            g_pred.size(), (double) mirror_bytes/(1024.0*1024.0),
            want_worker ? wrk : (g_pred.size() >= 2 && g_pred_log ? ", logging" : " (inactive)"));
}



// RAM pool (LLAMA_EXPERT_RAMPOOL): per-layer contiguous blocks, one tier
// below VRAM. cold ops read weights through store::ptrs (pool slot or mmap
// fallback). all mutations happen on the host between compute steps (post
// sched sync); the compute threads only read the tables, lock-free.
#define POOL_ALIGN 64

static size_t pool_align(size_t n) {
    return (n + POOL_ALIGN - 1) & ~(size_t) (POOL_ALIGN - 1);
}

// point every store's ptrs[e] at the expert's current location
static void pool_publish(layer_tier & L, int e) {
    const int k = L.pool_lut[e];
    for (auto & kv : L.ws) {
        store & st = *kv.second;
        if (!st.ptrs) {
            continue;
        }
        const size_t slice = ggml_nbytes(kv.first)/L.n_expert;
        const char * addr = k >= 0 ? L.pool + (size_t) k*L.pool_slot_bytes + st.pool_off
                                   : (const char *) kv.first->data + slice*e;
        ((int64_t *) st.ptrs->data)[e] = (int64_t) (uintptr_t) addr;
        if (L.mapped_pool_registered && k >= 0 &&
                ((size_t)k + 1)*L.pool_slot_bytes <= L.mapped_pool_bytes) {
            const uint64_t daddr = L.mapped_pool_device_base + (uint64_t) k*L.pool_slot_bytes + st.pool_off;
            if (kv.first == L.gate_src && e < (int) L.mapped_gate_device.size()) L.mapped_gate_device[e] = daddr;
            if (kv.first == L.up_src   && e < (int) L.mapped_up_device.size())   L.mapped_up_device[e]   = daddr;
            if (kv.first == L.down_src && e < (int) L.mapped_down_device.size()) L.mapped_down_device[e] = daddr;
        } else {
            if (kv.first == L.gate_src && e < (int) L.mapped_gate_device.size()) L.mapped_gate_device[e] = 0;
            if (kv.first == L.up_src   && e < (int) L.mapped_up_device.size())   L.mapped_up_device[e]   = 0;
            if (kv.first == L.down_src && e < (int) L.mapped_down_device.size()) L.mapped_down_device[e] = 0;
        }
    }
}

// copy expert e from the mmap source into pool slot k and publish it; the
// mmap copy is dropped afterwards: the pool is the sole resident copy
static void pool_fill(layer_tier & L, int k, int e) {
    int32_t free_state = 0;
    if (!L.pool_slot_state[k].compare_exchange_strong(free_state, 3, std::memory_order_acquire)) {
        return;
    }
    const int64_t t0 = ggml_time_us();
    for (auto & kv : L.ws) {
        store & st = *kv.second;
        const size_t slice = ggml_nbytes(kv.first)/L.n_expert;
        const char * src = (const char *) kv.first->data + slice*e;
        memcpy(L.pool + (size_t) k*L.pool_slot_bytes + st.pool_off, src, slice);
        if (st.poolable) {
            tier_madvise(src, slice, true);
        }
    }
    g_fetch_us += (uint64_t)(ggml_time_us() - t0);
    L.pool_slot_expert[k] = e;
    L.pool_lut[e] = k;
    L.pool_dwell[k] = 0;
    pool_publish(L, e);
    g_pool_fills++;

    // Do not stage into the transport scratch buffer here. The transport is
    // deliberately separate from the real w_hot promotion path; copying an
    // expert into an unattached scratch allocation would waste PCIe bandwidth
    // and, in the old prototype, leaked staging slots. Production promotion
    // remains in maybe_update() until destination-bound async tensor sets are
    // wired and correctness-gated.
}

static void pool_evict(layer_tier & L, int k) {
    const int e = L.pool_slot_expert[k];
    if (e < 0) {
        return;
    }
    L.pool_slot_expert[k] = -1;
    L.pool_lut[e] = -1;
    L.pool_slot_state[k].store(0, std::memory_order_release);
    L.pool_dwell[k] = 0;
    pool_publish(L, e); // back to the mmap fallback
    g_pool_evictions++;
}

static bool parse_heat_csv(const std::string & path, int n_layer,
        std::vector<std::vector<std::pair<int64_t, int32_t>>> & heat) {
    std::ifstream in(path);
    if (!in) {
        LLAMA_LOG_ERROR("%s: cannot open heat csv '%s'\n", __func__, path.c_str());
        return false;
    }
    heat.resize(n_layer);
    std::string line;
    std::getline(in, line); // header
    while (std::getline(in, line)) {
        std::stringstream ss(line);
        std::string tok;
        std::vector<int64_t> vals;
        while (std::getline(ss, tok, ',')) {
            vals.push_back(std::stoll(tok));
        }
        if (vals.size() < 3) {
            continue;
        }
        const int il = (int) vals[0];
        if (il < 0 || il >= n_layer) {
            continue;
        }
        heat[il].emplace_back(vals[2], (int32_t) vals[1]);
    }
    return true;
}

// Publish one completed destination-bound promotion. The stager owns only
// transfer completion; this function is the sole transition that makes the new
// expert reachable by the model graph.
static void publish_pending_promotion(layer_tier & L) {
    if (!L.pending.active || !L.stager) {
        return;
    }

    const int ready = llama_expert_stager_poll(L.stager, L.pending.stage_slot);
    if (ready == 0) {
        g_async_pending_steps++;
        return;
    }
    if (ready < 0) {
        // Fail closed: the slot remains unreachable and both experts stay cold.
        // Release only if the stager recognizes the slot lifecycle; release is
        // blocking-safe and used here solely on an invalid terminal state.
        llama_expert_stager_release_slot(L.stager, L.pending.stage_slot);
        L.pending = {};
        g_async_submit_fail++;
        return;
    }

    const int si   = L.pending.slot;
    const int enew = L.pending.expert_new;

    // Destination bytes are complete. Publish the host routing view first,
    // then copy the tiny LUT to each backend-local store. The previous victim
    // was already demoted before H2D began and therefore remains cold.
    tier_atomic_store_i32(&L.lut_host[enew], si);
    L.slot_expert[si] = enew;
    L.dwell[si] = 0;
    if (si >= 0 && si < (int) L.slot_state.size()) {
        L.slot_state[si] = 0; // probationary
    }

    for (auto & kv : L.ws) {
        store & st = *kv.second;
        ggml_backend_tensor_set(st.lut, L.lut_host.data(), 0, L.n_expert*sizeof(int32_t));
        r460_refresh_route_lut(st, L);
        int32_t * m = (int32_t *) st.mask->data;
        m[enew] = 0;
    }

    // If the promoted expert still has a RAM-pool copy, recycle it only after
    // publication. The H2D transaction copied from pinned staging memory, so
    // the pool is no longer part of the transfer lifetime.
    if (L.pool && L.pool_lut && L.pool_lut[enew] >= 0) {
        const int k = L.pool_lut[enew];
        if (L.pool_slot_state[k].load(std::memory_order_acquire) != 1) {
            L.pool_slot_expert[k] = -1;
            L.pool_slot_state[k].store(0, std::memory_order_release);
            L.pool_lut[enew] = -1;
            L.pool_dwell[k] = 0;
            pool_publish(L, enew);
            g_pool_evictions++;
        }
    }

    llama_expert_stager_release_slot(L.stager, L.pending.stage_slot);
    L.pending = {};
    g_repins++;
    g_async_publish++;
}

// consume selection counts, update decayed scores + cumulative stats, and
// (LLAMA_EXPERT_ADAPT) repin at most one slot. called after graph compute has
// synchronized, so a victim slot can safely be made unreachable before an
// async overwrite begins.
static void maybe_update(layer_tier & L) {
    if (!L.sd || !L.sd->counts->data) {
        return;
    }

    // FULL_RESIDENT layers: no adaptation needed, all experts always hot.
    // No counts, no scores, no adaptation. Skip entirely.
    if (L.full_resident) {
        return;
    }

    int32_t * cnt = (int32_t *) L.sd->counts->data;
    const int n = L.n_expert;
    if (cnt[n] == 0) {
        // No routing counts need attribution, so a completed transfer may be
        // published immediately without risking old-mask/new-mask skew.
        publish_pending_promotion(L);
        return;
    }
    const int32_t * mask = (const int32_t *) L.sd->mask->data;

    static const float decay = [] {
        const char * e = getenv("LLAMA_EXPERT_DECAY");
        return e ? (float) atof(e) : 0.999f;
    }();

    const uint64_t step_total = (uint64_t) cnt[n];

    // Measurement-only exact per-graph route histogram.  One CSV row per MoE
    // layer per graph: step,phase,layer,total,c0..c255.  This is intentionally
    // independent of the gateway/operator trace path, so it captures all top-k
    // selections even when cb_eval observes only fragments of a prefill graph.
    // Disabled unless LLAMA_EXPERT_ROUTE_HIST points to a file.
    if (const char * route_path = std::getenv("LLAMA_EXPERT_ROUTE_HIST"); route_path && *route_path) {
        static std::mutex route_mu;
        static FILE * route_f = nullptr;
        static std::string route_open_path;
        std::lock_guard<std::mutex> route_lock(route_mu);
        if (!route_f || route_open_path != route_path) {
            if (route_f) std::fclose(route_f);
            route_f = std::fopen(route_path, "a");
            route_open_path = route_path;
            if (route_f) {
                std::fprintf(route_f, "# llama-expert-route-hist-v1 n_expert=%d\n", n);
                std::fprintf(route_f, "# step,phase,layer,total,c0..cN-1\n");
                std::fflush(route_f);
            }
        }
        if (route_f) {
            const char * phase =
                g_runtime_state == RUNTIME_PREFILL ? "prefill" :
                g_runtime_state == RUNTIME_DECODE ? "decode" :
                g_runtime_state == RUNTIME_TRANSITION ? "transition" : "idle";
            std::fprintf(route_f, "%llu,%s,%d,%llu",
                    (unsigned long long) g_steps, phase, L.il,
                    (unsigned long long) step_total);
            for (int e = 0; e < n; ++e) std::fprintf(route_f, ",%d", cnt[e]);
            std::fputc('\n', route_f);
            std::fflush(route_f);
        }
    }

    // Request-local cache heat is fast-decaying and only reinforced by decode.
    // This gives the HBM replacement policy three distinct signals: permanent
    // decode prior, current-request locality, and transition prediction.
    if (g_runtime_state == RUNTIME_DECODE || g_runtime_state == RUNTIME_TRANSITION) {
        for (int e = 0; e < n; ++e) L.decode_recent[e] *= g_request_recent_decay;
    }

    uint64_t step_cold = 0;
    int active_experts = 0;
    for (int e = 0; e < n; e++) {
        if (cnt[e] > 0) {
            g_dirty = true;
            active_experts++;
        }
        L.score[e] = L.score[e]*decay + (float) cnt[e];
        L.cum[e]  += (uint64_t) cnt[e];
        // Keep phase-local counters independent from the seeded historical
        // sidecar counts.  These are runtime observations only.
        if (g_runtime_state == RUNTIME_PREFILL) {
            L.cum_prefill[e] += (uint64_t) cnt[e];
        } else if (g_runtime_state == RUNTIME_DECODE || g_runtime_state == RUNTIME_TRANSITION) {
            L.cum_decode[e] += (uint64_t) cnt[e];
            L.decode_recent[e] += (float) cnt[e];
        }
        if (mask[e]) {
            step_cold += (uint64_t) cnt[e];
            L.cum_cold += (uint64_t) cnt[e];
            if (L.pool) {
                g_pool_cold += (uint64_t) cnt[e];
                if (L.pool_lut[e] >= 0) {
                    g_pool_hits += (uint64_t) cnt[e];
                }
            }
        }
        cnt[e] = 0;
    }
    L.cum_total += step_total;
    L.cum_graphs++;
    if (active_experts > 0) {
        const float routed_m = (float) step_total / (float) active_experts;
        L.routed_m_ewma = L.routed_m_ewma > 0.0f
            ? 0.90f*L.routed_m_ewma + 0.10f*routed_m
            : routed_m;
    }
    cnt[n] = 0;

    if (step_total > 0) {
        const float cold_now = (float) step_cold / (float) step_total;
        if (!L.cold_ewma_initialized) {
            L.cold_ewma = cold_now;
            L.cold_ewma_initialized = true;
        } else {
            L.cold_ewma += g_adapt_cold_ewma_alpha * (cold_now - L.cold_ewma);
        }
    }

    // Counts above belong to the graph that used the OLD residency mask.
    // Only after consuming them may a completed DMA transaction publish its
    // new LUT/mask. Publishing before accounting subtly attributed the prior
    // graph to the new residency and biased cold-rate/adaptation statistics.
    publish_pending_promotion(L);

    // publish completed prefetch fills (READY -> RESIDENT); recycle any whose
    // expert went hot mid-fill or that pool A picked up. then keep ~25% of
    // slots free for the worker by evicting the oldest-timestamped.
    if (L.poolB && L.n_slotsB > 0) {
        for (int k = 0; k < L.n_slotsB; k++) {
            if (L.stateB[k].load(std::memory_order_acquire) != 2) {
                continue;
            }
            const int32_t e = L.ownersB[k];
            if (tier_atomic_load_i32(&L.lut_host[e]) != L.sentinel || L.pool_lut[e].load(std::memory_order_relaxed) >= 0) {
                L.lutB[e].store(-1, std::memory_order_release);
                L.ownersB[k] = -1;
                L.stateB[k].store(0, std::memory_order_release);
                continue;
            }
            L.stateB[k].store(3, std::memory_order_release);
            g_pred_published++;
        }
        int free_n = 0;
        for (int k = 0; k < L.n_slotsB; k++) {
            if (L.stateB[k].load(std::memory_order_acquire) == 0) {
                free_n++;
            }
        }
        const int target = L.n_slotsB/4 + 1;
        while (free_n < target) {
            int kv = -1;
            int64_t tmin = INT64_MAX;
            for (int k = 0; k < L.n_slotsB; k++) {
                const int32_t st = L.stateB[k].load(std::memory_order_acquire);
                if (st != 2 && st != 3) {
                    continue;
                }
                const int64_t v = L.lastB[k].load(std::memory_order_acquire);
                if (v < tmin) {
                    tmin = v;
                    kv = k;
                }
            }
            if (kv < 0) {
                break;
            }
            const int32_t e = L.ownersB[kv];
            if (e >= 0) {
                L.lutB[e].store(-1, std::memory_order_release);
            }
            L.ownersB[kv] = -1;
            L.stateB[kv].store(0, std::memory_order_release);
            g_predB_evict++;
            free_n++;
        }
    }

    if (!g_adapt) {
        return;
    }

    // Continue collecting routing statistics while H2D overlaps the next
    // graph, but never reuse this layer's destination slot until publication.
    if (L.pending.active) {
        g_async_busy++;
        return;
    }

    for (int s = 0; s < L.n_slots; s++) {
        L.dwell[s]++;
        // Transition probationary slots to protected after sufficient dwell
        // and score. Protected slots resist eviction unless score drops.
        const int e = L.slot_expert[s];
        if (e >= 0 && L.slot_state[s] == 0 && L.dwell[s] >= g_adapt_min_dwell && L.score[e] > 2.0f) {
            L.slot_state[s] = 1; // promote to protected
        }
    }

    // Synchronous promotion is expensive today. Do not stop collecting
    // routing statistics, but only permit replacement in staggered windows.
    const uint64_t required_warmup = g_runtime_state == RUNTIME_DECODE ? 1u : (uint64_t) g_adapt_warmup;
    if (L.cum_graphs < required_warmup) { g_adapt_deferred++; return; }

    int effective_interval = g_adapt_interval;
    if (g_runtime_state == RUNTIME_DECODE && L.cold_ewma_initialized && L.cold_ewma >= g_adapt_cold_high) {
        // Drain phase-transition/request misses at the capacity of the shared
        // device staging ring instead of letting all ~75 layers submit at once.
        const int nl = std::max<int>(1, (int)g_layers.size());
        effective_interval = std::max(1, (nl + g_decode_promotions_per_graph - 1) / g_decode_promotions_per_graph);
    } else if (g_adapt_cold_gate && L.cold_ewma_initialized) {
        if (L.cold_ewma < g_adapt_cold_low) {
            effective_interval = g_adapt_interval_low;
        } else if (L.cold_ewma < g_adapt_cold_mid) {
            effective_interval = g_adapt_interval_mid;
        } else if (L.cold_ewma < g_adapt_cold_high) {
            effective_interval = g_adapt_interval_high;
        } else {
            effective_interval = g_adapt_interval_urgent;
        }
    }
    effective_interval = std::max(1, effective_interval);

    if (effective_interval > 1) {
        const uint64_t since_warmup = L.cum_graphs - required_warmup;

        const uint64_t n_layers =
                g_layers.empty() ? 1 : (uint64_t) g_layers.size();

        // Spread layers across each layer's pressure-selected cadence. High
        // cold-rate layers receive more opportunities while solved layers
        // quietly fall back to 256/512-step maintenance cadence.
        const uint64_t phase =
                ((uint64_t) L.il * (uint64_t) effective_interval) / n_layers;

        if ((since_warmup % (uint64_t) effective_interval) != phase) {
            g_adapt_deferred++;
            return;
        }
    }

    g_adapt_windows++;

    // Segmented/LFU-like cache replacement with hysteresis:
    // Protected slots resist eviction; probationary slots are fair game.
    // Prefill pollution protection: prefer evicting slots holding experts
    // that were activated mostly during prefill, not decode.
    //
    // Scoring for eviction:
    //   score[e] = residency value (frequency * miss_penalty / bytes)
    //   decode_ratio[e] = cum_decode[e] / (cum_prefill[e] + cum_decode[e] + 1)
    //   eviction_priority = score[e] * decode_ratio[e]
    // Lower eviction_priority = better candidate for eviction.
    static const float protected_threshold = 1.5f; // hysteresis factor
    const int min_dwell = g_adapt_min_dwell;
    float promotion_ratio = g_adapt_promotion_ratio;
    if ((g_runtime_state == RUNTIME_DECODE || g_runtime_state == RUNTIME_TRANSITION) &&
            L.cold_ewma_initialized && L.cold_ewma >= g_adapt_cold_high) {
        promotion_ratio = std::min(promotion_ratio, 1.10f);
    }

    float score_max = 0.0f, recent_max = 0.0f;
    for (int e = 0; e < n; ++e) {
        score_max = std::max(score_max, L.score[e]);
        if (e < (int)L.decode_recent.size()) recent_max = std::max(recent_max, L.decode_recent[e]);
    }
    auto phase_value = [&](int e) -> float {
        float prior = 0.0f;
        if (g_runtime_state == RUNTIME_PREFILL && e < (int)L.prefill_seed.size()) prior = L.prefill_seed[e];
        else if ((g_runtime_state == RUNTIME_DECODE || g_runtime_state == RUNTIME_TRANSITION) &&
                e < (int)L.decode_seed.size()) prior = L.decode_seed[e];
        const float persistent = score_max > 0.0f ? L.score[e]/score_max : 0.0f;
        const float request = ((g_runtime_state == RUNTIME_DECODE || g_runtime_state == RUNTIME_TRANSITION) &&
                e < (int)L.decode_recent.size() && recent_max > 0.0f)
                ? L.decode_recent[e]/recent_max : 0.0f;
        return persistent + g_phase_seed_strength*prior + g_request_recent_strength*request;
    };

    // coldest hot slot (empty slots count as score 0); prefer evicting
    // probationary slots and prefill-polluted experts
    int si = -1;
    float smin = FLT_MAX;
    for (int s = 0; s < L.n_slots; s++) {
        if (s == L.sentinel) {
            continue;
        }
        const int e = L.slot_expert[s];
        if (e < 0) {
            // Empty slot is always the best eviction candidate
            smin = -1.0f;
            si = s;
            break;
        }
        // Protected is hysteresis, not immortality. R38 exposed a freeze where
        // all slots became protected and no victim could ever be selected.
        const bool protected_slot =
                L.slot_state[s] == 1 && L.score[e] > protected_threshold;
        const uint64_t total = L.cum_prefill[e] + L.cum_decode[e] + 1;
        const float decode_ratio = (float) L.cum_decode[e] / (float) total;
        const float phase_score = phase_value(e);
        const float residency_ratio =
                g_runtime_state == RUNTIME_PREFILL ? (1.0f - decode_ratio) : decode_ratio;
        const float protected_penalty = protected_slot ? 1.75f : 1.0f;
        const float eviction_priority =
                phase_score * (0.25f + 0.75f*residency_ratio) * protected_penalty;
        if (eviction_priority < smin) {
            smin = eviction_priority;
            si = s;
        }
    }
    // hottest cold expert (by residency value score)
    int ec = -1;
    float sc = 0.0f;
    for (int e = 0; e < n; e++) {
        const float pv = phase_value(e);
        if (mask[e] && pv > sc) {
            sc = pv;
            ec = e;
        }
    }
    if (si >= 0 && ec >= 0) {
        const int eold = L.slot_expert[si];
        if (eold < 0 || (L.dwell[si] >= min_dwell && sc > promotion_ratio * smin)) {
            // Generation-1 LFT/payback gate. A hotness miss alone is not a
            // reason to stream an expert over PCIe: the expected future CPU
            // time saved must repay the copy before this workload changes.
            if (!gen1_promotion_profitable(L, ec)) {
                g_gen1_promote_reject++;
                return;
            }
            g_gen1_promote_accept++;
            // Destination-bound async path. llama_context synchronizes the
            // previous graph before update(), so it is safe to demote the
            // victim now. The next graph sees both victim and candidate cold
            // while H2D overwrites the unreachable slot in parallel.
            if (g_async_promote && L.stager) {
                // Demote victim before transfer submission. Candidate is already
                // cold/sentinel and remains so until publish_pending_promotion().
                if (eold >= 0) {
                    tier_atomic_store_i32(&L.lut_host[eold], L.sentinel);
                }
                tier_atomic_store_i32(&L.lut_host[ec], L.sentinel);
                L.slot_expert[si] = -1;

                for (auto & kv : L.ws) {
                    const ggml_tensor * w = kv.first;
                    store & st = *kv.second;
                    ggml_backend_tensor_set(st.lut, L.lut_host.data(), 0, n*sizeof(int32_t));
                    r460_refresh_route_lut(st, L);
                    int32_t * m = (int32_t *) st.mask->data;
                    m[ec] = 1;
                    if (eold >= 0) {
                        m[eold] = 1;
                        if (st.discardable) {
                            const size_t slice = ggml_nbytes(w)/n;
                            tier_madvise((const char *) w->data + slice*(size_t) eold, slice, false);
                        }
                    }
                }

                if (stage_expert_to_gpu(L, si, ec)) {
                    L.pending.expert_old = eold;
                    return;
                }

                // Submission failed before any destination copy was queued.
                // Restore the victim mapping so a transient lack of staging
                // slots never throws away useful residency.
                if (eold >= 0) {
                    tier_atomic_store_i32(&L.lut_host[eold], si);
                    L.slot_expert[si] = eold;
                }
                for (auto & kv : L.ws) {
                    store & st = *kv.second;
                    ggml_backend_tensor_set(st.lut, L.lut_host.data(), 0, n*sizeof(int32_t));
                    r460_refresh_route_lut(st, L);
                    int32_t * m = (int32_t *) st.mask->data;
                    if (eold >= 0) {
                        m[eold] = 0;
                    }
                }
                return;
            }

            // Synchronous fallback retained for explicit A/B testing
            // (LLAMA_EXPERT_ASYNC_PROMOTE=0) and unsupported devices. Prepare
            // every projection first; publish residency only after the whole
            // generation is convertible.
            struct prepared_hot_copy {
                const ggml_tensor * w = nullptr;
                store * st = nullptr;
                const char * src = nullptr;
                std::vector<uint8_t> payload;
            };
            std::vector<prepared_hot_copy> prepared;
            prepared.reserve(L.ws.size());
            for (auto & kv : L.ws) {
                const ggml_tensor * w = kv.first;
                store & st = *kv.second;
                const char * srcp = st.ptrs
                    ? (const char *) (uintptr_t) ((const int64_t *) st.ptrs->data)[ec]
                    : (const char *) w->data + st.canonical_slice_bytes*(size_t)ec;
                prepared_hot_copy pc;
                pc.w = w;
                pc.st = &st;
                pc.src = srcp;
                if (!srcp || !convert_expert_slice(w, st.hot_type, srcp, pc.payload) ||
                    pc.payload.size() != st.hot_slice_bytes) {
                    TIER_LOG("expert tier: synchronous promotion conversion rejected layer=%d expert=%d tensor=%s %s->%s\n",
                            L.il, ec, w ? w->name : "(null)", w ? ggml_type_name(w->type) : "?",
                            ggml_type_name(st.hot_type));
                    g_gen1_promote_reject++;
                    return;
                }
                prepared.push_back(std::move(pc));
            }

            const bool ec_pooled = L.pool && L.pool_lut[ec] >= 0;
            tier_atomic_store_i32(&L.lut_host[ec], si);
            if (eold >= 0) {
                tier_atomic_store_i32(&L.lut_host[eold], L.sentinel);
            }
            for (auto & pc : prepared) {
                const ggml_tensor * w = pc.w;
                store & st = *pc.st;
                ggml_backend_tensor_set(st.w_hot, pc.payload.data(),
                        st.hot_slice_bytes*(size_t)si, st.hot_slice_bytes);
                if (st.discardable) {
                    tier_madvise(pc.src, st.canonical_slice_bytes, true);
                    if (eold >= 0) {
                        tier_madvise((const char *) w->data + st.canonical_slice_bytes*(size_t)eold,
                                st.canonical_slice_bytes, false);
                    }
                }
                ggml_backend_tensor_set(st.lut, L.lut_host.data(), 0, n*sizeof(int32_t));
                    r460_refresh_route_lut(st, L);
                int32_t * m = (int32_t *) st.mask->data;
                m[ec] = 0;
                if (eold >= 0) m[eold] = 1;
            }
            if (ec_pooled) {
                const int k = L.pool_lut[ec];
                if (L.pool_slot_state[k].load(std::memory_order_acquire) != 1) {
                    L.pool_slot_expert[k] = -1;
                    L.pool_slot_state[k].store(0, std::memory_order_release);
                    L.pool_lut[ec] = -1;
                    L.pool_dwell[k] = 0;
                    pool_publish(L, ec);
                    g_pool_evictions++;
                }
            }
            L.slot_expert[si] = ec;
            L.dwell[si] = 0;
            g_repins++;
        }
    }

    // RAM pool: same hysteresis shape as the hot tier, one level down
    if (L.pool && L.n_pool_slots > 0) {
        for (int k = 0; k < L.n_pool_slots; k++) {
            L.pool_dwell[k]++;
        }
        // coldest pooled slot (empty slots count as score 0); FILLING/READY
        // slots are the publish pass's (defensive: pool A never sees them)
        int ki = -1;
        float pmin = FLT_MAX;
        for (int k = 0; k < L.n_pool_slots; k++) {
            if (L.pool_slot_state[k].load(std::memory_order_acquire) == 1 ||
                L.pool_slot_state[k].load(std::memory_order_acquire) == 2) {
                continue;
            }
            const float v = L.pool_slot_expert[k] < 0 ? 0.0f :
                    ((g_runtime_state == RUNTIME_DECODE || g_runtime_state == RUNTIME_TRANSITION)
                        ? phase_value(L.pool_slot_expert[k]) : L.score[L.pool_slot_expert[k]]);
            if (v < pmin) {
                pmin = v;
                ki = k;
            }
        }
        // hottest cold expert that is neither hot nor pooled
        int ep = -1;
        float sp = 0.0f;
        for (int e = 0; e < n; e++) {
            const float pv = (g_runtime_state == RUNTIME_DECODE || g_runtime_state == RUNTIME_TRANSITION)
                    ? phase_value(e) : L.score[e];
            if (mask[e] && L.pool_lut[e] < 0 && pv > sp) {
                sp = pv;
                ep = e;
            }
        }
        if (ki >= 0 && ep >= 0 && g_pool_fill_budget >= L.pool_slot_bytes) {
            const int ev = L.pool_slot_expert[ki];
            if (ev < 0 || (L.pool_dwell[ki] >= 32 && sp > 1.5f*pmin)) {
                pool_evict(L, ki);
                pool_fill(L, ki, ep);
                g_pool_fill_budget -= L.pool_slot_bytes;
            }
        }
    }
}

static void cleanup_mapped_pools() {
    if (!g_fn_h200_host_unmap) return;
    for (auto & L : g_layers) {
        if (L.mapped_pool_registered && L.pool) {
            g_fn_h200_host_unmap(L.pool);
            L.mapped_pool_registered = false;
            L.mapped_pool_device_base = 0;
        }
    }
}

static void dump_stats() {
    if (const char * p = getenv("LLAMA_EXPERT_STATS")) {
        FILE * f = strcmp(p, "1") ? fopen(p, "w") : stderr;
        if (f) {
            fprintf(f,
                    "expert_tier: repins %llu adapt_windows %llu deferred %llu "
                    "warmup %d interval %d min_dwell %d ratio %.2f cold_gate %d\n",
                    (unsigned long long) g_repins,
                    (unsigned long long) g_adapt_windows,
                    (unsigned long long) g_adapt_deferred,
                    g_adapt_warmup,
                    g_adapt_interval,
                    g_adapt_min_dwell,
                    g_adapt_promotion_ratio,
                    g_adapt_cold_gate ? 1 : 0);
            uint64_t pending = 0;
            for (const auto & L : g_layers) {
                pending += L.pending.active ? 1 : 0;
            }
            fprintf(f,
                    "expert_async: enabled %d submit %llu publish %llu busy %llu submit_fail %llu pending_steps %llu pending %llu\n",
                    g_async_promote ? 1 : 0,
                    (unsigned long long) g_async_submit,
                    (unsigned long long) g_async_publish,
                    (unsigned long long) g_async_busy,
                    (unsigned long long) g_async_submit_fail,
                    (unsigned long long) g_async_pending_steps,
                    (unsigned long long) pending);
            if (g_pool_bytes) {
                fprintf(f, "expert_pool: fills %llu evictions %llu hits %llu / %llu cold (%.1f%%) resident %.2f GiB\n",
                        (unsigned long long) g_pool_fills, (unsigned long long) g_pool_evictions,
                        (unsigned long long) g_pool_hits, (unsigned long long) g_pool_cold,
                        g_pool_cold ? 100.0*(double) g_pool_hits/(double) g_pool_cold : 0.0,
                        (double) g_pool_alloc/(double) (1 << 30));
            }
            if (g_pred.size() >= 2) {
                fprintf(f, "expert_predict: pushes %llu fills %llu published %llu specevict %llu probe %llu/%llu drop hot %llu dup %llu budget %llu full %llu\n",
                        (unsigned long long) g_pred_pushes, (unsigned long long) g_pred_fills,
                        (unsigned long long) g_pred_published, (unsigned long long) g_predB_evict,
                        (unsigned long long) g_probe_hits.load(), (unsigned long long) g_probe_miss.load(),
                        (unsigned long long) g_pred_drop_hot, (unsigned long long) g_pred_drop_dup,
                        (unsigned long long) g_pred_drop_budget, (unsigned long long) g_pred_drop_full);
            }
            if (g_stage_n > 0) {
                fprintf(f, "expert_pread: fetches %llu bytes %llu stalls %llu fallbacks %llu fails %llu\n",
                        (unsigned long long) g_stage_fetches.load(),
                        (unsigned long long) g_stage_bytes.load(),
                        (unsigned long long) g_stage_stalls.load(),
                        (unsigned long long) g_stage_fallbacks.load(),
                        (unsigned long long) g_stage_fails.load());
            }
            {
                const uint64_t cold_us = MOE_TIMER_HOOK();
                fprintf(f, "gen1_lft: enabled %d graph_ewma %.2f us cpu_cold_ewma %.2f us samples %llu promote_accept %llu promote_reject %llu\n",
                        g_gen1_lft ? 1 : 0, g_gen1_graph_ewma_us, g_gen1_cpu_cold_ewma_us,
                        (unsigned long long) g_gen1_graph_samples,
                        (unsigned long long) g_gen1_promote_accept,
                        (unsigned long long) g_gen1_promote_reject);
                fprintf(f, "expert_timers: steps %llu fetch %llu us (%.2f ms/step) cold_compute %llu us (%.2f ms/step) "
                           "moe_cold_calls %llu mmid_cold_calls %llu\n",
                        (unsigned long long) g_steps,
                        (unsigned long long) g_fetch_us,
                        g_steps ? (double) g_fetch_us / (double) g_steps / 1000.0 : 0.0,
                        (unsigned long long) cold_us,
                        g_steps ? (double) cold_us / (double) g_steps / 1000.0 : 0.0,
                        (unsigned long long) MOE_COLD_CALLS_HOOK(),
                        (unsigned long long) MMID_COLD_CALLS_HOOK());
            }
            for (const auto & L : g_layers) {
                if (L.ws.empty() || L.cum_total == 0) {
                    continue;
                }
                const int resident_slots = L.full_resident ? L.n_expert : std::max(0, L.n_slots - 1);
                fprintf(f, "layer %2d: S %d cold %llu / %llu (%.1f%%) ewma %.1f%% graphs %llu\n", L.il,
                        resident_slots,
                        (unsigned long long) L.cum_cold, (unsigned long long) L.cum_total,
                        100.0*(double) L.cum_cold/(double) L.cum_total,
                        100.0*(double) L.cold_ewma,
                        (unsigned long long) L.cum_graphs);
            }
            // invariant: mask agrees with lut, slot<->expert bijection holds
            for (const auto & L : g_layers) {
                if (!L.sd) {
                    continue;
                }
                const int32_t * m = (const int32_t *) L.sd->mask->data;
                int bad = 0;
                for (int e = 0; e < L.n_expert; e++) {
                    const int want = (L.lut_host[e] == L.sentinel) ? 1 : 0;
                    if (m[e] != want) {
                        bad++;
                    }
                }
                for (int s = 0; s < L.n_slots; s++) {
                    if (s == L.sentinel || L.slot_expert[s] < 0) {
                        continue;
                    }
                    if (L.lut_host[L.slot_expert[s]] != s) {
                        bad++;
                    }
                }
                if (L.pool) {
                    for (int k = 0; k < L.n_pool_slots; k++) {
                        if (L.pool_slot_expert[k] >= 0 && L.pool_lut[L.pool_slot_expert[k]] != k) {
                            bad++;
                        }
                    }
                    for (int e = 0; e < L.n_expert; e++) {
                        const int k = L.pool_lut[e];
                        if (k >= 0 && L.pool_slot_expert[k] != e) {
                            bad++; // pool<->expert bijection, all claimed states
                        } else if (k >= 0 && L.pool_slot_state[k] == 3 && m[e] != 1) {
                            bad++; // resident implies cold
                        }
                    }
                }
                if (L.poolB) {
                    for (int e = 0; e < L.n_expert; e++) {
                        const int k = L.lutB[e];
                        if (k >= 0 && L.ownersB[k] != e) {
                            bad++;
                        }
                    }
                    for (int k = 0; k < L.n_slotsB; k++) {
                        if (L.ownersB[k] >= 0 && (int32_t) L.lutB[L.ownersB[k]].load() != k) {
                            bad++;
                        }
                    }
                }
                if (bad) {
                    fprintf(f, "layer %2d: INVARIANT VIOLATIONS %d\n", L.il, bad);
                }
            }
            if (f != stderr) {
                fclose(f);
            }
        }
    }
    if (const char * p = getenv("LLAMA_EXPERT_USAGE")) {
        FILE * f = fopen(p, "w");
        if (f) {
            fprintf(f, "layer,expert,count\n");
            for (const auto & L : g_layers) {
                if (L.cum.empty()) {
                    continue;
                }
                for (int e = 0; e < L.n_expert; e++) {
                    if (L.cum[e] > 0) {
                        fprintf(f, "%d,%d,%llu\n", L.il, e, (unsigned long long) L.cum[e]);
                    }
                }
            }
            fclose(f);
        }
    }
}

void update() {
    g_pred_step.fetch_add(1, std::memory_order_relaxed);
    g_steps++;
    // R41: one bounded synchronous RAM-pool fill budget for the WHOLE model
    // update, not a fresh budget for every routed layer.
    g_pool_fill_budget = g_pool_fill_budget_per_update;
    for (auto & L : g_layers) {
        maybe_update(L);
    }
}

void record_graph_timing(int n_tokens, uint64_t total_us) {
    if (!llama_kernel_atlas::enabled() || total_us == 0) return;
    tier_resolve_moe_hooks();

    const uint64_t cold_total = MOE_TIMER_HOOK();
    const uint64_t cold_delta = cold_total >= g_gen1_prev_cold_timer_us
        ? cold_total - g_gen1_prev_cold_timer_us : 0;
    g_gen1_prev_cold_timer_us = cold_total;

    constexpr double alpha = 0.08;
    g_gen1_graph_ewma_us = g_gen1_graph_samples == 0
        ? (double) total_us
        : (1.0 - alpha)*g_gen1_graph_ewma_us + alpha*(double)total_us;
    g_gen1_cpu_cold_ewma_us = g_gen1_graph_samples == 0
        ? (double) cold_delta
        : (1.0 - alpha)*g_gen1_cpu_cold_ewma_us + alpha*(double)cold_delta;
    g_gen1_graph_samples++;

    if (!g_gen1_trace) {
        if (const char * path = getenv("LLAMA_GEN1_TRACE"); path && *path) {
            g_gen1_trace = fopen(path, "a+");
            if (g_gen1_trace) {
                fseek(g_gen1_trace, 0, SEEK_END);
                if (ftell(g_gen1_trace) == 0) {
                    fprintf(g_gen1_trace, "sample,phase,n_tokens,total_us,cpu_cold_us,moe_cold_calls,mmid_cold_calls,promote_accept,promote_reject\n");
                }
            }
        }
    }
    if (g_gen1_trace) {
        fprintf(g_gen1_trace, "%llu,%s,%d,%llu,%llu,%llu,%llu,%llu,%llu\n",
                (unsigned long long)g_gen1_graph_samples,
                g_runtime_state == RUNTIME_PREFILL ? "prefill" :
                g_runtime_state == RUNTIME_DECODE ? "decode" :
                g_runtime_state == RUNTIME_TRANSITION ? "transition" : "idle",
                n_tokens,
                (unsigned long long)total_us,
                (unsigned long long)cold_delta,
                (unsigned long long)MOE_COLD_CALLS_HOOK(),
                (unsigned long long)MMID_COLD_CALLS_HOOK(),
                (unsigned long long)g_gen1_promote_accept,
                (unsigned long long)g_gen1_promote_reject);
        fflush(g_gen1_trace);
    }

    int report_every = 0;
    if (const char * e = getenv("LLAMA_GEN1_REPORT_INTERVAL")) report_every = std::max(0, atoi(e));
    if (report_every > 0 && g_gen1_graph_samples % (uint64_t)report_every == 0) {
        TIER_LOG("gen1: phase=%s samples=%llu graph=%.2f us cold_cpu=%.2f us promotions=%llu/%llu\n",
                g_runtime_state == RUNTIME_PREFILL ? "prefill" : "decode",
                (unsigned long long)g_gen1_graph_samples, g_gen1_graph_ewma_us, g_gen1_cpu_cold_ewma_us,
                (unsigned long long)g_gen1_promote_accept, (unsigned long long)g_gen1_promote_reject);
    }
}

void llama_expert_tier_snapshot_phase_counts(std::vector<llama_expert_phase_counts> & out) {
    out.clear();
    out.reserve(g_layers.size());
    for (const auto & L : g_layers) {
        if (L.il < 0 || L.n_expert <= 0 || (L.cum_prefill.empty() && L.cum_decode.empty())) {
            continue;
        }
        llama_expert_phase_counts row;
        row.layer = L.il;
        row.prefill = L.cum_prefill;
        row.decode = L.cum_decode;
        out.push_back(std::move(row));
    }
}


// -----------------------------------------------------------------------------
// R4.2 aggregate resident backing
// R4.2.1 no-copy host backing + canonical-first GPU packing
// -----------------------------------------------------------------------------
static bool   g_r42_strict = false;
static bool   g_r42_mlock = true;
static size_t g_r42_host_reserve = 8ULL << 30; // soft target in R4.2.3
static size_t g_r42_oom_guard = 2ULL << 30;    // hard floor in R4.2.3
static int    g_r42_dynamic_min = 4;
static double g_r42_gpu_pack_fraction = 0.94;
static bool   g_r423_require_soft_reserve = false;
static size_t g_r423_lock_chunk = 64ULL << 20;
static std::vector<uint8_t> g_r42_full_layer;

struct r42_host_block { void * p; size_t n; std::string name; };
static std::vector<r42_host_block> g_r42_host_blocks;

static uint64_t r42_mb_env(const char * n, uint64_t d) {
    const char * s=getenv(n); if (!s || !*s) return d << 20;
    char * e=nullptr; errno=0; unsigned long long v=strtoull(s,&e,10);
    if (errno || e==s || *e || v > (ULLONG_MAX>>20)) GGML_ABORT("R4.2 invalid %s=%s",n,s);
    return (uint64_t)v << 20;
}
static int r42_int_env(const char * n, int d) {
    const char * s=getenv(n); if (!s || !*s) return d;
    char * e=nullptr; errno=0; long v=strtol(s,&e,10);
    if (errno || e==s || *e || v<INT_MIN || v>INT_MAX) GGML_ABORT("R4.2 invalid %s=%s",n,s);
    return (int)v;
}
static double r42_frac_env(const char * n, double d) {
    const char * s=getenv(n); if (!s || !*s) return d;
    char * e=nullptr; errno=0; double v=strtod(s,&e);
    if (errno || e==s || *e || !(v>0.0 && v<=1.0)) GGML_ABORT("R4.2 invalid %s=%s",n,s);
    return v;
}
static size_t r42_mem_available() {
#ifdef __linux__
    std::ifstream f("/proc/meminfo"); std::string k,u; unsigned long long kb=0;
    while (f>>k>>kb>>u) if (k=="MemAvailable:") return (size_t)kb << 10;
#endif
    return 0;
}
static void r42_headroom(size_t need, const char * what) {
    size_t a=r42_mem_available(); size_t floor=g_r42_host_reserve+g_r42_oom_guard;
    if (!a || a<=floor || need>a-floor) GGML_ABORT(
        "R4.2 strict: refusing allocation before OOM: need %.2f GiB for %s; MemAvailable %.2f GiB; protected %.2f GiB",
        (double)need/(1ULL<<30),what,(double)a/(1ULL<<30),(double)floor/(1ULL<<30));
}
static void r42_lock(void * p, size_t n, const char * what) {
    if (!g_r42_mlock || !n) return;
    if (::mlock(p,n)!=0) GGML_ABORT("R4.2 strict: mlock %s %.2f GiB failed: %s; require LimitMEMLOCK=infinity",
        what,(double)n/(1ULL<<30),strerror(errno));
}

// Defined below; used by R4.4.1/R4.8 owned-host materialization.
static bool r423_range_resident(void * p, size_t n);
static bool r48_model_source_covers(const void * p, size_t n);
static bool r48_model_source_overlaps(const void * p, size_t n);
static size_t r48_runtime_file_bytes_now(const llama_model & model);

// R4.4.1/R4.8: permanent owned CPU authority for expert tensors.
//
// The GGUF mmap is a load source only. After this succeeds, CPU-cold execution
// must resolve through this owned host backend buffer and never through the
// original model-file mapping.
struct r48_owned_host_authority {
    ggml_backend_buffer_t buffer = nullptr;
    void * base = nullptr;
    size_t bytes = 0;
    size_t slice_bytes = 0;
};

// Canonical CPU ownership must not depend on whether a tensor also has a GPU hot
// store.  R4.7 coupled these concepts, which made a layer with S=0 impossible to
// finalize in strict mode.  Keep the lifetime of every replacement host buffer
// here; partial hot stores additionally mirror the same authority in store::*.
static std::unordered_map<const ggml_tensor *, r48_owned_host_authority> g_r48_cpu_authority;

static void r441_materialize_owned_host_tensor(
        const llama_model & model,
        ggml_tensor * w,
        store * st) {
    if (!g_r42_strict || !w || !w->data) {
        return;
    }

    const size_t logical_n = ggml_nbytes(w);
    if (!logical_n) {
        GGML_ABORT("R4.8 strict: zero-sized canonical tensor %s", w->name);
    }

    // Idempotent binding is useful for the strict audit and lets CPU-only
    // authority coexist with a later-created execution store without copying a
    // second 200-450 MiB expert bank.
    if (auto ait = g_r48_cpu_authority.find(w); ait != g_r48_cpu_authority.end()) {
        const r48_owned_host_authority & a = ait->second;
        if (!a.buffer || !a.base || a.bytes < logical_n ||
            w->buffer != a.buffer || w->data != a.base) {
            GGML_ABORT("R4.8 strict: canonical CPU authority mismatch for %s", w->name);
        }
        if (st) {
            st->canonical_host_buffer = a.buffer;
            st->canonical_host_base = a.base;
            st->canonical_host_bytes = a.bytes;
            st->canonical_slice_bytes = a.slice_bytes;
            st->poolable = false;
            st->discardable = false;
        }
        return;
    }

    if (st && st->canonical_host_buffer) {
        GGML_ABORT("R4.8 strict: store has canonical backing but authority registry is empty for %s", w->name);
    }

    // The immutable pre-rebind capture is the ownership oracle.  Using
    // llama_model::weights_mmap_backed() after rebinding proved configuration
    // dependent in R4.7 and generated false positives on smaller contexts and
    // alternate splits.
    if (!r48_model_source_covers(w->data, logical_n)) {
        GGML_ABORT(
            "R4.8 strict: %s source is outside captured GGUF tensor ranges before owned-host materialization",
            w->name);
    }

    ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();
    if (!buft || !ggml_backend_buft_is_host(buft)) {
        GGML_ABORT("R4.8 strict: no host CPU buffer type for %s", w->name);
    }

    const size_t alloc_n = ggml_backend_buft_get_alloc_size(buft, w);
    if (alloc_n < logical_n) {
        GGML_ABORT(
            "R4.8 strict: CPU allocation smaller than tensor %s alloc=%zu logical=%zu",
            w->name, alloc_n, logical_n);
    }

    // Fail before allocator/kernel OOM rather than after partially replacing the
    // model topology.  This becomes particularly important when a large ubatch
    // leaves an entire device with S=0 and therefore pushes more expert banks to
    // CPU authority.
    r42_headroom(alloc_n, w->name);

    ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft, alloc_n);
    if (!buf) {
        GGML_ABORT(
            "R4.8 strict: failed to allocate %.2f MiB owned host backing for %s",
            (double) alloc_n / (1024.0 * 1024.0), w->name);
    }
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    void * const dst = ggml_backend_buffer_get_base(buf);
    if (!dst) {
        ggml_backend_buffer_free(buf);
        GGML_ABORT("R4.8 strict: host backing has null base for %s", w->name);
    }

    r42_lock(dst, alloc_n, "R4.8 owned canonical expert backing");

    const void * const old_data = w->data;
    memcpy(dst, old_data, logical_n);

    if (!r423_range_resident(dst, alloc_n)) {
        ggml_backend_buffer_free(buf);
        GGML_ABORT("R4.8 strict: owned canonical host backing is not resident for %s", w->name);
    }

    w->buffer = buf;
    w->data   = dst;
    w->extra  = nullptr;

    if (w->buffer != buf || w->data != dst || !ggml_backend_buffer_is_host(w->buffer)) {
        ggml_backend_buffer_free(buf);
        GGML_ABORT("R4.8 strict: host rebind identity proof failed for %s", w->name);
    }
    if (r48_model_source_overlaps(dst, logical_n)) {
        ggml_backend_buffer_free(buf);
        GGML_ABORT("R4.8 strict: replacement host buffer overlaps captured GGUF source for %s", w->name);
    }

    const r48_owned_host_authority a = {
        /*.buffer=*/buf,
        /*.base=*/dst,
        /*.bytes=*/alloc_n,
        /*.slice_bytes=*/logical_n / (size_t)std::max<int64_t>(1, w->ne[2]),
    };
    g_r48_cpu_authority.emplace(w, a);

    if (st) {
        st->canonical_host_buffer = buf;
        st->canonical_host_base   = dst;
        st->canonical_host_bytes  = alloc_n;
        st->canonical_slice_bytes = a.slice_bytes;
        st->poolable              = false;
        st->discardable           = false;
    }

    // Keep the old ownership helper as a diagnostic only.  It is deliberately
    // not an invariant after the captured-range proof above.
    if (model.weights_mmap_backed(w->data, logical_n)) {
        TIER_LOG("resident: R4.8 loader mmap bookkeeping overlaps replacement %s; captured-source proof wins base=%p source=%p\n",
                 w->name, w->data, old_data);
    }

    TIER_LOG(
        "resident: R4.8 owned-host %s %.2f MiB canonical CPU authority base=%p source=%p store=%d\n",
        w->name,
        (double) logical_n / (1024.0 * 1024.0),
        w->data,
        old_data,
        st ? 1 : 0);
}

static void r42_drop_interior(void * p,size_t n) {
#ifdef __linux__
    if (!p || !n) return; size_t ps=(size_t)sysconf(_SC_PAGESIZE);
    uintptr_t a=(uintptr_t)p,b=a+n,lo=(a+ps-1)&~(uintptr_t)(ps-1),hi=b&~(uintptr_t)(ps-1);
    if (hi>lo) (void)::madvise((void*)lo,hi-lo,MADV_DONTNEED);
#else
    (void)p;(void)n;
#endif
}
static void * r42_copy_host(const ggml_tensor * w) {
    size_t n=ggml_nbytes(w); r42_headroom(n,w->name);
    void * p=::mmap(nullptr,n,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
    if (p==MAP_FAILED) GGML_ABORT("R4.2 anonymous mmap %s failed: %s",w->name,strerror(errno));
    memcpy(p,w->data,n); r42_lock(p,n,w->name); g_r42_host_blocks.push_back({p,n,w->name}); return p;
}
struct r42_range { uintptr_t lo,hi; };

// R4.3 strict-residency state. READY is intentionally delayed until after
// llama_context rebuilds its scheduler reserve against the final tier graph.
static std::vector<r42_range> g_r43_host_lock_ranges;
static std::vector<r42_range> g_r43_runtime_lock_ranges;
static size_t g_r43_host_expert_bytes = 0;
static size_t g_r43_gpu_expert_bytes = 0;
static size_t g_r43_host_locked_bytes = 0;
static size_t g_r43_runtime_locked_bytes = 0;
static int    g_r43_rebound_tensors = 0;
static bool   g_r43_model_materialized = false;
static std::atomic<bool> g_r43_runtime_finalized{false};

static void r47_init_cpu_fast_packs(const llama_model & model) {
    if (!r47_enabled() || !g_r42_strict || !g_r43_model_materialized) return;
    const size_t budget_mb = [] {
        const char * e = std::getenv("LLAMA_R47_CPU_FAST_MB");
        return e ? (size_t)std::max<long long>(0, std::atoll(e)) : (size_t)0;
    }();
    if (budget_mb == 0) {
        TIER_LOG("R4.7: CPU fast packs disabled (LLAMA_R47_CPU_FAST_MB=0); canonical AVX path retained\n");
        return;
    }
    tier_resolve_moe_hooks();
    if (!g_fn_fast_weight) {
        TIER_LOG("R4.7: CPU backend has no fast-weight hook; CPU packs disabled\n");
        return;
    }

    const double min_speedup = std::max(1.0, std::getenv("LLAMA_R47_CPU_FAST_MIN_SPEEDUP") ?
            std::atof(std::getenv("LLAMA_R47_CPU_FAST_MIN_SPEEDUP")) : 1.10);
    const double max_nrmse = std::max(0.0, std::getenv("LLAMA_R47_MAX_NRMSE") ?
            std::atof(std::getenv("LLAMA_R47_MAX_NRMSE")) : 0.08);
    const size_t requested = budget_mb << 20;
    const size_t avail = r42_mem_available();
    const size_t reserve = [] {
        const char * e = std::getenv("LLAMA_R47_CPU_FAST_RESERVE_MB");
        return (e ? (size_t)std::max<long long>(0, std::atoll(e)) : (size_t)1024) << 20;
    }();
    // R4.8: CPU-fast cannot consume memory that READY still needs for runtime
    // file locking and backend allocations materialized by the first real PP/TG.
    // R4.7 budgeted only a fixed 1 GiB reserve and then discovered the missing
    // headroom after a successful benchmark, aborting 512-token ubatches.
    const size_t runtime_now = r48_runtime_file_bytes_now(model);
    const size_t runtime_margin = [] {
        const char * e = std::getenv("LLAMA_R48_RUNTIME_LOCK_MARGIN_MB");
        return (e ? (size_t)std::max<long long>(0, std::atoll(e)) : (size_t)256) << 20;
    }();
    const size_t warm_reserve = [] {
        const char * e = std::getenv("LLAMA_R48_RUNTIME_WARM_RESERVE_MB");
        return (e ? (size_t)std::max<long long>(0, std::atoll(e)) : (size_t)2304) << 20;
    }();
    size_t runtime_protected = runtime_now;
    if (runtime_protected <= SIZE_MAX - runtime_margin) runtime_protected += runtime_margin;
    else runtime_protected = SIZE_MAX;
    if (runtime_protected <= SIZE_MAX - warm_reserve) runtime_protected += warm_reserve;
    else runtime_protected = SIZE_MAX;
    const size_t extra_reserve = std::max(reserve, runtime_protected);
    const size_t guard = extra_reserve <= SIZE_MAX - g_r42_oom_guard ? g_r42_oom_guard + extra_reserve : SIZE_MAX;
    const size_t budget = avail > guard ? std::min(requested, avail - guard) : 0;
    TIER_LOG("R4.8: CPU-fast preflight avail=%.2f GiB requested=%.2f GiB runtime_now=%.2f GiB runtime_margin=%.2f GiB warm_reserve=%.2f GiB protected=%.2f GiB budget=%.2f GiB\n",
            (double)avail/(1ULL<<30), (double)requested/(1ULL<<30),
            (double)runtime_now/(1ULL<<30), (double)runtime_margin/(1ULL<<30),
            (double)warm_reserve/(1ULL<<30), (double)guard/(1ULL<<30),
            (double)budget/(1ULL<<30));
    if (budget == 0) {
        TIER_LOG("R4.8: no safe RAM headroom for CPU fast packs; canonical AVX path retained\n");
        return;
    }

    struct plan {
        int il = -1;
        enum ggml_type gu = GGML_TYPE_COUNT;
        enum ggml_type down = GGML_TYPE_COUNT;
        size_t bytes = 0;
        double benefit = 0.0;
        double value = 0.0;
    };
    std::vector<plan> plans;
    for (auto & L : g_layers) {
        if (!L.sd || L.full_resident || L.n_expert <= 0 || !L.sd->mask || !L.sd->mask->data) continue;
        const llama_layer & layer = model.layers[L.il];
        const ggml_tensor * gw = layer.ffn_gate_exps;
        const ggml_tensor * uw = layer.ffn_up_exps;
        const ggml_tensor * dw = layer.ffn_down_exps;
        if (!gw || !uw || !dw || gw == uw) continue;
        auto ig = g_stores.find(gw);
        auto iu = g_stores.find(uw);
        auto id = g_stores.find(dw);
        if (ig == g_stores.end() || iu == g_stores.end() || id == g_stores.end()) continue;

        const int32_t * mask = (const int32_t *)L.sd->mask->data;
        int cold_count = 0;
        double total_heat = 0.0, cold_heat = 0.0;
        for (int e = 0; e < L.n_expert; ++e) {
            const double h = e < (int)L.decode_seed.size() ? std::max(0.0f, L.decode_seed[(size_t)e]) : 0.0;
            total_heat += h;
            if (mask[e]) { ++cold_count; cold_heat += h; }
        }
        if (cold_count == 0) continue;
        const double cold_frac = total_heat > 0.0 ? cold_heat/total_heat : (double)cold_count/(double)L.n_expert;

        auto [tg, bg] = r47_cpu_best_type(gw, "GATE_UP", min_speedup);
        auto [tu, bu] = r47_cpu_best_type(uw, "GATE_UP", min_speedup);
        if (tg == GGML_TYPE_COUNT || tu == GGML_TYPE_COUNT || tg != tu) continue;
        auto [td, bd] = r47_cpu_best_type(dw, "DOWN", min_speedup);
        if (td == GGML_TYPE_COUNT) continue;

        const size_t bytes = (size_t)cold_count *
            (hot_slice_bytes_for(gw, tg) + hot_slice_bytes_for(uw, tu) + hot_slice_bytes_for(dw, td));
        const double benefit = cold_frac * (bg + bu + bd);
        if (!bytes || !(benefit > 0.0)) continue;
        plans.push_back({L.il, tg, td, bytes, benefit, benefit/(double)bytes});
    }
    std::sort(plans.begin(), plans.end(), [](const plan & a, const plan & b) {
        if (a.value != b.value) return a.value > b.value;
        return a.benefit > b.benefit;
    });

    size_t used = 0;
    for (const plan & q : plans) {
        if (q.bytes > budget - std::min(used, budget)) continue;
        layer_tier & L = g_layers[(size_t)q.il];
        const llama_layer & layer = model.layers[q.il];
        const int32_t * mask = (const int32_t *)L.sd->mask->data;
        auto build_one = [&](ggml_tensor * w, enum ggml_type t) -> std::unique_ptr<r47_cpu_pack> {
            auto it = g_stores.find(w);
            return it == g_stores.end() ? nullptr : r47_build_cpu_pack(w, it->second, t, mask, L.n_expert, max_nrmse);
        };
        auto pg = build_one(layer.ffn_gate_exps, q.gu);
        auto pu = build_one(layer.ffn_up_exps, q.gu);
        auto pd = build_one(layer.ffn_down_exps, q.down);
        if (!pg || !pu || !pd) {
            TIER_LOG("R4.7: CPU fast pack rejected layer=%d during conversion/quality/lock validation\n", q.il);
            continue;
        }
        const size_t actual = pg->mapping_bytes + pu->mapping_bytes + pd->mapping_bytes;
        if (actual > budget - std::min(used, budget)) continue;
        for (auto * raw : {pg.get(), pu.get(), pd.get()}) g_r47_cpu_pack_by_key[raw->key] = raw;
        g_r47_cpu_pack_owner.push_back(std::move(pg));
        g_r47_cpu_pack_owner.push_back(std::move(pu));
        g_r47_cpu_pack_owner.push_back(std::move(pd));
        used += actual;
        TIER_LOG("R4.7: CPU fast layer=%d gate/up=%s down=%s cold=%d bytes=%.2f MiB predicted_save=%.3f us\n",
                q.il, ggml_type_name(q.gu), ggml_type_name(q.down),
                (int)std::count_if(mask, mask + L.n_expert, [](int32_t v){ return v != 0; }),
                (double)actual/(1<<20), q.benefit);
    }
    g_r47_cpu_pack_bytes = used;
    if (used) {
        MOE_FAST_WEIGHT_HOOK(r47_cpu_fast_lookup);
        static bool cleanup_registered = false;
        if (!cleanup_registered) { std::atexit(r47_cpu_fast_cleanup); cleanup_registered = true; }
    }
    TIER_LOG("R4.7: CPU fast packs %.2f GiB / %.2f GiB safe budget across %zu tensor packs\n",
            (double)used/(1ULL<<30), (double)budget/(1ULL<<30), g_r47_cpu_pack_owner.size());
}


// R4.4.6: strict source quarantine and CUDA graph-freeze state.
static std::vector<r42_range> g_r446_source_tensor_ranges;
static std::vector<r42_range> g_r446_quarantined_ranges;
static bool g_r446_source_captured = false;
static bool g_r446_source_quarantined = false;

static std::atomic<bool> g_r43_seen_pp{false};
static std::atomic<bool> g_r43_seen_tg{false};
static std::mutex g_r43_finalize_mu;
static void r42_init_env() {
    const char * m=getenv("LLAMA_EXPERT_RESIDENT"); g_r42_strict=m && (!strcmp(m,"strict") || !strcmp(m,"1"));
    if (!g_r42_strict) return;
    g_r42_mlock=r42_int_env("LLAMA_RESIDENT_MLOCK",1)!=0;
    g_r42_host_reserve=r42_mb_env("LLAMA_RESIDENT_HOST_RESERVE_MB",8192);
    g_r42_oom_guard=r42_mb_env("LLAMA_RESIDENT_OOM_GUARD_MB",2048);
    g_r42_dynamic_min=std::max(1,r42_int_env("LLAMA_RESIDENT_DYNAMIC_MIN_S",4));
    g_r42_gpu_pack_fraction=r42_frac_env("LLAMA_RESIDENT_GPU_PACK_FRACTION",0.94);
    g_r423_require_soft_reserve=r42_int_env("LLAMA_RESIDENT_REQUIRE_HOST_RESERVE",0)!=0;
    g_r423_lock_chunk=r42_mb_env("LLAMA_RESIDENT_LOCK_CHUNK_MB",64);
    g_r423_lock_chunk=std::max<size_t>(4ULL<<20,std::min<size_t>(g_r423_lock_chunk,1024ULL<<20));
    if (!g_r42_mlock) GGML_ABORT("R4.3 strict requires LLAMA_RESIDENT_MLOCK=1; unlocked mmap pages cannot satisfy zero-disk residency");
    if (const char * p=getenv("LLAMA_EXPERT_PREAD"); p && atoi(p)!=0) GGML_ABORT("R4.3 strict requires LLAMA_EXPERT_PREAD=0");
    TIER_LOG("resident: R4.3.4 strict soft_reserve=%.2f GiB hard_guard=%.2f GiB lock_chunk=%.0f MiB require_soft=%d dynamic=%d pack=%.3f avail=%.2f GiB\n",
        (double)g_r42_host_reserve/(1ULL<<30),(double)g_r42_oom_guard/(1ULL<<30),
        (double)g_r423_lock_chunk/(1ULL<<20),g_r423_require_soft_reserve?1:0,
        g_r42_dynamic_min,g_r42_gpu_pack_fraction,(double)r42_mem_available()/(1ULL<<30));
}

// R4.3 live-backing residency classification.
//
// R4.2.4 used ggml_backend_buffer_is_host() as a proxy for "this tensor can
// fault from the GGUF at runtime". That is not sufficient. Backends may wrap an
// mmap pointer in a non-host buffer (for example buffer_from_host_ptr / imported
// host memory), and CPU fallback kernels may still dereference that exact mmap.
// In strict mode the authoritative question is therefore where w->data lives:
//   * ordinary host buffers must be locked (swap safety), and
//   * any live tensor whose data pointer still belongs to a model mmap must be
//     locked regardless of the backend-buffer label.
// Device-local tensors whose data pointer no longer belongs to a model mmap are
// excluded, so this does not pin duplicate GGUF source pages for true VRAM copies.
static bool r43_live_host_backing(const llama_model & model, const ggml_tensor * w) {
    if (!w || !w->data) return false;
    if (w->buffer && ggml_backend_buffer_is_host(w->buffer)) return true;
    return model.weights_mmap_backed(w->data, ggml_nbytes(w));
}

static std::vector<r42_range> r421_host_weight_ranges(const llama_model & model) {
    const size_t ps = (size_t) sysconf(_SC_PAGESIZE);
    std::vector<r42_range> ranges;
    std::unordered_set<const ggml_tensor *> seen;
    size_t mmap_nonhost_bytes = 0;
    int mmap_nonhost_tensors = 0;
    ranges.reserve(model.tensors_by_name.size());

    for (const auto & kv : model.tensors_by_name) {
        const ggml_tensor * w = kv.second;
        if (!w || !w->data || !seen.insert(w).second) continue;
        if (!r43_live_host_backing(model, w)) continue;

        auto st = g_stores.find(w);
        if (st != g_stores.end()) {
            const store & sw = st->second;
            const int il = sw.il;

            if (il >= 0 &&
                (size_t)il < g_r42_full_layer.size() &&
                g_r42_full_layer[(size_t)il]) {
                // Accelerator copy is authoritative for this whole expert bank.
                continue;
            }

            // R4.4.4: partial strict experts have already been copied into,
            // and mlocked in, their permanent owned CPU canonical allocation.
            //
            // r421_host_weight_ranges() computes ranges that still REQUIRE a
            // lock. Including these buffers again double-counts ~28.64 GiB in
            // the headroom planner even though no additional resident memory
            // will be consumed by mlock().
            //
            // Require exact tensor identity/backing agreement before skipping;
            // an incompletely rebound store must still fall through and fail
            // closed elsewhere.
            if (sw.canonical_host_buffer &&
                sw.canonical_host_base &&
                sw.canonical_host_bytes >= ggml_nbytes(w) &&
                w->buffer == sw.canonical_host_buffer &&
                w->data   == sw.canonical_host_base) {
                continue;
            }
        }

        const bool backend_host = w->buffer && ggml_backend_buffer_is_host(w->buffer);
        const bool mmap_backed = model.weights_mmap_backed(w->data, ggml_nbytes(w));
        if (!backend_host && mmap_backed) {
            mmap_nonhost_bytes += ggml_nbytes(w);
            mmap_nonhost_tensors++;
        }

        const uintptr_t a = (uintptr_t) w->data;
        const uintptr_t b = a + ggml_nbytes(w);
        const uintptr_t lo = a & ~(uintptr_t)(ps - 1);
        const uintptr_t hi = (b + ps - 1) & ~(uintptr_t)(ps - 1);
        if (hi > lo) ranges.push_back({lo, hi});
    }

    std::sort(ranges.begin(), ranges.end(), [](const r42_range & a, const r42_range & b) {
        return a.lo < b.lo || (a.lo == b.lo && a.hi < b.hi);
    });
    std::vector<r42_range> merged;
    merged.reserve(ranges.size());
    for (const r42_range & x : ranges) {
        if (merged.empty() || x.lo > merged.back().hi) merged.push_back(x);
        else merged.back().hi = std::max(merged.back().hi, x.hi);
    }
    TIER_LOG("resident: R4.4.4 remaining-lock classifier mmap-nonhost=%d tensors %.2f MiB; owned canonical experts excluded\n",
        mmap_nonhost_tensors, (double)mmap_nonhost_bytes/(1ULL<<20));
    return merged;
}

static bool r423_range_resident(void * p, size_t n) {
    if (!p || n == 0) {
        return true;
    }

    const long ps_l = ::sysconf(_SC_PAGESIZE);
    if (ps_l <= 0) {
        GGML_ABORT("R4.4.3 residency audit: sysconf(_SC_PAGESIZE) failed");
    }

    const uintptr_t ps = (uintptr_t) ps_l;
    const uintptr_t addr = (uintptr_t) p;

    if (n > UINTPTR_MAX - addr) {
        GGML_ABORT(
            "R4.4.3 residency audit: address overflow p=%p n=%zu",
            p, n);
    }

    const uintptr_t end = addr + n;

    // mincore() requires a page-aligned starting address.
    // mlock(), tensor allocations, and expert slices do not.
    //
    // Audit every page intersecting [addr, end).
    const uintptr_t lo = addr & ~(ps - 1);
    const uintptr_t hi = (end + ps - 1) & ~(ps - 1);

    if (hi < end || hi < lo) {
        GGML_ABORT(
            "R4.4.3 residency audit: page alignment overflow p=%p n=%zu",
            p, n);
    }

    const size_t span  = (size_t) (hi - lo);
    const size_t pages = span / (size_t) ps;

    std::vector<unsigned char> vec(pages);

    if (::mincore((void *) lo, span, vec.data()) != 0) {
        TIER_LOG(
            "resident: R4.4.3 mincore failed p=%p n=%zu aligned=%p+%zu "
            "errno=%d (%s)\n",
            p, n, (void *) lo, span, errno, strerror(errno));
        return false;
    }

    for (size_t i = 0; i < pages; ++i) {
        if ((vec[i] & 1u) == 0) {
            TIER_LOG(
                "resident: R4.4.3 nonresident page p=%p n=%zu "
                "page=%zu/%zu addr=%p\n",
                p, n, i, pages,
                (void *) (lo + i * ps));
            return false;
        }
    }

    return true;
}

static size_t r423_vmlck_bytes() {
#ifdef __linux__
    std::ifstream f("/proc/self/status");
    std::string key, rest;
    while (f >> key) {
        if (key == "VmLck:") {
            unsigned long long kb = 0; std::string unit;
            f >> kb >> unit;
            return (size_t)kb << 10;
        }
        std::getline(f, rest);
    }
#endif
    return 0;
}

static size_t r421_lock_host_weights(const llama_model & model) {
    const auto ranges = r421_host_weight_ranges(model);
    size_t total = 0;
    for (const r42_range & r : ranges) total += (size_t)(r.hi - r.lo);

    const size_t avail0 = r42_mem_available();
    if (!avail0 || avail0 <= g_r42_oom_guard || total > avail0 - g_r42_oom_guard) {
        GGML_ABORT(
            "R4.3 strict: host backing cannot fit safely: lock=%.2f GiB MemAvailable=%.2f GiB hard_guard=%.2f GiB",
            (double)total/(1ULL<<30),(double)avail0/(1ULL<<30),(double)g_r42_oom_guard/(1ULL<<30));
    }

    const size_t projected = avail0 - total;
    const size_t soft_target = g_r42_host_reserve + g_r42_oom_guard;
    if (projected < soft_target) {
        const double shortfall = (double)(soft_target - projected)/(1ULL<<30);
        if (g_r423_require_soft_reserve) {
            GGML_ABORT(
                "R4.3 strict: host soft reserve required but unavailable: lock=%.2f GiB projected_free=%.2f GiB soft_target=%.2f GiB shortfall=%.2f GiB",
                (double)total/(1ULL<<30),(double)projected/(1ULL<<30),
                (double)soft_target/(1ULL<<30),shortfall);
        }
        TIER_LOG(
            "resident: R4.3 host soft-reserve shortfall %.2f GiB; proceeding because projected %.2f GiB remains above hard guard %.2f GiB\n",
            shortfall,(double)projected/(1ULL<<30),(double)g_r42_oom_guard/(1ULL<<30));
    }

    TIER_LOG(
        "resident: R4.4.4 remaining host lock plan ranges=%zu lock=%.2f GiB avail=%.2f GiB projected=%.2f GiB soft_target=%.2f GiB hard_guard=%.2f GiB\n",
        ranges.size(),(double)total/(1ULL<<30),(double)avail0/(1ULL<<30),
        (double)projected/(1ULL<<30),(double)soft_target/(1ULL<<30),(double)g_r42_oom_guard/(1ULL<<30));

    // mlock() faults file-backed pages in. Do it in bounded chunks and re-check
    // MemAvailable before every chunk so concurrent desktop activity cannot turn
    // a valid startup plan into a kernel OOM kill halfway through one huge mlock.
    size_t locked = 0;
    size_t next_report = 1ULL << 30;
    for (const r42_range & r : ranges) {
        uintptr_t cur = r.lo;
        while (cur < r.hi) {
            const size_t remain = (size_t)(r.hi - cur);
            const size_t n = std::min(remain, g_r423_lock_chunk);
            const size_t avail = r42_mem_available();
            if (!avail || avail <= g_r42_oom_guard || n > avail - g_r42_oom_guard) {
                GGML_ABORT(
                    "R4.3 strict: host lock lost headroom mid-materialization: locked=%.2f/%.2f GiB next=%.2f MiB MemAvailable=%.2f GiB hard_guard=%.2f GiB",
                    (double)locked/(1ULL<<30),(double)total/(1ULL<<30),(double)n/(1ULL<<20),
                    (double)avail/(1ULL<<30),(double)g_r42_oom_guard/(1ULL<<30));
            }
            r42_lock((void *)cur, n, "R4.3 host model backing");
            if (!r423_range_resident((void *)cur, n)) {
                GGML_ABORT("R4.3 strict: mlock returned but mincore found a nonresident host model page");
            }
            cur += n;
            locked += n;
            if (locked >= next_report || locked == total) {
                TIER_LOG("resident: R4.3 host lock progress %.2f/%.2f GiB MemAvailable=%.2f GiB VmLck=%.2f GiB\n",
                    (double)locked/(1ULL<<30),(double)total/(1ULL<<30),
                    (double)r42_mem_available()/(1ULL<<30),(double)r423_vmlck_bytes()/(1ULL<<30));
                next_report = ((locked >> 30) + 1) << 30;
            }
        }
    }

    const size_t vmlck = r423_vmlck_bytes();
    const size_t ps = (size_t)sysconf(_SC_PAGESIZE);
    if (vmlck + ps < locked) {
        GGML_ABORT(
            "R4.3 strict: host lock audit failed: requested=%.2f GiB VmLck=%.2f GiB",
            (double)locked/(1ULL<<30),(double)vmlck/(1ULL<<30));
    }
    const size_t avail1 = r42_mem_available();
    if (!avail1 || avail1 < g_r42_oom_guard) {
        GGML_ABORT(
            "R4.3 strict: hard guard violated after host lock: MemAvailable=%.2f GiB guard=%.2f GiB",
            (double)avail1/(1ULL<<30),(double)g_r42_oom_guard/(1ULL<<30));
    }
    g_r43_host_lock_ranges = ranges;
    return locked;
}


static bool r43_range_covered(const std::vector<r42_range> & ranges, uintptr_t lo, uintptr_t hi) {
    if (hi <= lo) return true;
    for (const r42_range & r : ranges) {
        if (r.hi <= lo) continue;
        if (r.lo > lo) return false;
        if (r.hi >= hi) return true;
        lo = r.hi;
    }
    return false;
}

static std::vector<r42_range> r43_merge_ranges(std::vector<r42_range> ranges) {
    std::sort(ranges.begin(), ranges.end(), [](const r42_range & a, const r42_range & b) {
        return a.lo < b.lo || (a.lo == b.lo && a.hi < b.hi);
    });
    std::vector<r42_range> merged;
    merged.reserve(ranges.size());
    for (const r42_range & x : ranges) {
        if (x.hi <= x.lo) continue;
        if (merged.empty() || x.lo > merged.back().hi) merged.push_back(x);
        else merged.back().hi = std::max(merged.back().hi, x.hi);
    }
    return merged;
}

static std::vector<r42_range> r43_uncovered_ranges(
        const std::vector<r42_range> & wanted,
        const std::vector<r42_range> & covered) {
    std::vector<r42_range> out;
    for (const r42_range & w : wanted) {
        uintptr_t cur = w.lo;
        for (const r42_range & c : covered) {
            if (c.hi <= cur) continue;
            if (c.lo >= w.hi) break;
            if (c.lo > cur) out.push_back({cur, std::min(c.lo, w.hi)});
            cur = std::max(cur, c.hi);
            if (cur >= w.hi) break;
        }
        if (cur < w.hi) out.push_back({cur, w.hi});
    }
    return r43_merge_ranges(std::move(out));
}

// Lock every currently-mapped readable regular-file-style mapping that can
// generate physical reads during inference, except GGUF model mappings (which
// are covered by the model-backing invariant) and device VMAs (/dev/*), whose
// page faults are driver/GEM population rather than block-device reads.
//
// This is deliberately path-generic rather than a cuBLAS/Vulkan allowlist: the
// address-aware perf trace showed faults in several DSOs, and future backend
// versions may move code/data into different libraries. mlockall(MCL_CURRENT)
// is not used because it would also wire huge device VMAs and dead GGUF source
// aliases. MCL_FUTURE is not used because it can make later mmap/brk/stack
// growth fail under memory pressure.

// R4.4.6 strict model-source quarantine: GGUF is a load source, not latent expert authority.
static std::vector<r42_range> r446_current_model_mmap_ranges(const llama_model & model) {
    const long ps_l = ::sysconf(_SC_PAGESIZE);
    if (ps_l <= 0) GGML_ABORT("R4.4.6 strict: sysconf(_SC_PAGESIZE) failed");
    const uintptr_t ps = (uintptr_t) ps_l;
    std::vector<r42_range> ranges;
    std::unordered_set<const ggml_tensor *> seen;
    ranges.reserve(model.tensors_by_name.size());
    for (const auto & kv : model.tensors_by_name) {
        const ggml_tensor * w = kv.second;
        if (!w || !w->data || !seen.insert(w).second) continue;
        const size_t n = ggml_nbytes(w);
        if (!n || !model.weights_mmap_backed(w->data, n)) continue;
        const uintptr_t a = (uintptr_t) w->data;
        if (n > UINTPTR_MAX-a) GGML_ABORT("R4.4.6 strict: tensor range overflow");
        const uintptr_t b = a+n;
        if (b > UINTPTR_MAX-(ps-1)) GGML_ABORT("R4.4.6 strict: page range overflow");
        const uintptr_t lo = a & ~(ps-1);
        const uintptr_t hi = (b+ps-1) & ~(ps-1);
        if (hi>lo) ranges.push_back({lo,hi});
    }
    return r43_merge_ranges(std::move(ranges));
}

static void r446_capture_model_source_ranges(const llama_model & model) {
#ifdef __linux__
    if (g_r446_source_captured) GGML_ABORT("R4.4.6 strict: source captured twice");
    g_r446_source_tensor_ranges = r446_current_model_mmap_ranges(model);
    if (g_r446_source_tensor_ranges.empty()) GGML_ABORT("R4.4.6 strict: no model mmap source captured");
    g_r446_source_captured = true;
    size_t bytes=0; for (const r42_range & r:g_r446_source_tensor_ranges) bytes += (size_t)(r.hi-r.lo);
    TIER_LOG("resident: R4.4.6 captured pre-rebind model mmap pages %.2f GiB ranges=%zu\n",
             (double)bytes/(1ULL<<30), g_r446_source_tensor_ranges.size());
#else
    GGML_UNUSED(model); GGML_ABORT("R4.4.6 strict source quarantine requires Linux");
#endif
}

static bool r48_model_source_covers(const void * p, size_t n) {
    if (!p || !n || !g_r446_source_captured) return false;
    const uintptr_t lo = (uintptr_t)p;
    if (n > UINTPTR_MAX - lo) return false;
    uintptr_t cur = lo;
    const uintptr_t hi = lo + n;
    for (const r42_range & r : g_r446_source_tensor_ranges) {
        if (r.hi <= cur) continue;
        if (r.lo > cur) return false;
        cur = std::max(cur, r.hi);
        if (cur >= hi) return true;
    }
    return false;
}

static bool r48_model_source_overlaps(const void * p, size_t n) {
    if (!p || !n || !g_r446_source_captured) return false;
    const uintptr_t lo = (uintptr_t)p;
    if (n > UINTPTR_MAX - lo) return true;
    const uintptr_t hi = lo + n;
    for (const r42_range & r : g_r446_source_tensor_ranges) {
        if (r.hi <= lo) continue;
        if (r.lo >= hi) break;
        return true;
    }
    return false;
}

static bool r446_readable_overlap(uintptr_t want_lo, uintptr_t want_hi) {
#ifdef __linux__
    std::ifstream f("/proc/self/maps"); std::string line;
    while (std::getline(f,line)) {
        std::istringstream is(line); std::string addr,perms;
        if (!(is>>addr>>perms) || perms.empty() || perms[0]!='r') continue;
        const size_t dash=addr.find('-'); if (dash==std::string::npos) continue;
        char *e0=nullptr,*e1=nullptr; errno=0;
        const unsigned long long lo=strtoull(addr.substr(0,dash).c_str(),&e0,16);
        const unsigned long long hi=strtoull(addr.substr(dash+1).c_str(),&e1,16);
        if (errno || !e0 || *e0 || !e1 || *e1 || hi<=lo) continue;
        if ((uintptr_t)lo<want_hi && (uintptr_t)hi>want_lo) return true;
    }
    return false;
#else
    GGML_UNUSED(want_lo); GGML_UNUSED(want_hi); return true;
#endif
}

static void r446_quarantine_dead_model_source(const llama_model & model) {
#ifdef __linux__
    if (!g_r446_source_captured || g_r446_source_quarantined)
        GGML_ABORT("R4.4.6 strict: invalid source-quarantine lifecycle");
    const auto live = r446_current_model_mmap_ranges(model);

    // R4.8.1: the initial snapshot is a snapshot of tensor views, not of the
    // loader's complete mmap topology. A backend/loader may publish an additional
    // legitimate tensor view into the already-loaded GGUF after that snapshot.
    // Adopt it only if strict host-lock authority already covers it and every
    // page is resident. Otherwise fail closed.
    const auto late_live = r43_uncovered_ranges(live, g_r446_source_tensor_ranges);
    if (!late_live.empty()) {
        size_t late_bytes = 0;

        for (const r42_range & r : late_live) {
            if (!r43_range_covered(g_r43_host_lock_ranges, r.lo, r.hi)) {
                GGML_ABORT(
                    "R4.8.1 strict: late live model mmap is outside host lock authority "
                    "range=%p-%p",
                    (void *)r.lo, (void *)r.hi);
            }

            if (!r423_range_resident((void *)r.lo, (size_t)(r.hi - r.lo))) {
                GGML_ABORT(
                    "R4.8.1 strict: late live model mmap contains nonresident page "
                    "range=%p-%p",
                    (void *)r.lo, (void *)r.hi);
            }

            TIER_LOG(
                "resident: R4.8.1 late model mmap alias range=%p-%p %.2f MiB "
                "host-lock=PASS resident=PASS\n",
                (void *)r.lo, (void *)r.hi,
                (double)(r.hi-r.lo)/(1ULL<<20));

            late_bytes += (size_t)(r.hi - r.lo);
        }

        std::vector<r42_range> expanded = g_r446_source_tensor_ranges;
        expanded.insert(expanded.end(), live.begin(), live.end());
        g_r446_source_tensor_ranges = r43_merge_ranges(std::move(expanded));

        TIER_LOG(
            "resident: R4.8.1 adopted late live model mmap aliases %.2f MiB "
            "ranges=%zu; all covered by strict host-lock authority\n",
            (double)late_bytes/(1ULL<<20), late_live.size());
    }

    auto dead = r43_merge_ranges(r43_uncovered_ranges(g_r446_source_tensor_ranges, live));
    size_t dead_bytes=0, live_bytes=0;
    for (const r42_range & r:live) live_bytes += (size_t)(r.hi-r.lo);
    for (const r42_range & r:dead) {
        if (::mprotect((void*)r.lo,(size_t)(r.hi-r.lo),PROT_NONE)!=0)
            GGML_ABORT("R4.4.6 strict: mprotect(PROT_NONE) failed: %s", strerror(errno));
        dead_bytes += (size_t)(r.hi-r.lo);
    }
    g_r446_quarantined_ranges = std::move(dead);
    g_r446_source_quarantined = true;
    for (const r42_range & r:g_r446_quarantined_ranges)
        if (r446_readable_overlap(r.lo,r.hi)) GGML_ABORT("R4.4.6 strict: quarantined source remains readable");
    TIER_LOG("resident: R4.4.6 source quarantine dead=%.2f GiB live_mmap=%.2f GiB ranges=%zu PROT_NONE\n",
             (double)dead_bytes/(1ULL<<30),(double)live_bytes/(1ULL<<30),g_r446_quarantined_ranges.size());
#else
    GGML_UNUSED(model); GGML_ABORT("R4.4.6 strict source quarantine requires Linux");
#endif
}

static void r446_audit_source_quarantine(const llama_model & model) {
#ifdef __linux__
    if (!g_r446_source_captured || !g_r446_source_quarantined)
        GGML_ABORT("R4.4.6 READY: source quarantine not established");
    for (const r42_range & r:g_r446_quarantined_ranges)
        if (r446_readable_overlap(r.lo,r.hi)) GGML_ABORT("R4.4.6 READY: dead source became readable");
    const auto live = r446_current_model_mmap_ranges(model);
    for (const r42_range & r:live) {
        if (!r43_range_covered(g_r43_host_lock_ranges,r.lo,r.hi))
            GGML_ABORT("R4.4.6 READY: live mmap not covered by host lock authority");
        if (!r423_range_resident((void*)r.lo,(size_t)(r.hi-r.lo)))
            GGML_ABORT("R4.4.6 READY: live mmap contains nonresident page");
    }
    TIER_LOG("resident: R4.4.6 source-quarantine audit PASS dead=%zu live=%zu\n",
             g_r446_quarantined_ranges.size(),live.size());
#else
    GGML_UNUSED(model);
#endif
}

// Freeze CUDA graph creation through the dynamic backend proc table. Existing warmed
// graph execs remain replayable; future cache misses/shapes execute direct CUDA kernels.
static void r446_freeze_cuda_graphs() {
    using freeze_fn_t = bool (*)(size_t *, size_t *);
    bool found = false;
    size_t free_b = 0, total_b = 0;
    for (const device_tier & D : g_device_tiers) {
        if (!D.dev) continue;
        const char * dev_name = ggml_backend_dev_name(D.dev);
        if (!dev_name || std::string(dev_name).find("CUDA") == std::string::npos) continue;
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(D.dev);
        if (!reg) GGML_ABORT("R4.4.6.3 strict: CUDA device has no backend registry");
        auto fn = (freeze_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_resident_graphs_freeze");
        if (!fn) GGML_ABORT("R4.4.6.3 strict: CUDA backend lacks resident-graph freeze ABI");
        if (found) GGML_ABORT("R4.4.6.3 strict: multiple CUDA tier devices are not supported by the single-freeze ABI");
        if (!fn(&free_b,&total_b)) GGML_ABORT("R4.4.6.3 strict: CUDA resident-graph freeze failed");
        found = true;
    }
    if (!found) GGML_ABORT("R4.4.6.3 strict: CUDA tier device not found at READY");
    size_t min_mb = 384;
    if (const char * e=getenv("LLAMA_EXPERT_CUDA_POSTFREEZE_MIN_MB")) {
        char * end=nullptr; errno=0; unsigned long long v=strtoull(e,&end,10);
        if (errno || end==e || *end || v<128 || v>4096) GGML_ABORT("R4.4.6 strict: invalid LLAMA_EXPERT_CUDA_POSTFREEZE_MIN_MB=%s",e);
        min_mb=(size_t)v;
    }
    const size_t min_b = min_mb << 20;
    if (free_b < min_b) {
        GGML_ABORT("R4.4.6 strict: CUDA post-graph VRAM headroom too small: free=%.2f MiB required=%zu MiB",
                   (double)free_b/(1ULL<<20),min_mb);
    }
    TIER_LOG("resident: R4.4.6 CUDA graph freeze PASS free=%.2f MiB total=%.2f MiB minimum=%zu MiB\n",
             (double)free_b/(1ULL<<20),(double)total_b/(1ULL<<20),min_mb);
}

static std::vector<r42_range> r43_runtime_file_ranges(const llama_model & model) {
#ifdef __linux__
    std::ifstream f("/proc/self/maps");
    std::string line;
    std::vector<r42_range> ranges;
    while (std::getline(f, line)) {
        std::istringstream is(line);
        std::string addr, perms, offset, dev, inode;
        if (!(is >> addr >> perms >> offset >> dev >> inode)) continue;
        std::string path;
        std::getline(is, path);
        while (!path.empty() && path.front() == ' ') path.erase(path.begin());
        if (perms.empty() || perms[0] != 'r') continue;
        if (path.empty() || path.front() != '/') continue;
        if (path.rfind("/dev/", 0) == 0) continue;
        const size_t dash = addr.find('-');
        if (dash == std::string::npos) continue;
        char * e0 = nullptr; char * e1 = nullptr;
        errno = 0;
        const unsigned long long lo = strtoull(addr.substr(0, dash).c_str(), &e0, 16);
        const unsigned long long hi = strtoull(addr.substr(dash + 1).c_str(), &e1, 16);
        if (errno || !e0 || *e0 || !e1 || *e1 || hi <= lo) continue;
        // Exclude model-file mappings by actual address ownership, never by a
        // filename suffix. Sharded/renamed GGUFs and imported host-pointer
        // buffers are therefore classified correctly.
        // /proc may expose a VMA that is larger than one logical loader mapping
        // (for example after adjacent fragments coalesce).  Requiring the whole
        // VMA to fit inside a *single* llama_mmap therefore misclassifies model
        // aliases as unrelated runtime files.  Point ownership at either edge
        // is sufficient to identify a model-file VMA while preserving the
        // range-safe helper for tensors themselves.
        const bool model_vma =
            model.weights_mmap_backed((const void *)(uintptr_t) lo, 1) ||
            model.weights_mmap_backed((const void *)(uintptr_t)(hi - 1), 1);
        if (model_vma) continue;
        ranges.push_back({(uintptr_t)lo, (uintptr_t)hi});
    }
    return r43_merge_ranges(std::move(ranges));
#else
    return {};
#endif
}

static size_t r48_runtime_file_bytes_now(const llama_model & model) {
    size_t total = 0;
    for (const r42_range & r : r43_runtime_file_ranges(model)) {
        const size_t n = (size_t)(r.hi - r.lo);
        if (n > SIZE_MAX - total) return SIZE_MAX;
        total += n;
    }
    return total;
}

static void r434_log_runtime_file_candidates(const llama_model & model) {
#ifdef __linux__
    struct candidate { size_t bytes; std::string line; };
    std::ifstream f("/proc/self/maps");
    std::string line;
    std::vector<candidate> cands;
    size_t total = 0;
    while (std::getline(f, line)) {
        std::istringstream is(line);
        std::string addr, perms, offset, dev, inode;
        if (!(is >> addr >> perms >> offset >> dev >> inode)) continue;
        std::string path;
        std::getline(is, path);
        while (!path.empty() && path.front() == ' ') path.erase(path.begin());
        if (perms.empty() || perms[0] != 'r' || path.empty() || path.front() != '/') continue;
        if (path.rfind("/dev/", 0) == 0) continue;
        const size_t dash = addr.find('-');
        if (dash == std::string::npos) continue;
        char * e0 = nullptr; char * e1 = nullptr;
        errno = 0;
        const unsigned long long lo = strtoull(addr.substr(0, dash).c_str(), &e0, 16);
        const unsigned long long hi = strtoull(addr.substr(dash + 1).c_str(), &e1, 16);
        if (errno || !e0 || *e0 || !e1 || *e1 || hi <= lo) continue;
        if (model.weights_mmap_backed((const void *)(uintptr_t)lo, 1) ||
            model.weights_mmap_backed((const void *)(uintptr_t)(hi - 1), 1)) continue;
        const size_t n = (size_t)(hi - lo);
        total += n;
        cands.push_back({n, line});
    }
    std::sort(cands.begin(), cands.end(), [](const candidate & a, const candidate & b) { return a.bytes > b.bytes; });
    TIER_LOG("resident: R4.3.4 runtime-file candidates total=%.2f GiB mappings=%zu; largest follow\n",
             (double)total/(1ULL<<30), cands.size());
    const size_t lim = std::min<size_t>(12, cands.size());
    for (size_t i = 0; i < lim; ++i) {
        TIER_LOG("resident: R4.3.4 runtime-file candidate %.2f MiB %s\n",
                 (double)cands[i].bytes/(1ULL<<20), cands[i].line.c_str());
    }
#else
    GGML_UNUSED(model);
#endif
}

static size_t r43_lock_runtime_files(const llama_model & model) {
#ifdef __linux__
    std::vector<r42_range> covered;
    size_t newly_locked = 0;

    // Multiple passes close a small race with backend threads that mmap a DSO
    // or cache file while finalization itself is running. In practice the
    // post-tier scheduler reserve has already forced backend discovery, so the
    // first pass should normally be complete.
    for (int pass = 0; pass < 3; ++pass) {
        const auto wanted = r43_runtime_file_ranges(model);
        const auto todo = r43_uncovered_ranges(wanted, covered);
        size_t todo_bytes = 0;
        for (const r42_range & r : todo) todo_bytes += (size_t)(r.hi - r.lo);
        if (todo_bytes == 0) {
            covered = r43_merge_ranges(std::move(covered));
            break;
        }

        const size_t avail0 = r42_mem_available();
        if (pass == 0) {
            TIER_LOG("resident: R4.3.4 runtime-file lock plan new=%.2f GiB MemAvailable=%.2f GiB guard=%.2f GiB\n",
                     (double)todo_bytes/(1ULL<<30), (double)avail0/(1ULL<<30),
                     (double)g_r42_oom_guard/(1ULL<<30));
        }
        if (!avail0 || avail0 <= g_r42_oom_guard || todo_bytes > avail0 - g_r42_oom_guard) {
            r434_log_runtime_file_candidates(model);
            GGML_ABORT(
                "R4.8 strict: runtime file lock cannot preserve hard guard after PP/TG: new_lock=%.2f GiB MemAvailable=%.2f GiB hard_guard=%.2f GiB; reduce ubatch/batch or CPU-fast memory",
                (double)todo_bytes/(1ULL<<30), (double)avail0/(1ULL<<30),
                (double)g_r42_oom_guard/(1ULL<<30));
        }

        for (const r42_range & r : todo) {
            uintptr_t cur = r.lo;
            while (cur < r.hi) {
                const size_t n = std::min((size_t)(r.hi - cur), g_r423_lock_chunk);
                const size_t avail = r42_mem_available();
                if (!avail || avail <= g_r42_oom_guard || n > avail - g_r42_oom_guard) {
                    GGML_ABORT(
                        "R4.3 strict: runtime file lock lost headroom: locked=%.2f GiB next=%.2f MiB MemAvailable=%.2f GiB guard=%.2f GiB",
                        (double)newly_locked/(1ULL<<30), (double)n/(1ULL<<20),
                        (double)avail/(1ULL<<30), (double)g_r42_oom_guard/(1ULL<<30));
                }
                r42_lock((void *)cur, n, "R4.3 runtime file mapping");
                if (!r423_range_resident((void *)cur, n)) {
                    GGML_ABORT("R4.3 strict: runtime-file mlock returned with nonresident pages");
                }
                cur += n;
                newly_locked += n;
            }
        }
        covered.insert(covered.end(), wanted.begin(), wanted.end());
        covered = r43_merge_ranges(std::move(covered));
    }

    // Fail closed if something mapped a new readable file after the bounded
    // stabilization passes. READY must mean all currently reachable file code
    // and data are resident, not merely the libraries we happened to name.
    const auto final_wanted = r43_runtime_file_ranges(model);
    for (const r42_range & r : final_wanted) {
        if (!r43_range_covered(covered, r.lo, r.hi)) {
            GGML_ABORT("R4.3 strict: new runtime file mapping appeared during residency finalization");
        }
        if (!r423_range_resident((void *)r.lo, (size_t)(r.hi - r.lo))) {
            GGML_ABORT("R4.3 strict: runtime file residency audit found a nonresident page");
        }
    }

    const size_t avail1 = r42_mem_available();
    if (!avail1 || avail1 < g_r42_oom_guard) {
        GGML_ABORT(
            "R4.3 strict: hard guard violated after runtime lock: MemAvailable=%.2f GiB guard=%.2f GiB",
            (double)avail1/(1ULL<<30), (double)g_r42_oom_guard/(1ULL<<30));
    }
    g_r43_runtime_lock_ranges = std::move(covered);
    TIER_LOG("resident: R4.3 runtime regular-file mappings locked %.2f GiB; MemAvailable=%.2f GiB VmLck=%.2f GiB\n",
            (double)newly_locked/(1ULL<<30), (double)avail1/(1ULL<<30),
            (double)r423_vmlck_bytes()/(1ULL<<30));
    return newly_locked;
#else
    return 0;
#endif
}

static size_t r43_rebind_full_resident_tensor(
        const llama_model & model, ggml_tensor * w, store & st) {
    if (!w || !w->data || !st.w_hot || !st.w_hot->buffer || !st.w_hot->data) {
        GGML_ABORT("R4.3 strict: FULL_RESIDENT tensor has no complete backing");
    }
    if (st.hot_type != w->type || st.hot_converted) {
        GGML_ABORT("R4.3 strict: FULL_RESIDENT %s is not canonical/native", w->name);
    }
    if (w->view_src || st.w_hot->view_src) {
        GGML_ABORT("R4.3 strict: FULL_RESIDENT alias refuses view tensor %s", w->name);
    }
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        if (w->ne[d] != st.w_hot->ne[d] || w->nb[d] != st.w_hot->nb[d]) {
            GGML_ABORT("R4.3 strict: FULL_RESIDENT shape/stride mismatch for %s dim=%d", w->name, d);
        }
    }
    const size_t n = ggml_nbytes(w);
    if (ggml_nbytes(st.w_hot) != n || ggml_backend_buffer_is_host(st.w_hot->buffer)) {
        GGML_ABORT("R4.3 strict: FULL_RESIDENT backing mismatch for %s", w->name);
    }

    void * const old_data = w->data;
    const bool old_discardable = model.weights_discardable(old_data);

    // Preserve tensor identity. Every existing graph leaf, model-layer field and
    // g_stores key continues to reference the same ggml_tensor object, but the
    // object's authoritative backing is now the already-materialized canonical
    // GPU tensor. Copy backend-private extra metadata as well as buffer/data.
    w->buffer = st.w_hot->buffer;
    w->data   = st.w_hot->data;
    w->extra  = st.w_hot->extra;
    st.poolable = false;
    st.discardable = false;

    // A FULL_RESIDENT layer has no legitimate CPU-cold source.  ptrs[] was
    // populated before the rebind and would otherwise retain raw addresses into
    // the now-dead GGUF source.  Poison that alias table explicitly so a future
    // accidental cold path fails closed instead of silently refaulting weights.
    if (st.ptrs && st.ptrs->data) {
        memset(st.ptrs->data, 0, ggml_nbytes(st.ptrs));
    }

    if (r48_model_source_overlaps(w->data, ggml_nbytes(w))) {
        GGML_ABORT("R4.8 strict: FULL_RESIDENT %s still overlaps captured model source after rebind", w->name);
    }
    (void) old_discardable;
    return n;
}

static void r43_audit_model_backing(const llama_model & model) {
    const int n_expert = (int)model.hparams.n_expert;
    std::unordered_set<const ggml_tensor *> seen;
    size_t mmap_live = 0;

    // R4.3.5: build the READY residency set from FINAL live CPU backing,
    // not from the historical pre-rebind startup lock set.
    //
    // FULL_RESIDENT tensors have deliberately been rebound to canonical GPU
    // storage. Their former GGUF pages may therefore legitimately cease to be
    // live backing and must not keep READY hostage.
    const size_t ps = (size_t)sysconf(_SC_PAGESIZE);
    std::vector<r42_range> final_live;

    auto add_live_range = [&](uintptr_t lo, size_t n) {
        if (!lo || !n) return;

        if (n > UINTPTR_MAX - lo) {
            GGML_ABORT("R4.3 READY audit: live backing address overflow");
        }

        const uintptr_t end = lo + n;
        const uintptr_t plo = lo & ~(uintptr_t)(ps - 1);

        if (end > UINTPTR_MAX - (ps - 1)) {
            GGML_ABORT("R4.3 READY audit: live backing page alignment overflow");
        }

        const uintptr_t phi =
            (end + ps - 1) & ~(uintptr_t)(ps - 1);

        if (phi > plo) {
            final_live.push_back({plo, phi});
        }
    };

    for (const auto & kv : model.tensors_by_name) {
        const ggml_tensor * w = kv.second;
        if (!w || !w->data || !seen.insert(w).second) continue;

        if (!r48_model_source_overlaps(w->data, ggml_nbytes(w))) {
            continue;
        }

        const uintptr_t lo = (uintptr_t)w->data;
        const size_t n = ggml_nbytes(w);

        if (n > UINTPTR_MAX - lo) {
            GGML_ABORT(
                "R4.3 READY audit: live mmap tensor %s range overflow",
                w->name);
        }

        const uintptr_t hi = lo + n;

        if (!r43_range_covered(g_r43_host_lock_ranges, lo, hi)) {
            GGML_ABORT(
                "R4.3 READY audit: live mmap tensor %s is outside locked host ranges",
                w->name);
        }

        add_live_range(lo, n);
        mmap_live += n;
    }

    for (const auto & kv : g_stores) {
        const ggml_tensor * w = kv.first;
        const store & st = kv.second;

        const bool gpu_full =
            st.il >= 0 &&
            (size_t)st.il < g_r42_full_layer.size() &&
            g_r42_full_layer[(size_t)st.il];

        if (gpu_full) {
            if (!st.w_hot ||
                w->buffer != st.w_hot->buffer ||
                w->data   != st.w_hot->data ||
                w->extra  != st.w_hot->extra ||
                r48_model_source_overlaps(w->data, ggml_nbytes(w))) {
                GGML_ABORT(
                    "R4.3 READY audit: FULL_RESIDENT alias invalid for %s",
                    w->name);
            }

            if (st.ptrs && st.ptrs->data) {
                const int64_t * pt =
                    (const int64_t *)st.ptrs->data;

                for (int e = 0; e < n_expert; ++e) {
                    if (pt[e] != 0) {
                        GGML_ABORT(
                            "R4.3 READY audit: FULL_RESIDENT %s retains stale host ptr expert=%d",
                            w->name, e);
                    }
                }
            }

            // Critically: do NOT add the former host/GGUF range here.
            continue;
        }

        if (!st.ptrs || !st.ptrs->data) {
            GGML_ABORT(
                "R4.3 READY audit: partial store %s has no pointer table",
                w->name);
        }

        const int64_t * pt =
            (const int64_t *)st.ptrs->data;

        const size_t slice = st.canonical_slice_bytes;

        if (!st.canonical_host_buffer ||
            !st.canonical_host_base ||
            st.canonical_host_bytes < ggml_nbytes(w)) {
            GGML_ABORT(
                "R4.4.1 READY audit: partial store %s lacks owned canonical host backing",
                w->name);
        }

        if (w->buffer != st.canonical_host_buffer ||
            w->data   != st.canonical_host_base) {
            GGML_ABORT(
                "R4.4.1 READY audit: partial tensor %s is not rebound to its "
                "owned canonical host allocation",
                w->name);
        }

        if (r48_model_source_overlaps(w->data, ggml_nbytes(w))) {
            GGML_ABORT(
                "R4.4.1 READY audit: partial tensor %s still aliases GGUF mmap",
                w->name);
        }

        if (!r423_range_resident(
                st.canonical_host_base,
                st.canonical_host_bytes)) {
            GGML_ABORT(
                "R4.4.1 READY audit: owned canonical host backing nonresident for %s",
                w->name);
        }

        const uintptr_t owned_lo =
            (uintptr_t)st.canonical_host_base;
        const uintptr_t owned_hi =
            owned_lo + st.canonical_host_bytes;

        for (int e = 0; e < n_expert; ++e) {
            if (!pt[e]) {
                GGML_ABORT(
                    "R4.3 READY audit: %s expert %d has no backing",
                    w->name, e);
            }

            const uintptr_t lo = (uintptr_t)pt[e];

            if (slice > UINTPTR_MAX - lo) {
                GGML_ABORT(
                    "R4.3 READY audit: %s expert %d range overflow",
                    w->name, e);
            }

            const uintptr_t hi = lo + slice;

            // R4.4.1 ownership proof is stronger than mmap-range bookkeeping:
            // every CPU-cold expert must point into the store's single owned
            // canonical host buffer.
            if (lo < owned_lo || hi > owned_hi) {
                GGML_ABORT(
                    "R4.4.1 READY audit: %s expert %d pointer escapes owned "
                    "canonical host backing",
                    w->name, e);
            }

            const uintptr_t expected =
                owned_lo + (uintptr_t)e * st.canonical_slice_bytes;

            if (lo != expected) {
                GGML_ABORT(
                    "R4.4.1 READY audit: %s expert %d pointer mismatch "
                    "got=%p expected=%p",
                    w->name, e,
                    (void *)lo,
                    (void *)expected);
            }

            if (r48_model_source_overlaps(
                    (const void *)lo, slice)) {
                GGML_ABORT(
                    "R4.4.1 READY audit: %s expert %d still points into GGUF mmap",
                    w->name, e);
            }

            // Keep this in final_live for R4.4.1 so the existing READY
            // mincore/relock machinery remains as an independent cross-check.
            // R4.4.2 can delete the historical mmap topology entirely.
            add_live_range(lo, slice);
        }
    }

    // R4.8: audit canonical CPU authorities independently of hot-store
    // existence.  This covers both ordinary partial-hot tensors and S=0
    // CPU-only expert banks.
    for (const auto & kv : g_r48_cpu_authority) {
        const ggml_tensor * w = kv.first;
        const r48_owned_host_authority & a = kv.second;
        if (!w || !a.buffer || !a.base || a.bytes < ggml_nbytes(w) ||
            w->buffer != a.buffer || w->data != a.base ||
            !ggml_backend_buffer_is_host(w->buffer)) {
            GGML_ABORT("R4.8 READY audit: canonical CPU authority invalid for %s", w ? w->name : "<null>");
        }
        if (r48_model_source_overlaps(a.base, ggml_nbytes(w))) {
            GGML_ABORT("R4.8 READY audit: canonical CPU authority overlaps captured GGUF source for %s", w->name);
        }
        if (!r423_range_resident(a.base, a.bytes)) {
            GGML_ABORT("R4.8 READY audit: canonical CPU authority nonresident for %s", w->name);
        }
        add_live_range((uintptr_t)a.base, a.bytes);
    }

    final_live = r43_merge_ranges(std::move(final_live));

    size_t final_live_bytes = 0;

    for (const r42_range & r : final_live) {
        const size_t n = (size_t)(r.hi - r.lo);

        //
        // Reassert the invariant on the FINAL topology.
        //
        // mlock() of an already-locked range is harmless/idempotent. If a VMA
        // was replaced during materialization this also prevents a same-address
        // replacement from accidentally passing merely because it happens to
        // be resident in page cache right now.
        //
        r42_lock(
            (void *)r.lo,
            n,
            "R4.3 READY final live model backing");

        if (!r423_range_resident((void *)r.lo, n)) {
            GGML_ABORT(
                "R4.3 READY audit: final live model backing contains a nonresident page");
        }

        final_live_bytes += n;
    }

    //
    // From READY onward this is the authoritative host lock topology.
    // Historical pages belonging solely to tensors rebound FULL_RESIDENT on
    // GPU are intentionally no longer part of the invariant.
    //
    g_r43_host_lock_ranges = final_live;
    g_r43_host_locked_bytes = final_live_bytes;

    TIER_LOG(
        "resident: R4.4.1 owned-backing audit "
        "live_mmap=%.2f GiB final_live=%.2f GiB ranges=%zu "
        "full_aliases=%d PASS\n",
        (double)mmap_live/(1ULL<<30),
        (double)final_live_bytes/(1ULL<<30),
        g_r43_host_lock_ranges.size(),
        g_r43_rebound_tensors);
}

size_t expert_weight_bytes(const llama_model & model) {
    size_t b = 0;
    for (int il = 0; il < (int) model.hparams.n_layer(); il++) {
        const llama_layer & l = model.layers[il];
        for (ggml_tensor * w : {l.ffn_gate_exps, l.ffn_up_exps, l.ffn_down_exps, l.ffn_gate_up_exps}) {
            if (w) {
                b += ggml_nbytes(w);
            }
        }
    }
    return b;
}

static void tier_register_h200_runtime(const llama_model & model) {
    if (!h200_engine_enabled()) return;
    int registered = 0;
    const int n_runtime_layers = h200_engine_enabled()
        ? std::min<int>((int)model.layers.size(), (int)model.hparams.n_layer() + (int)model.hparams.n_layer_nextn)
        : (int)model.hparams.n_layer();
    for (int il = 0; il < n_runtime_layers; ++il) {
        const llama_layer & lm = model.layers[il];
        if (!lm.ffn_gate_exps || !lm.ffn_up_exps || !lm.ffn_down_exps) continue;
        auto ig = g_stores.find(lm.ffn_gate_exps);
        auto iu = g_stores.find(lm.ffn_up_exps);
        auto id = g_stores.find(lm.ffn_down_exps);
        if (ig == g_stores.end() || iu == g_stores.end() || id == g_stores.end()) continue;
        store & sg = ig->second;
        store & su = iu->second;
        store & sd = id->second;
        if (sg.device_index < 0 || sg.device_index != su.device_index || sg.device_index != sd.device_index) continue;
        if (sg.device_index >= (int) g_device_tiers.size()) continue;
        device_tier & D = g_device_tiers[(size_t) sg.device_index];
        if (!D.dev || llama_kernel_atlas::backend_of(D.dev) != llama_kernel_atlas::backend_kind::cuda) continue;
        // The CUDA H200 ABI assumes hot and canonical tensors have identical
        // encodings. Converted hot stores use the generic tier path until the
        // ABI grows explicit hot dtype metadata.
        if (sg.hot_converted || su.hot_converted || sd.hot_converted) continue;
        const int cuda_ordinal = llama_kernel_atlas::backend_local_ordinal(D.dev);
        if (cuda_ordinal < 0 || !tier_resolve_h200_hooks(D.dev) || !g_fn_h200_available(cuda_ordinal)) continue;
        layer_tier & L = g_layers[il];
        if (L.ws.empty()) continue;

        ggml_cuda_h200_moe_desc_v2 d{};
        d.abi_version = GGML_CUDA_H200_MOE_ABI_VERSION;
        d.cuda_device = cuda_ordinal;
        d.layer_id = il;
        d.n_expert_used = (int32_t) model.hparams.n_expert_used();
        d.gate = lm.ffn_gate_exps;
        d.up = lm.ffn_up_exps;
        d.down = lm.ffn_down_exps;
        d.ptrs_gate_host = sg.ptrs ? (const int64_t *) sg.ptrs->data : nullptr;
        d.ptrs_up_host = su.ptrs ? (const int64_t *) su.ptrs->data : nullptr;
        d.ptrs_down_host = sd.ptrs ? (const int64_t *) sd.ptrs->data : nullptr;
        d.gate_hot = sg.w_hot;
        d.up_hot = su.w_hot;
        d.down_hot = sd.w_hot;
        d.lut_device = sg.lut;
        d.lut_host = L.lut_host.empty() ? nullptr : L.lut_host.data();
        d.cold_mask_host = sd.mask ? (const int32_t *) sd.mask->data : nullptr;
        d.sentinel = L.sentinel;
        d.n_hot_slots = L.n_slots;
        d.counts_host = sd.counts ? (int32_t *) sd.counts->data : nullptr;
        d.mapped_gate_device = L.mapped_gate_device.empty() ? nullptr : L.mapped_gate_device.data();
        d.mapped_up_device = L.mapped_up_device.empty() ? nullptr : L.mapped_up_device.data();
        d.mapped_down_device = L.mapped_down_device.empty() ? nullptr : L.mapped_down_device.data();
        d.prefill_dg_min_m = (int32_t) std::max(1, getenv("LLAMA_H200_PREFILL_DG_MIN_M") ? atoi(getenv("LLAMA_H200_PREFILL_DG_MIN_M")) : 8);
        d.prefill_tile_experts = (int32_t) std::max(4, std::min(64, getenv("LLAMA_H200_PREFILL_TILE_EXPERTS") ? atoi(getenv("LLAMA_H200_PREFILL_TILE_EXPERTS")) : 32));
        d.decode_native_max_tokens = (int32_t) std::max(1, getenv("LLAMA_H200_DECODE_NATIVE_MAX_TOKENS") ? atoi(getenv("LLAMA_H200_DECODE_NATIVE_MAX_TOKENS")) : 8);
        d.flags = GGML_CUDA_H200_MOE_F_SWIGLU;
        if (!getenv("LLAMA_H200_PREFILL_DEEPGEMM") || atoi(getenv("LLAMA_H200_PREFILL_DEEPGEMM")) != 0) d.flags |= GGML_CUDA_H200_MOE_F_ALLOW_DG;
        if (getenv("LLAMA_H200_MAPPED_MEDIUM") && atoi(getenv("LLAMA_H200_MAPPED_MEDIUM")) != 0) d.flags |= GGML_CUDA_H200_MOE_F_ALLOW_MAPPED;
        if (!getenv("LLAMA_EXPERT_CPU_COLD_STRICT") || atoi(getenv("LLAMA_EXPERT_CPU_COLD_STRICT")) != 0) d.flags |= GGML_CUDA_H200_MOE_F_STRICT_GPU;

        if (g_fn_h200_register(&d) == 0) {
            TIER_LOG("expert tier: H200 runtime registration rejected layer %d\n", il);
            continue;
        }
        L.h200_registered = true;
        registered++;
    }
    TIER_LOG("expert tier: H200 graph-stable routed runtime registered %d layer(s)\n", registered);
    if (registered == 0) {
        GGML_ABORT("LLAMA_H200_ENGINE=1 but no GLM routed layers registered");
    }
}

// correctness isolation: complementary CPU hot masks.
static std::unordered_map<ggml_tensor *, ggml_tensor *>
    g_cpu_split_hot_masks;

// correctness isolation: CPU mirrors of compact hot weights/LUT.
static std::unordered_map<ggml_tensor *, ggml_tensor *>
    g_diag_cpu_hot_mirror;

static std::unordered_map<ggml_tensor *, ggml_tensor *>
    g_diag_cpu_lut_mirror;

static std::unordered_map<ggml_tensor *, ggml_tensor *>
    g_diag_compact_exec_mask;

void init(const llama_model & model) {
    r42_init_env();
    if (!g_layers.empty()) {
        return; // already initialized
    }

    // Correctness/debug control: leave the custom tier completely uninitialized.
    //
    // With g_stores empty:
    //   build_mul_mat_id() -> ordinary ggml_mul_mat_id()
    //   begin_moe_cold()   -> false
    //
    // This therefore removes hot residency, custom CPU-cold/GPU-cold ops,
    // tier LUTs, promotion and sidecar-driven placement from the graph while
    // retaining normal llama.cpp --cpu-moe placement.
    if (const char * e = getenv("LLAMA_EXPERT_DISABLE"); e && atoi(e) != 0) {
        TIER_LOG("%s: expert tiering completely disabled by LLAMA_EXPERT_DISABLE=1\n",
                __func__);
        return;
    }

    // Dense models (no MoE): expert tier is irrelevant. Bypass completely.
    // This keeps 27B path clean: no heatmap, no hot store, no cold op,
    // no RAM pool, no predictor, no repinning overhead.
    if (model.hparams.n_expert == 0) {
        TIER_LOG("%s: expert tiering disabled (dense model, no MoE experts)\n", __func__);
        return;
    }
    if (r47_enabled() && !g_r42_strict) {
        GGML_ABORT("R4.7 requires LLAMA_EXPERT_RESIDENT=strict; static heterogeneous execution may not rely on pageable/post-READY weight authority");
    }

    const char * env_s   = getenv("LLAMA_EXPERT_S");
    const char * env_hot = getenv("LLAMA_EXPERT_HOT");
    if (const char * e = getenv("LLAMA_EXPERT_ADAPT")) {
        g_adapt = atoi(e) != 0;
    } else {
        g_adapt = true; // Auto-fit and online adaptation ON by default
    }
    if (r47_enabled()) {
        // R4.7 is a compiled-at-startup residency plan. Never mutate expert
        // placement after READY; activation/route/partial-output movement only.
        g_adapt = false;
        TIER_LOG("R4.7: strict static heterogeneous placement enabled; adaptive expert promotion disabled\n");
    }

    llama_kernel_atlas::init();
    if (const char * e = getenv("LLAMA_GEN1_LFT")) g_gen1_lft = atoi(e) != 0;
    if (const char * e = getenv("LLAMA_GEN1_PROMOTION_MARGIN")) g_gen1_promotion_margin = std::max(1.0, atof(e));
    if (const char * e = getenv("LLAMA_GEN1_DECODE_HORIZON_EVENTS")) g_gen1_decode_horizon_events = std::max(1.0, atof(e));
    if (const char * e = getenv("LLAMA_GEN1_PREFILL_HORIZON_EVENTS")) g_gen1_prefill_horizon_events = std::max(1.0, atof(e));
    if (const char * e = getenv("LLAMA_EXPERT_HOT_CONVERT_GBPS")) g_gen1_hot_convert_gbps = std::max(0.1, atof(e));

    if (const char * e = getenv("LLAMA_EXPERT_ADAPT_INTERVAL")) {
        g_adapt_interval = std::max(1, atoi(e));
    }
    if (const char * e = getenv("LLAMA_EXPERT_ADAPT_WARMUP")) {
        g_adapt_warmup = std::max(0, atoi(e));
    }
    if (const char * e = getenv("LLAMA_EXPERT_ADAPT_MIN_DWELL")) {
        g_adapt_min_dwell = std::max(1, atoi(e));
    }
    if (const char * e = getenv("LLAMA_EXPERT_ADAPT_RATIO")) {
        g_adapt_promotion_ratio = std::max(1.0f, (float) atof(e));
    }
    if (const char * e = getenv("LLAMA_EXPERT_ADAPT_COLD_GATE")) {
        g_adapt_cold_gate = atoi(e) != 0;
    }
    if (const char * e = getenv("LLAMA_EXPERT_ADAPT_COLD_ALPHA")) {
        g_adapt_cold_ewma_alpha = std::min(1.0f, std::max(0.001f, (float) atof(e)));
    }
    if (const char * e = getenv("LLAMA_EXPERT_ADAPT_COLD_LOW")) {
        g_adapt_cold_low = std::max(0.0f, (float) atof(e));
    }
    if (const char * e = getenv("LLAMA_EXPERT_ADAPT_COLD_MID")) {
        g_adapt_cold_mid = std::max(g_adapt_cold_low, (float) atof(e));
    }
    if (const char * e = getenv("LLAMA_EXPERT_ADAPT_COLD_HIGH")) {
        g_adapt_cold_high = std::max(g_adapt_cold_mid, (float) atof(e));
    }
    if (const char * e = getenv("LLAMA_EXPERT_ADAPT_INTERVAL_LOW")) {
        g_adapt_interval_low = std::max(1, atoi(e));
    }
    if (const char * e = getenv("LLAMA_EXPERT_ADAPT_INTERVAL_MID")) {
        g_adapt_interval_mid = std::max(1, atoi(e));
    }
    if (const char * e = getenv("LLAMA_EXPERT_ADAPT_INTERVAL_HIGH")) {
        g_adapt_interval_high = std::max(1, atoi(e));
    }
    if (const char * e = getenv("LLAMA_EXPERT_ADAPT_INTERVAL_URGENT")) {
        g_adapt_interval_urgent = std::max(1, atoi(e));
    }
    if (const char * e = getenv("LLAMA_EXPERT_LAYER_BALANCE")) {
        g_layer_balance = atoi(e) != 0;
    }
    if (const char * e = getenv("LLAMA_EXPERT_LAYER_MIN_S")) {
        g_layer_min_slots = std::max(1, atoi(e));
    }
    if (const char * e = getenv("LLAMA_EXPERT_LAYER_HEAT_PRIOR")) {
        g_layer_heat_prior = std::max(0.0f, (float) atof(e));
    }
    if (const char * e = getenv("LLAMA_H200_PREFILL_INITIAL_FRACTION")) {
        g_prefill_initial_fraction = std::clamp((float) atof(e), 0.0f, 1.0f);
        g_decode_initial_fraction = 1.0f - g_prefill_initial_fraction;
    }
    if (const char * e = getenv("LLAMA_H200_DECODE_INITIAL_FRACTION")) {
        g_decode_initial_fraction = std::clamp((float) atof(e), 0.0f, 1.0f);
        const float sum = g_prefill_initial_fraction + g_decode_initial_fraction;
        if (sum > 0.0f) { g_prefill_initial_fraction /= sum; g_decode_initial_fraction /= sum; }
    }
    if (const char * e = getenv("LLAMA_H200_PHASE_SEED_STRENGTH")) {
        g_phase_seed_strength = std::max(0.0f, (float) atof(e));
    }
    if (const char * e = getenv("LLAMA_H200_REQUEST_CACHE_STRENGTH")) {
        g_request_recent_strength = std::max(0.0f, (float) atof(e));
    }
    if (const char * e = getenv("LLAMA_H200_REQUEST_CACHE_DECAY")) {
        g_request_recent_decay = std::clamp((float) atof(e), 0.0f, 0.9999f);
    }
    if (const char * e = getenv("LLAMA_H200_DECODE_PROMOTIONS_PER_GRAPH")) {
        g_decode_promotions_per_graph = std::max(1, atoi(e));
    }
    if (const char * e = getenv("LLAMA_EXPERT_ASYNC_PROMOTE")) {
        g_async_promote = atoi(e) != 0;
    }
    if (const char * e = getenv("LLAMA_EXPERT_MADVISE")) {
        g_madvise = atoi(e) != 0;
    }
    if (const char * e = getenv("LLAMA_EXPERT_RAMPOOL")) {
        g_pool_bytes = (size_t) (atof(e)*1073741824.0);
    }
    if (const char * e = getenv("LLAMA_EXPERT_PREDICT")) {
        g_predict = atoi(e) != 0;
    }
    if (const char * e = getenv("LLAMA_EXPERT_PREDICT_LOG")) {
        if (e[0]) {
            g_pred_log = fopen(e, "w");
            if (!g_pred_log) {
                TIER_LOG("%s: cannot open predict log '%s'\n", __func__, e);
            }
            std::string rpath(e);
            const auto dot = rpath.rfind('.');
            if (dot != std::string::npos) {
                rpath = rpath.substr(0, dot) + ".route" + rpath.substr(dot);
            } else {
                rpath += ".route";
            }
            g_route_log = fopen(rpath.c_str(), "w");
            if (!g_route_log) {
                TIER_LOG("%s: cannot open route trace '%s'\n", __func__, rpath.c_str());
            }
        }
    }
    if (const char * e = getenv("LLAMA_EXPERT_POOL_FILL_MB")) {
        g_pool_fill_budget_per_update =
                (size_t)std::max(0.0, atof(e))*1024ULL*1024ULL;
    }
    if (const char * e = getenv("LLAMA_EXPERT_PREFETCH_MB")) {
        g_work_budget = (int64_t) (atof(e)*1048576.0);
    }
    if (const char * e = getenv("LLAMA_EXPERT_PREFETCH_GB")) {
        g_poolB_bytes = (size_t) (atof(e)*1073741824.0);
    }
    if (const char * e = getenv("LLAMA_EXPERT_PREFETCH_THREADS")) {
        g_n_workers = std::min(8, std::max(1, atoi(e)));
    }
    const bool want_pread = [] {
        const char * e = getenv("LLAMA_EXPERT_PREAD");
        return !e || atoi(e) != 0;
    }();

    // Strict aggregate residency has exactly one host authority: the model mmap
    // ranges that remain CPU-live. Legacy RAM pools/pread/speculative pools create
    // additional aliases and make a zero-disk backing proof impossible. Fail
    // closed instead of silently building a second host residency system.
    if (g_r42_strict) {
        if (want_pread) {
            GGML_ABORT("R4.3 strict requires explicit LLAMA_EXPERT_PREAD=0");
        }
        if (g_pool_bytes != 0 || g_poolB_bytes != 0) {
            GGML_ABORT("R4.3 strict requires LLAMA_EXPERT_RAMPOOL=0 and LLAMA_EXPERT_PREFETCH_GB=0");
        }
        g_pool_fill_budget_per_update = 0;
        g_work_budget = 0;
        g_pread_disabled = true;
        g_madvise = false; // strict mode forbids legacy WILLNEED/DONTNEED page-hint paths
    }

    bool manual_S = false;
    if (env_s) {
        g_S = std::max(0, atoi(env_s));
        manual_S = (env_s != nullptr);
    }

    if (const char * e = getenv("LLAMA_EXPERT_TMAX")) {
        g_tmax = std::max(0, atoi(e));
    }

    TIER_LOG("%s: adaptive repin: %s warmup=%d interval=%d min_dwell=%d ratio=%.2f\n",
            __func__,
            g_adapt ? "on" : "off",
            g_adapt_warmup,
            g_adapt_interval,
            g_adapt_min_dwell,
            g_adapt_promotion_ratio);
    TIER_LOG("%s: adaptive cold gate: %s alpha=%.3f thresholds=%.1f/%.1f/%.1f%% intervals=%d/%d/%d/%d\n",
            __func__, g_adapt_cold_gate ? "on" : "off", g_adapt_cold_ewma_alpha,
            100.0f*g_adapt_cold_low, 100.0f*g_adapt_cold_mid, 100.0f*g_adapt_cold_high,
            g_adapt_interval_low, g_adapt_interval_mid, g_adapt_interval_high, g_adapt_interval_urgent);
    TIER_LOG("%s: layer-balanced residency: %s min_S=%d heat_prior=%.3f%s\n",
            __func__, g_layer_balance ? "on" : "off", g_layer_min_slots, g_layer_heat_prior,
            manual_S ? " (manual LLAMA_EXPERT_S disables balancing)" : "");
    TIER_LOG("%s: Gen1 LFT: %s promotion_margin=%.2f horizons(decode/prefill)=%.0f/%.0f hot_convert=%.2fGB/s atlas=%s\n",
            __func__, g_gen1_lft ? "on" : "off", g_gen1_promotion_margin,
            g_gen1_decode_horizon_events, g_gen1_prefill_horizon_events,
            g_gen1_hot_convert_gbps, llama_kernel_atlas::enabled() ? "on" : "off");

    // Phase 9: NUMA topology detection and affinity policy
    if (const char * e = getenv("LLAMA_EXPERT_NUMA_POLICY")) {
        if (strcmp(e, "none") == 0) {
            g_numa_policy = LLAMA_CPU_POLICY_NONE;
        } else if (strcmp(e, "physical") == 0) {
            g_numa_policy = LLAMA_CPU_POLICY_PHYSICAL;
        } else if (strcmp(e, "numa_local") == 0) {
            g_numa_policy = LLAMA_CPU_POLICY_NUMA_LOCAL;
        } else if (strcmp(e, "numa_bind") == 0) {
            g_numa_policy = LLAMA_CPU_POLICY_NUMA_BIND;
        } else {
            g_numa_policy = LLAMA_CPU_POLICY_NUMA_LOCAL;
        }
    }
    if (const char * e = getenv("LLAMA_EXPERT_NUMA_NODE")) {
        g_numa_preferred_node = atoi(e);
    }

    // Initialize NUMA topology
    if (!g_numa_initialized) {
        if (llama_cpu_detect_topology(&g_numa_topo) == 0) {
            llama_cpu_detect_gpu_mapping(&g_numa_topo);
            g_numa_initialized = true;
            TIER_LOG("%s: NUMA topology: %d nodes detected\n", __func__, g_numa_topo.n_nodes);
            for (int i = 0; i < g_numa_topo.n_nodes; i++) {
                TIER_LOG("%s:   node %d: %d CPUs, %zu MiB memory\n", __func__, i,
                        g_numa_topo.cpus_per_node[i],
                        g_numa_topo.mem_per_node[i] / (1024 * 1024));
            }
            // Print GPU-to-NUMA mapping
            for (int i = 0; i < g_numa_topo.n_nodes; i++) {
                if (g_numa_topo.gpus[i].n_gpus > 0) {
                    TIER_LOG("%s:   node %d GPUs: ", __func__, i);
                    for (int j = 0; j < g_numa_topo.gpus[i].n_gpus; j++) {
                        TIER_LOG("gpu%d ", g_numa_topo.gpus[i].gpu_ids[j]);
                    }
                    TIER_LOG("\n");
                }
            }
        } else {
            TIER_LOG("%s: NUMA topology detection failed, running without NUMA affinity\n", __func__);
        }
    }

    const int n_layer_main = model.hparams.n_layer();
    // GLM-5.2 H200 also routes the appended block-78 NextN/MTP MoE through
    // the same residency engine. Other models retain historical main-layer scope.
    const int n_layer = h200_engine_enabled()
        ? std::min<int>((int)model.layers.size(), n_layer_main + (int)model.hparams.n_layer_nextn)
        : n_layer_main;
    const int n_expert = model.hparams.n_expert;

    if (g_route_log) {
        tier_resolve_moe_hooks();
        MOE_ROUTE_HOOK(g_route_log, n_layer);
    }

    std::vector<std::vector<std::pair<int64_t, int32_t>>> heat;
    if (env_hot && env_hot[0] && !parse_heat_csv(env_hot, n_layer, heat)) {
        return;
    }
    std::vector<std::vector<std::pair<int64_t, int32_t>>> heat_prefill;
    std::vector<std::vector<std::pair<int64_t, int32_t>>> heat_decode;
    if (const char * e = getenv("LLAMA_H200_PREFILL_HEAT"); e && *e) {
        if (!parse_heat_csv(e, n_layer, heat_prefill)) return;
    }
    if (const char * e = getenv("LLAMA_H200_DECODE_HEAT"); e && *e) {
        if (!parse_heat_csv(e, n_layer, heat_decode)) return;
    }

    // sidecar persistence: compute fingerprint, set path, load if no HOT override
    g_legacy_fingerprint = compute_legacy_fingerprint(model);
    g_fingerprint = compute_fingerprint(model);
    TIER_LOG("%s: R39_SIDECAR_V2 stable fingerprint %016llx legacy %016llx (runtime placement excluded)\n",
            __func__, (unsigned long long) g_fingerprint,
            (unsigned long long) g_legacy_fingerprint);
    const std::string mpath = model.path();
    if (!mpath.empty()) {
        g_sidecar_path = mpath + ".tier";
    }
    if (!env_hot || !env_hot[0]) {
        const auto sidecar_heat = load_sidecar(model);
        if (!sidecar_heat.empty()) {
            heat.resize(n_layer);
            for (int il = 0; il < n_layer && il < (int) sidecar_heat.size(); il++) {
                for (int e = 0; e < n_expert && e < (int) sidecar_heat[il].size(); e++) {
                    if (sidecar_heat[il][e] > 0.0f) {
                        heat[il].emplace_back((int64_t) sidecar_heat[il][e], e);
                    }
                }
            }
        }
    } else {
        TIER_LOG("%s: LLAMA_EXPERT_HOT set, ignoring sidecar\n", __func__);
    }

    // If dedicated phase traces are absent, use the legacy heat as a neutral
    // prior for that phase.  When both are supplied, construct a weighted union
    // solely for *initial* HBM placement; phase-specific priors remain separate.
    if (heat_prefill.empty()) heat_prefill = heat;
    if (heat_decode.empty())  heat_decode  = heat;
    if (!heat_prefill.empty() || !heat_decode.empty()) {
        heat.assign(n_layer, {});
        for (int il = 0; il < n_layer; ++il) {
            std::vector<double> merged(n_expert, 0.0);
            double ptotal = 0.0, dtotal = 0.0;
            if (il < (int)heat_prefill.size()) for (const auto & p : heat_prefill[il])
                if (p.second >= 0 && p.second < n_expert) ptotal += (double)std::max<int64_t>(0,p.first);
            if (il < (int)heat_decode.size()) for (const auto & p : heat_decode[il])
                if (p.second >= 0 && p.second < n_expert) dtotal += (double)std::max<int64_t>(0,p.first);

            if (ptotal > 0.0 && il < (int)heat_prefill.size()) for (const auto & p : heat_prefill[il])
                if (p.second >= 0 && p.second < n_expert)
                    merged[p.second] += g_prefill_initial_fraction *
                            (double)std::max<int64_t>(0,p.first)/ptotal;
            if (dtotal > 0.0 && il < (int)heat_decode.size()) for (const auto & p : heat_decode[il])
                if (p.second >= 0 && p.second < n_expert)
                    merged[p.second] += g_decode_initial_fraction *
                            (double)std::max<int64_t>(0,p.first)/dtotal;

            // Existing ranking/allocation code uses integer heat. Fixed scale
            // preserves probability ordering without sample-length bias.
            for (int e = 0; e < n_expert; ++e) if (merged[e] > 0.0)
                heat[il].emplace_back((int64_t)(merged[e]*1000000.0 + 0.5), e);
        }
        TIER_LOG("%s: R40_PHASE_NORMALIZED initial phase heat uses per-layer route probabilities\n", __func__);
        TIER_LOG("%s: phase-aware initial ranking prefill=%.0f%% decode=%.0f%% seed_strength=%.2f\n",
                __func__, 100.0f*g_prefill_initial_fraction, 100.0f*g_decode_initial_fraction, g_phase_seed_strength);
    }

    if (getenv("LLAMA_EXPERT_STATS") || getenv("LLAMA_EXPERT_USAGE")) {
        atexit(dump_stats);
    }
    atexit(save_sidecar);

    // GPU selection is resolved per layer below so mixed backends can coexist.

    // pread demand fetch: init + KAT
    if (want_pread) {
        const std::string mpath = model.path();
        void * mbase = model.mmap_base();
        const ggml_tensor * kat_w = nullptr;
        for (int il = 0; il < n_layer && !kat_w; il++) {
            const llama_layer & l = model.layers[il];
            for (ggml_tensor * w : {l.ffn_gate_exps, l.ffn_up_exps, l.ffn_down_exps, l.ffn_gate_up_exps}) {
                if (w && w->data && ggml_backend_buffer_is_host(w->buffer)) {
                    kat_w = w;
                    break;
                }
            }
        }
        if (mpath.empty()) {
            TIER_LOG("%s: pread disabled (no model path)\n", __func__);
            g_pread_disabled = true;
        } else if (!mbase) {
            TIER_LOG("%s: pread disabled (no mmap; --no-mmap?)\n", __func__);
            g_pread_disabled = true;
        } else if (!kat_w) {
            TIER_LOG("%s: pread disabled (no host expert weights)\n", __func__);
            g_pread_disabled = true;
        } else if (!tier_pread_init(mpath.c_str())) {
            TIER_LOG("%s: pread disabled (open failed)\n", __func__);
        } else if (!tier_pread_kat(kat_w->data, (size_t) ((const char *) kat_w->data - (const char *) mbase))) {
            TIER_LOG("%s: pread disabled (KAT failed)\n", __func__);
            tier_pread_close();
        } else {
            TIER_LOG("%s: pread KAT passed\n", __func__);
            atexit(tier_pread_close);
        }
    }

    // Build one hot tier per GPU that actually owns transformer layers.  With
    // --split-mode layer this keeps x, LUT and hot expert weights on the same
    // backend and limits inter-device traffic to the normal layer boundary.
    std::vector<int> layer_device(n_layer, -1);
    std::unordered_map<ggml_backend_dev_t, int> device_index;
    g_device_tiers.clear();

    for (int il = 0; il < n_layer; ++il) {
        ggml_backend_dev_t layer_dev = model.dev_layer(il);
        if (!layer_dev || ggml_backend_dev_type(layer_dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
            continue;
        }
        auto it = device_index.find(layer_dev);
        int di = -1;
        if (it == device_index.end()) {
            di = (int) g_device_tiers.size();
            device_index.emplace(layer_dev, di);
            device_tier D;
            D.dev = layer_dev;
            g_device_tiers.push_back(std::move(D));
        } else {
            di = it->second;
        }
        layer_device[il] = di;
        g_device_tiers[di].n_layers++;
    }

    if (g_device_tiers.empty()) {
        TIER_LOG("%s: expert tiering disabled (no GPU-owned transformer layers; use --n-gpu-layers all)\n", __func__);
        return;
    }

    int n_tensors = 0;
    // R4.6.0 unique-sentinel fanout is the default. It costs top-k-1 extra
    // zero expert slots on each partial layer, but removes duplicate compact
    // IDs from the hot path and unlocks tiled/grouped MMID kernels. Set to 0
    // only for A/B rollback.
    const bool r460_unique_sentinels = env_truthy("LLAMA_EXPERT_R460_UNIQUE_SENTINELS", true);
    const int r460_route_sentinels = r460_unique_sentinels
        ? std::max(1, (int) model.hparams.n_expert_used()) : 1;
    TIER_LOG("resident: R4.6.0 unique MMID sentinels=%d topk=%d enabled=%d\n",
            r460_route_sentinels, (int) model.hparams.n_expert_used(), r460_unique_sentinels ? 1 : 0);
    std::unordered_map<const ggml_tensor *, enum ggml_type> planned_hot_types;
    // Partial slots may need a sentinel-safe execution representation; full
    // resident layers always use canonical/native bytes. Keep both costs.
    std::vector<size_t> layer_slot_bytes(n_layer, 0);
    std::vector<size_t> layer_canonical_slot_bytes(n_layer, 0);
    std::vector<int>    layer_slots(n_layer, 0);
    for (int il = 0; il < n_layer; ++il) {
        const int di = layer_device[il];
        if (di < 0) {
            continue; // CPU-owned layers remain entirely cold
        }
        const llama_layer & l = model.layers[il];
        for (ggml_tensor * w : {l.ffn_gate_exps, l.ffn_up_exps, l.ffn_down_exps, l.ffn_gate_up_exps}) {
            if (!w || !ggml_backend_buffer_is_host(w->buffer)) {
                continue;
            }
            if (w->ne[3] != 1 || n_expert <= 0 || (int) w->ne[2] != n_expert) {
                continue;
            }
            n_tensors++;
            g_device_tiers[di].n_tensors++;
            const enum ggml_type hot_type = g_r42_strict
                ? r421_partial_hot_type(w, g_device_tiers[di].dev)
                : choose_hot_type(w, g_device_tiers[di].dev);
            const size_t expert_slice = hot_slice_bytes_for(w, hot_type);
            if (expert_slice == 0) {
                TIER_LOG("%s: invalid hot representation %s for %s; skipping tensor\n",
                        __func__, ggml_type_name(hot_type), w->name);
                continue;
            }
            planned_hot_types[w] = hot_type;
            layer_slot_bytes[il] += expert_slice;
            layer_canonical_slot_bytes[il] += ggml_nbytes(w) / (size_t)n_expert;
            g_device_tiers[di].bytes_per_slot += expert_slice;
            if (hot_type != w->type) {
                TIER_LOG("expert tier: %s %s -> hot %s on %s (%.2f -> %.2f MiB/expert)\n",
                        w->name, ggml_type_name(w->type), ggml_type_name(hot_type),
                        ggml_backend_dev_name(g_device_tiers[di].dev),
                        (double)(ggml_nbytes(w)/(size_t)n_expert)/(1024.0*1024.0),
                        (double)expert_slice/(1024.0*1024.0));
            }
        }
    }
    if (n_tensors == 0) {
        TIER_LOG("%s: expert tiering disabled (no host expert weights found; use --cpu-moe)\n", __func__);
        return;
    }

    // Promotion moves one expert for one layer.  The previous stager used the
    // all-layer residency cost (~1.07 GiB on GLM-5.2) as each DMA slot even
    // though the calibrated per-layer payload is only ~14-19 MiB.
    std::vector<size_t> canonical_stage_bytes_per_slot(g_device_tiers.size(), 0);
    for (int il = 0; il < n_layer; ++il) {
        const int di = layer_device[il];
        if (di >= 0) {
            g_device_tiers[di].stage_bytes_per_slot =
                std::max(g_device_tiers[di].stage_bytes_per_slot, layer_slot_bytes[il]);
            canonical_stage_bytes_per_slot[(size_t)di] =
                std::max(canonical_stage_bytes_per_slot[(size_t)di], layer_canonical_slot_bytes[il]);
        }
    }

    // Exact single-copy dense-DG residency reservation. These F8 matrices stay
    // host-backed at load and materialize later on first use, so post-context
    // free HBM alone would otherwise let the expert cache consume their space.
    size_t h200_dense_dg_bytes = 0;
    if (h200_engine_enabled() && env_truthy("LLAMA_H200_DG_SINGLE_COPY", true)) {
        for (const auto & kv : model.tensors_by_name) {
            const ggml_tensor * w = kv.second;
            if (!h200_dense_dg_graph_enabled(w)) continue;
            const size_t raw = (size_t)w->ne[0] * (size_t)w->ne[1]; // raw E4M3
            const size_t scales = (size_t)(w->ne[0]/128) * (size_t)(w->ne[1]/128) * sizeof(float);
            h200_dense_dg_bytes += raw + scales;
        }
        TIER_LOG("%s: H200 single-copy dense DG future residency = %.2f GiB\n",
                __func__, h200_dense_dg_bytes/(1024.0*1024.0*1024.0));
    }

    size_t reserve_mb_default = 512;
    if (const char * e = getenv("LLAMA_EXPERT_VRAM_RESERVE_MB")) {
        reserve_mb_default = (size_t) std::max(0.0, atof(e));
    }
    int active_devices = 0;
    int max_layer_slots = 0;

    for (size_t di = 0; di < g_device_tiers.size(); ++di) {
        device_tier & D = g_device_tiers[di];
        size_t reserve_mb = reserve_mb_default;
        // Heterogeneous pools need different safety margins. Device-tier index
        // follows first layer ownership, i.e. the explicit --device pipeline
        // order when --split-mode layer is used. A per-device override avoids
        // wasting XTX memory or overcommitting a 16 GiB Vega.
        const std::string reserve_key = "LLAMA_EXPERT_VRAM_RESERVE_MB_" + std::to_string(di);
        if (const char * e = getenv(reserve_key.c_str())) {
            reserve_mb = (size_t) std::max(0.0, atof(e));
        }
        size_t free_vram = 0, total_vram = 0;
        ggml_backend_dev_memory(D.dev, &free_vram, &total_vram);

        const size_t user_reserve = reserve_mb * 1024ULL * 1024ULL;

        // Explicit post-context HBM allocator. Context/KV/model buffers already
        // exist at this point, so free_vram is the correct physical input. The
        // old H200 blanket 24-GiB reserve left ~13 GiB of useful expert cache on
        // the table while still not guaranteeing space for the actual dynamic
        // resources. Reserve those resources by purpose instead.
        const char * dev_name = ggml_backend_dev_name(D.dev);
        // R42_HOPPER_DETECT: ggml_backend_dev_name() is commonly just "CUDA0",
        // so name matching never entered the H200 resource planner. The H200
        // engine flag is the reliable deployment contract here.
        const bool hopper = h200_engine_enabled() ||
                (dev_name && (strstr(dev_name, "H200") || strstr(dev_name, "H100")));
        if (h200_engine_enabled()) {
            TIER_LOG("%s: R42_HOPPER_DETECT device=%s hopper=%d explicit_runtime_reserve=%s\n",
                    __func__, dev_name ? dev_name : "(null)", hopper ? 1 : 0,
                    getenv("LLAMA_EXPERT_RUNTIME_RESERVE_MB") ?
                        getenv("LLAMA_EXPERT_RUNTIME_RESERVE_MB") : "auto");
        }
        const size_t mib = 1024ULL * 1024ULL;
        const size_t gib = 1024ULL * mib;
        const int h200_tile = std::max(4, std::min(64, getenv("LLAMA_H200_PREFILL_TILE_EXPERTS") ? atoi(getenv("LLAMA_H200_PREFILL_TILE_EXPERTS")) : 32));
        const bool cuda_device =
            llama_kernel_atlas::backend_of(D.dev) == llama_kernel_atlas::backend_kind::cuda;
        const bool generic_cuda_cold = !hopper && cuda_device &&
            env_truthy("LLAMA_EXPERT_GPU_COLD", true);
        const int generic_cold_tile = std::max(1, std::min(64,
            getenv("LLAMA_EXPERT_GPU_COLD_TILE") ? atoi(getenv("LLAMA_EXPERT_GPU_COLD_TILE")) : 32));
        // R4.5.0: generic CUDA cold allocates a reusable two-bank compressed
        // weight stage plus route/activation scratch after this planner runs.
        // Reserve it before packing experts.  256 MiB is a conservative floor
        // for Qwen3.8 ubatch=256; deployments can raise it without changing the
        // rest of the runtime-reserve accounting.
        const size_t generic_cold_floor = (size_t)(
            getenv("LLAMA_EXPERT_CUDA_COLD_WORKSPACE_MB") ?
                std::max(0, atoi(getenv("LLAMA_EXPERT_CUDA_COLD_WORKSPACE_MB"))) : 256) * mib;
        const size_t generic_cold_weights = 2ULL * (size_t)generic_cold_tile *
            std::max<size_t>(canonical_stage_bytes_per_slot[di], 1);
        const size_t cold_workspace = hopper
            ? 2ULL * (size_t)(h200_tile + 1) * std::max<size_t>(D.stage_bytes_per_slot, 1)
            : (generic_cuda_cold ? std::max(generic_cold_floor, generic_cold_weights) : 0);
        const size_t dg_transient = hopper
            ? (size_t)(getenv("LLAMA_H200_DG_WORKSPACE_MB") ? std::max(0, atoi(getenv("LLAMA_H200_DG_WORKSPACE_MB"))) : 4096) * mib
            : 0;
        const size_t dg_workspace = hopper ? dg_transient + h200_dense_dg_bytes : 0;
        // For consumer GPUs this function runs *after* model/context/KV buffers
        // exist, so free_vram already reflects those allocations. The old
        // non-Hopper 4 GiB graph + 8 GiB hard floor made a 10 GiB RTX 3080 (and
        // often a 16 GiB 9070 XT) report zero expert-cache capacity. Keep a
        // bounded post-context reserve instead; deployments can override the
        // aggregate with LLAMA_EXPERT_RUNTIME_RESERVE_MB.
        const size_t graph_workspace = hopper
            ? (size_t)(getenv("LLAMA_H200_GRAPH_WORKSPACE_MB") ? std::max(0, atoi(getenv("LLAMA_H200_GRAPH_WORKSPACE_MB"))) : 3072) * mib
            : std::max<size_t>(256*mib, total_vram/64);
        const size_t hard_floor = hopper
            ? (size_t)(getenv("LLAMA_H200_HARD_FLOOR_MB") ? std::max(0, atoi(getenv("LLAMA_H200_HARD_FLOOR_MB"))) : 6144) * mib
            : std::max<size_t>(384*mib, total_vram/48);
        const size_t fragmentation = hopper ? 1024*mib : 256*mib;
        size_t runtime_reserve = cold_workspace + dg_workspace + graph_workspace + hard_floor + fragmentation;
        if (const char * e = getenv("LLAMA_EXPERT_RUNTIME_RESERVE_MB"))
            runtime_reserve = (size_t) std::max(0.0, atof(e)) * mib;

        const size_t safety_buffer = user_reserve + runtime_reserve;
        const size_t usable_vram =
            free_vram > safety_buffer ? free_vram - safety_buffer : 0;

        const size_t metadata_guard = 16ULL * 1024ULL * 1024ULL;

        D.hot_budget =
            usable_vram > metadata_guard ? usable_vram - metadata_guard : 0;

        // R4.7 foreign-layer residency is an explicit carve made *before*
        // primary slot sizing. Default zero means simply enabling R4.7 can
        // never reduce the existing hot cache. Atlas-driven desktop profiles
        // may opt in with LLAMA_R47_REMOTE_FRACTION (recommended starting A/B: 0.15).
        D.remote_budget = 0;
        if (r47_remote_pair_eligible()) {
            const std::string rkey = "LLAMA_R47_REMOTE_FRACTION_" + std::to_string(di);
            const char * rf = getenv(rkey.c_str());
            if (!rf || !*rf) rf = getenv("LLAMA_R47_REMOTE_FRACTION");
            const double frac = rf && *rf ? std::max(0.0, std::min(0.50, atof(rf))) : 0.0;
            if (frac > 0.0 && D.hot_budget > 0) {
                D.remote_budget = (size_t)((double)D.hot_budget * frac);
                D.hot_budget -= D.remote_budget;
            }
        }

        // IMPORTANT: size expert residency from the actual hot budget, not
        // raw usable_vram, so every planner guard constrains S.
        const int afford = D.bytes_per_slot > 0
            ? (int) (D.hot_budget / D.bytes_per_slot)
            : 0;
        D.slots = manual_S ? std::min(g_S, afford) : std::min(afford, n_expert);
        D.slots = std::max(D.slots, 0);
        D.min_slots = D.slots;

        TIER_LOG("%s: device %zu %s: layers=%d tensors=%d free=%.2f/%.2f GiB user_reserve=%zu MiB runtime_reserve=%.2f GiB hot_budget=%.2f GiB remote_reserve=%.2f GiB slot=%.2f MiB afford=%d -> S=%d%s\n",
                __func__, di, ggml_backend_dev_name(D.dev), D.n_layers, D.n_tensors,
                (double) free_vram/(1024.0*1024.0*1024.0),
                (double) total_vram/(1024.0*1024.0*1024.0),
                reserve_mb,
                (double) runtime_reserve/(1024.0*1024.0*1024.0),
                (double) D.hot_budget/(1024.0*1024.0*1024.0),
                (double) D.remote_budget/(1024.0*1024.0*1024.0),
                (double) D.bytes_per_slot/(1024.0*1024.0),
                afford,
                D.slots,
                manual_S && D.slots < g_S ? " (clamped)" : "");
        if (hopper && !getenv("LLAMA_EXPERT_RUNTIME_RESERVE_MB")) {
            TIER_LOG("%s:   H200 HBM plan cold=%.2f GiB dg-transient=%.2f GiB dg-dense=%.2f GiB graph=%.2f GiB hard=%.2f GiB frag=%.2f GiB; expert cache consumes remainder\n",
                    __func__, cold_workspace/(double)gib, dg_transient/(double)gib, h200_dense_dg_bytes/(double)gib,
                    graph_workspace/(double)gib, hard_floor/(double)gib, fragmentation/(double)gib);
        } else if (generic_cuda_cold && !getenv("LLAMA_EXPERT_RUNTIME_RESERVE_MB")) {
            TIER_LOG("%s:   R4.5.0 generic CUDA cold plan tile=%d cold=%.2f MiB graph=%.2f MiB hard=%.2f MiB frag=%.2f MiB; expert cache consumes remainder\n",
                    __func__, generic_cold_tile, cold_workspace/(double)mib,
                    graph_workspace/(double)mib, hard_floor/(double)mib, fragmentation/(double)mib);
        }
        if (D.slots > 0 && D.n_tensors > 0) {
            active_devices++;
            max_layer_slots = std::max(max_layer_slots, D.slots);
        }
    }
    if (active_devices == 0) {
        TIER_LOG("%s: expert tiering disabled (no device can fit one complete per-layer expert slot)\n", __func__);
        return;
    }

    // ---------------------------------------------------------------------
    // Sidecar-driven variable per-layer hot residency.
    //
    // Uniform S is optimal only when every layer has the same routing entropy.
    // Real traces do not: some layers can cover >99% of routing with far fewer
    // experts while others remain 10-20% cold at the same S.  Allocate the
    // exact same per-device VRAM budget by marginal covered heat / byte.
    //
    // A sentinel slot is reserved for every non-full-resident layer so async
    // promotion always has a cold-path destination contract.  Manual S keeps
    // the old deterministic uniform behavior for debugging/A-B tests.
    // ---------------------------------------------------------------------
    bool have_seed_heat = false;
    for (const auto & h : heat) {
        if (!h.empty()) {
            have_seed_heat = true;
            break;
        }
    }

    if (!manual_S && g_layer_balance && have_seed_heat) {
        struct marginal_slot {
            double value_per_byte;
            int il;
            int rank;
        };
        struct marginal_less {
            bool operator()(const marginal_slot & a, const marginal_slot & b) const {
                return a.value_per_byte < b.value_per_byte;
            }
        };

        std::vector<std::vector<double>> ranked_heat(n_layer);
        // Generation-1 augments route heat with the actual miss penalty that
        // residency avoids. A hot expert only deserves scarce VRAM when the
        // destination GPU is materially faster than the AVX-512 cold path for
        // this layer's real tensor shapes. This makes mixed SM86/gfx1201
        // allocation a measured cost/byte problem instead of a pure hit-count.
        std::vector<double> layer_miss_penalty_us(n_layer, 1.0);
        if (g_gen1_lft && llama_kernel_atlas::enabled()) {
            for (int il = 0; il < n_layer; ++il) {
                const int di = layer_device[il];
                if (di < 0 || layer_slot_bytes[il] == 0) continue;
                const auto & lm = model.layers[il];
                const auto & D = g_device_tiers[(size_t)di];
                const double cpu_dec = gen1_layer_pipeline_us_raw(lm, n_expert, nullptr, llama_kernel_atlas::phase::decode, 1, true);
                const double gpu_dec = gen1_layer_pipeline_us_raw(lm, n_expert, D.dev, llama_kernel_atlas::phase::decode, 1, false);
                const double cpu_pre = gen1_layer_pipeline_us_raw(lm, n_expert, nullptr, llama_kernel_atlas::phase::prefill, 32, true);
                const double gpu_pre = gen1_layer_pipeline_us_raw(lm, n_expert, D.dev, llama_kernel_atlas::phase::prefill, 32, false);
                const double dec_save = std::max(0.0, cpu_dec - gpu_dec);
                const double pre_save = std::max(0.0, cpu_pre - gpu_pre);
                const double blended = g_decode_initial_fraction*dec_save + g_prefill_initial_fraction*pre_save;
                layer_miss_penalty_us[il] = std::max(0.001, blended);
            }
        }
        for (int il = 0; il < n_layer; ++il) {
            if (layer_slot_bytes[il] == 0) {
                continue;
            }
            std::vector<double> score(n_expert, 0.0);
            double total_heat = 0.0;
            if (il < (int) heat.size()) {
                for (const auto & p : heat[il]) {
                    if (p.second >= 0 && p.second < n_expert && p.first > 0) {
                        score[p.second] = std::max(score[p.second], (double) p.first);
                    }
                }
            }
            for (double v : score) {
                total_heat += v;
            }
            // A small prior prevents a historical sidecar from assigning zero
            // capacity to experts that simply were not observed in its corpus.
            const double prior = n_expert > 0
                ? g_layer_heat_prior * (total_heat / (double) n_expert)
                : 0.0;
            for (double & v : score) {
                v += prior;
            }
            std::sort(score.begin(), score.end(), std::greater<double>());
            ranked_heat[il] = std::move(score);
        }

        for (size_t di = 0; di < g_device_tiers.size(); ++di) {
            device_tier & D = g_device_tiers[di];
            if (D.hot_budget == 0 || D.n_layers <= 0) {
                continue;
            }

            size_t used = 0;
            std::vector<int> owned;
            owned.reserve(D.n_layers);
            for (int il = 0; il < n_layer; ++il) {
                if (layer_device[il] == (int) di && layer_slot_bytes[il] > 0) {
                    owned.push_back(il);
                }
            }

            const int floor_s = std::min(std::max(1, g_layer_min_slots), n_expert);

            // Reserve floor slots + one sentinel for each partial layer.
            bool floor_fits = true;
            for (int il : owned) {
                const int sentinel = floor_s < n_expert ? 1 : 0;
                const size_t cost = (size_t) (floor_s + sentinel) * layer_slot_bytes[il];
                if (cost > D.hot_budget - std::min(D.hot_budget, used)) {
                    floor_fits = false;
                    break;
                }
                layer_slots[il] = floor_s;
                used += cost;
            }

            if (!floor_fits) {
                // Extremely small VRAM budget: fall back to the old uniform S
                // rather than partially starving later layers.
                used = 0;
                for (int il : owned) {
                    layer_slots[il] = D.slots;
                }
                TIER_LOG("%s: device %zu %s: layer balancing floor does not fit; using uniform S=%d\n",
                        __func__, di, ggml_backend_dev_name(D.dev), D.slots);
                continue;
            }

            std::priority_queue<marginal_slot, std::vector<marginal_slot>, marginal_less> pq;
            for (int il : owned) {
                const int rank = layer_slots[il];
                if (rank < n_expert && rank < (int) ranked_heat[il].size()) {
                    pq.push({ ranked_heat[il][rank] * layer_miss_penalty_us[il] / (double) layer_slot_bytes[il], il, rank });
                }
            }

            while (!pq.empty()) {
                const marginal_slot m = pq.top();
                pq.pop();
                const int il = m.il;
                if (m.rank != layer_slots[il] || layer_slots[il] >= n_expert) {
                    continue;
                }
                const size_t cost = layer_slot_bytes[il];
                if (used + cost > D.hot_budget) {
                    // This candidate may be too expensive while a smaller one
                    // could still fit. Scan remaining heap entries instead of
                    // terminating allocation globally.
                    continue;
                }
                layer_slots[il]++;
                used += cost;
                const int next = layer_slots[il];
                if (next < n_expert && next < (int) ranked_heat[il].size()) {
                    pq.push({ ranked_heat[il][next] * layer_miss_penalty_us[il] / (double) layer_slot_bytes[il], il, next });
                }
            }

            int min_s = n_expert;
            int max_s = 0;
            int64_t sum_s = 0;
            for (int il : owned) {
                min_s = std::min(min_s, layer_slots[il]);
                max_s = std::max(max_s, layer_slots[il]);
                sum_s += layer_slots[il];
            }
            D.min_slots = owned.empty() ? 0 : min_s;
            D.slots = max_s;
            max_layer_slots = std::max(max_layer_slots, max_s);

            TIER_LOG("%s: device %zu %s: layer-balanced S=%d..%d mean=%.1f budget=%.2f GiB planned=%.2f GiB\n",
                    __func__, di, ggml_backend_dev_name(D.dev), D.min_slots, D.slots,
                    owned.empty() ? 0.0 : (double) sum_s/(double) owned.size(),
                    (double) D.hot_budget/(1ULL << 30), (double) used/(1ULL << 30));
            for (int il : owned) {
                TIER_LOG("%s:   layer %d -> device %zu S=%d slot=%.2f MiB miss-save=%.2f us/expert-hit\n",
                        __func__, il, di, layer_slots[il],
                        (double) layer_slot_bytes[il]/(1024.0*1024.0), layer_miss_penalty_us[il]);
            }
        }
    } else {
        // Preserve uniform behavior when there is no useful seed or the user
        // explicitly requested S.
        for (int il = 0; il < n_layer; ++il) {
            const int di = layer_device[il];
            if (di >= 0) {
                layer_slots[il] = g_device_tiers[di].slots;
            }
        }
    }

    // Keep g_S as the reporting/default ceiling.  Runtime repinning is already
    // per-layer and uses layer_tier::n_slots, so devices may safely have
    // different cache capacities.
    g_S = max_layer_slots;
    TIER_LOG("%s: page hints: %s; default VRAM reserve: %zu MiB (per-device LLAMA_EXPERT_VRAM_RESERVE_MB_<tier> overrides supported)\n",
            __func__, g_madvise ? "on" : "off", reserve_mb_default);

    // Stagers are created only after hot-store allocation succeeds. This keeps
    // staging host buffers / transfer backends from perturbing VRAM sizing and
    // guarantees every destination tensor already has its final buffer.

    ggml_backend_buffer_type_t buft_cpu = ggml_backend_cpu_buffer_type();
    struct ggml_init_params ip_cpu = {
        /*.mem_size   =*/ ggml_tensor_overhead()*4*n_tensors + 1024*1024,
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    g_ctx_cpu = ggml_init(ip_cpu);
    if (!g_ctx_cpu) {
        TIER_LOG("%s: CPU metadata context allocation failed\n", __func__);
        return;
    }

    for (device_tier & D : g_device_tiers) {
        if (D.slots <= 0 || D.n_tensors <= 0) {
            continue;
        }
        struct ggml_init_params ip_gpu = {
            // R4.6.0 may allocate w_hot + canonical LUT + route-position LUT.
            /*.mem_size   =*/ ggml_tensor_overhead()*3*D.n_tensors + 1024*1024,
            /*.mem_buffer =*/ NULL,
            /*.no_alloc   =*/ true,
        };
        D.ctx = ggml_init(ip_gpu);
        if (!D.ctx) {
            TIER_LOG("%s: metadata context allocation failed on %s; disabling that device\n",
                    __func__, ggml_backend_dev_name(D.dev));
            D.slots = 0;
        }
    }

    std::vector<int32_t> lut_host(n_expert);
    std::vector<int32_t> mask_host(n_expert);
    std::vector<char>    zeros;
    size_t total_bytes = 0;
    int64_t hits = 0, total = 0;


    // R4.2.2: authoritative residency must reserve the mandatory partial-bank
    // footprint BEFORE promoting any layer to FULL_RESIDENT. R4.2.1 did the
    // opposite: it greedily spent the cap on whole layers and only afterwards
    // tried to reserve one hot expert + one sentinel for every remaining layer.
    // On a nearly-full device that made startup fail on whichever partial layer
    // happened to be visited last even though a valid plan existed.
    //
    // Use device_tier::hot_budget directly. That is the actual post-context,
    // post-runtime-reserve budget computed above. The old layer-balanced plan is
    // useful only as an eligibility/heat prior; reconstructing capacity from its
    // rounded S values throws away headroom and couples strict residency to the
    // previous cache plan.
    g_r42_full_layer.assign((size_t)n_layer, 0);
    if (g_r42_strict) {
        const size_t nd = g_device_tiers.size();
        std::vector<size_t> cap(nd, 0), used(nd, 0), mandatory(nd, 0);
        const std::vector<int> orig = layer_slots;

        for (size_t di = 0; di < nd; ++di) {
            cap[di] = (size_t)((double)g_device_tiers[di].hot_budget * g_r42_gpu_pack_fraction);
        }

        // Establish a valid strict plan first. Every accelerator-owned layer that
        // is not FULL_RESIDENT needs S=1 plus the legacy zero-sentinel slot. The
        // selected partial representation was already made sentinel-safe above.
        for (int il = 0; il < n_layer; ++il) {
            const int di_i = layer_device[il];
            if (di_i < 0 || (size_t)di_i >= nd || orig[il] <= 0 || layer_slot_bytes[il] == 0) {
                layer_slots[il] = 0;
                continue;
            }
            const size_t di = (size_t)di_i;
            const size_t min_partial = (size_t)(1 + r460_route_sentinels) * layer_slot_bytes[il];
            mandatory[di] += min_partial;
            layer_slots[il] = 1;
        }

        for (size_t di = 0; di < nd; ++di) {
            if (mandatory[di] > cap[di]) {
                GGML_ABORT(
                    "R4.2.2: strict minimum partial stores do not fit device=%s "
                    "need=%.2f GiB cap=%.2f GiB hot_budget=%.2f GiB pack=%.3f",
                    ggml_backend_dev_name(g_device_tiers[di].dev),
                    (double)mandatory[di]/(1ULL<<30),
                    (double)cap[di]/(1ULL<<30),
                    (double)g_device_tiers[di].hot_budget/(1ULL<<30),
                    g_r42_gpu_pack_fraction);
            }
            used[di] = mandatory[di];
        }

        struct C {
            int il;
            int di;
            size_t full_cost;
            size_t partial_cost;
            size_t incremental_cost;
            double heat_sum;
            double score;
        };
        std::vector<C> cs;
        cs.reserve((size_t)n_layer);

        for (int il = 0; il < n_layer; ++il) {
            const int di_i = layer_device[il];
            if (di_i < 0 || (size_t)di_i >= nd || orig[il] <= 0 ||
                layer_slot_bytes[il] == 0 || layer_canonical_slot_bytes[il] == 0) continue;

            double heat_sum = 0.0;
            if (il < (int)heat.size()) {
                for (const auto & p : heat[il]) heat_sum += (double)std::max<int64_t>(0, p.first);
            }

            const size_t full_cost = (size_t)n_expert * layer_canonical_slot_bytes[il];
            const size_t partial_cost = (size_t)(1 + r460_route_sentinels) * layer_slot_bytes[il];
            const size_t incremental = full_cost > partial_cost ? full_cost - partial_cost : 0;

            // Primary objective is canonical bytes removed from host per extra
            // accelerator byte. Heat is a deterministic secondary preference so
            // hot layers win ties without sacrificing aggregate residency.
            const double relief_per_byte = incremental > 0
                ? (double)full_cost / (double)incremental
                : 1.0e30;
            const double heat_bias = heat_sum > 0.0 ? std::log1p(heat_sum) * 1.0e-6 : 0.0;
            cs.push_back({il, di_i, full_cost, partial_cost, incremental,
                          heat_sum, relief_per_byte + heat_bias});
        }

        std::stable_sort(cs.begin(), cs.end(), [](const C & a, const C & b) {
            if (a.di != b.di) return a.di < b.di;
            if (a.score != b.score) return a.score > b.score;
            if (a.incremental_cost != b.incremental_cost) return a.incremental_cost < b.incremental_cost;
            return a.il < b.il;
        });

        // Promotion replaces, rather than adds to, the mandatory partial bank.
        // Account for that replacement exactly. In particular, when native
        // FULL_RESIDENT storage is smaller than the converted partial+sentinel
        // baseline, promotion *reclaims* bytes instead of leaving phantom usage
        // that prevents the residual marginal planner from using real VRAM.
        for (const C & c : cs) {
            const size_t di = (size_t)c.di;
            if (used[di] < c.partial_cost) {
                GGML_ABORT("R4.3 strict planner accounting underflow on layer %d", c.il);
            }
            const size_t without_partial = used[di] - c.partial_cost;
            if (without_partial > cap[di] || c.full_cost > cap[di] - without_partial) continue;
            layer_slots[c.il] = n_expert;
            g_r42_full_layer[(size_t)c.il] = 1;
            used[di] = without_partial + c.full_cost;
        }

        // R4.3: spend all remaining expert-cache VRAM by marginal expected
        // latency saved per byte. FULL_RESIDENT promotion above remains the
        // aggregate-residency objective; residual capacity goes to the next
        // hottest expert on each partial layer weighted by the measured CPU/GPU
        // cold-miss penalty. There is no arbitrary dynamic-min stopping floor.
        struct strict_marginal {
            double value_per_byte;
            int il;
            int di;
            int rank;
        };
        struct strict_marginal_less {
            bool operator()(const strict_marginal & a, const strict_marginal & b) const {
                if (a.value_per_byte != b.value_per_byte) return a.value_per_byte < b.value_per_byte;
                if (a.di != b.di) return a.di > b.di;
                if (a.il != b.il) return a.il > b.il;
                return a.rank > b.rank;
            }
        };
        std::vector<std::vector<double>> strict_ranked_heat((size_t)n_layer);
        std::vector<double> strict_miss_penalty_us((size_t)n_layer, 1.0);
        for (const C & c : cs) {
            if (g_r42_full_layer[(size_t)c.il]) continue;
            std::vector<double> score((size_t)n_expert, 0.0);
            double sum = 0.0;
            if (c.il < (int)heat.size()) {
                for (const auto & p : heat[c.il]) {
                    if (p.second >= 0 && p.second < n_expert && p.first > 0) {
                        score[(size_t)p.second] = std::max(score[(size_t)p.second], (double)p.first);
                    }
                }
            }
            for (double v : score) sum += v;
            const double prior = n_expert > 0 ? g_layer_heat_prior * (sum/(double)n_expert) : 0.0;
            for (double & v : score) v += prior;
            std::sort(score.begin(), score.end(), std::greater<double>());
            strict_ranked_heat[(size_t)c.il] = std::move(score);

            if (g_gen1_lft && llama_kernel_atlas::enabled()) {
                const auto & lm = model.layers[c.il];
                const auto & D = g_device_tiers[(size_t)c.di];
                const double cpu_dec = gen1_layer_pipeline_us_raw(lm, n_expert, nullptr, llama_kernel_atlas::phase::decode, 1, true);
                const double gpu_dec = gen1_layer_pipeline_us_raw(lm, n_expert, D.dev, llama_kernel_atlas::phase::decode, 1, false);
                const double cpu_pre = gen1_layer_pipeline_us_raw(lm, n_expert, nullptr, llama_kernel_atlas::phase::prefill, 32, true);
                const double gpu_pre = gen1_layer_pipeline_us_raw(lm, n_expert, D.dev, llama_kernel_atlas::phase::prefill, 32, false);
                const double blended = g_decode_initial_fraction*std::max(0.0, cpu_dec-gpu_dec) +
                                       g_prefill_initial_fraction*std::max(0.0, cpu_pre-gpu_pre);
                strict_miss_penalty_us[(size_t)c.il] = std::max(0.001, blended);
            }
        }

        std::priority_queue<strict_marginal, std::vector<strict_marginal>, strict_marginal_less> strict_pq;
        auto push_next = [&](const C & c) {
            if (g_r42_full_layer[(size_t)c.il]) return;
            const int rank = layer_slots[c.il];
            if (rank <= 0 || rank >= n_expert - 1 || rank >= (int)strict_ranked_heat[(size_t)c.il].size()) return;
            const size_t bytes = layer_slot_bytes[c.il];
            if (!bytes) return;
            const double value = strict_ranked_heat[(size_t)c.il][(size_t)rank] *
                                 strict_miss_penalty_us[(size_t)c.il] / (double)bytes;
            strict_pq.push({value, c.il, c.di, rank});
        };
        for (const C & c : cs) push_next(c);
        while (!strict_pq.empty()) {
            const auto m = strict_pq.top();
            strict_pq.pop();
            if (g_r42_full_layer[(size_t)m.il] || layer_slots[m.il] != m.rank) continue;
            const size_t di = (size_t)m.di;
            const size_t cost = layer_slot_bytes[m.il];
            if (used[di] > cap[di] || cost > cap[di] - used[di]) continue;
            ++layer_slots[m.il];
            used[di] += cost;
            for (const C & c : cs) if (c.il == m.il) { push_next(c); break; }
        }

        // Strict planning supersedes the preliminary layer-balanced S values.
        // Recompute all reporting/stager metadata from the final topology.
        max_layer_slots = 0;
        for (size_t di = 0; di < nd; ++di) {
            int min_s = n_expert, max_s = 0;
            bool any = false;
            for (int il = 0; il < n_layer; ++il) {
                if (layer_device[il] != (int)di || layer_slots[il] <= 0) continue;
                any = true;
                min_s = std::min(min_s, layer_slots[il]);
                max_s = std::max(max_s, layer_slots[il]);
            }
            g_device_tiers[di].min_slots = any ? min_s : 0;
            g_device_tiers[di].slots = any ? max_s : 0;
            max_layer_slots = std::max(max_layer_slots, max_s);
        }
        g_S = max_layer_slots;

        int nf = 0;
        size_t canonical_gpu = 0, dynamic_gpu = 0;
        for (int il = 0; il < n_layer; ++il) {
            if (g_r42_full_layer[(size_t)il]) {
                ++nf;
                canonical_gpu += (size_t)n_expert * layer_canonical_slot_bytes[il];
            } else if (layer_slots[il] > 0) {
                dynamic_gpu += (size_t)(layer_slots[il] + r460_route_sentinels) * layer_slot_bytes[il];
            }
        }

        for (size_t di = 0; di < nd; ++di) {
            TIER_LOG("resident: R4.2.2 device=%s cap=%.2f GiB mandatory=%.2f GiB used=%.2f GiB slack=%.2f MiB\n",
                    ggml_backend_dev_name(g_device_tiers[di].dev),
                    (double)cap[di]/(1ULL<<30),
                    (double)mandatory[di]/(1ULL<<30),
                    (double)used[di]/(1ULL<<30),
                    (double)(cap[di] >= used[di] ? cap[di] - used[di] : 0)/(1ULL<<20));
        }
        TIER_LOG("resident: R4.2.2 GPU plan full_layers=%d canonical=%.2f GiB dynamic=%.2f GiB\n",
                nf, (double)canonical_gpu/(1ULL<<30), (double)dynamic_gpu/(1ULL<<30));
    }

    auto select_top = [&](int il, int S, bool count_coverage) {
        std::vector<int32_t> top;
        if (S <= 0) {
            return top;
        }
        // FULL_RESIDENT fast path: when all experts fit, use identity layout
        // (slot i = expert i). This must match the layout assumption in
        // build_mul_mat_id() where full_resident bypasses the LUT entirely.
        if (S >= n_expert) {
            top.resize(n_expert);
            for (int i = 0; i < n_expert; ++i) top[i] = i;
            return top;
        }
        if (il < (int) heat.size() && !heat[il].empty()) {
            auto h = heat[il];
            std::sort(h.begin(), h.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
            int64_t layer_total = 0;
            for (const auto & p : h) {
                layer_total += p.first;
            }
            const int target = std::min(S, n_expert);
            std::vector<uint8_t> selected((size_t) n_expert, 0);

            for (int i = 0; i < (int) h.size() && (int) top.size() < target; ++i) {
                const int32_t e = h[i].second;

                if (e < 0 || e >= n_expert || selected[(size_t) e]) {
                    continue;
                }

                top.push_back(e);
                selected[(size_t) e] = 1;

                if (count_coverage) {
                    hits += h[i].first;
                }
            }

            if (count_coverage) {
                total += layer_total;
            }

            // A sparse sidecar is a ranking hint, not a residency-count
            // override. LLAMA_EXPERT_S=N must materialize N experts whenever
            // the layer has at least N experts. Fill any unranked remainder
            // deterministically.
            for (int e = 0; e < n_expert && (int) top.size() < target; ++e) {
                if (!selected[(size_t) e]) {
                    top.push_back(e);
                    selected[(size_t) e] = 1;
                }
            }
        }

        // No heat at all: deterministic cold-start seed.
        if (top.empty()) {
            for (int i = 0; i < std::min(S, n_expert); ++i) {
                top.push_back(i);
            }
        }

        return top;
    };

    // Create each layer's hot tensors in the context belonging to that layer's
    // assigned GPU.  This is the key mixed CUDA/Vulkan placement rule.
    for (int il = 0; il < n_layer; ++il) {
        const int di = layer_device[il];
        if (di < 0 || g_device_tiers[di].slots <= 0 || !g_device_tiers[di].ctx) {
            continue;
        }
        device_tier & D = g_device_tiers[di];
        const int S = layer_slots[il];
        if (S <= 0) {
            continue;
        }
        const llama_layer & l = model.layers[il];
        const int r42_S = (g_r42_strict && (size_t)il < g_r42_full_layer.size() && g_r42_full_layer[il]) ? n_expert : S;
        const std::vector<int32_t> top = select_top(il, r42_S, true);

        if ((int) top.size() != std::min(S, n_expert)) {
            TIER_LOG("%s: BUG: layer %d requested S=%d but select_top returned %zu/%d experts\n",
                    __func__, il, S, top.size(), std::min(S, n_expert));
        }

        if (top.empty()) {
            continue;
        }

        for (ggml_tensor * w : {l.ffn_gate_exps, l.ffn_up_exps, l.ffn_down_exps, l.ffn_gate_up_exps}) {
            if (!w || !ggml_backend_buffer_is_host(w->buffer)) {
                continue;
            }
            if (w->ne[3] != 1 || (int) w->ne[2] != n_expert) {
                continue;
            }
            store s;
            const auto hot_it = planned_hot_types.find(w);
            const enum ggml_type partial_hot_type = hot_it != planned_hot_types.end() ? hot_it->second : w->type;
            const bool full_resident = (int) top.size() >= n_expert;
            const enum ggml_type effective_hot_type = full_resident ? w->type : partial_hot_type;
            const int hot_capacity = g_adapt ? S : (int) top.size();
            const int route_sentinels = full_resident ? 0 : r460_route_sentinels;
            const int alloc_slots = full_resident
                ? n_expert
                : hot_capacity + route_sentinels;
            s.hot_type = effective_hot_type;
            s.route_sentinels = std::max(1, route_sentinels);
            s.canonical_slice_bytes = ggml_nbytes(w) / (size_t)n_expert;
            s.hot_slice_bytes = hot_slice_bytes_for(w, effective_hot_type);
            s.hot_converted = effective_hot_type != w->type;
            s.w_hot = ggml_new_tensor_3d(D.ctx, effective_hot_type, w->ne[0], w->ne[1], alloc_slots);
            s.lut = ggml_new_tensor_2d(D.ctx, GGML_TYPE_I32, 1, n_expert);
            if (!full_resident && r460_route_sentinels > 1) {
                s.route_lut = ggml_new_tensor_3d(D.ctx, GGML_TYPE_I32, 1, n_expert, r460_route_sentinels);
            }
            s.mask = ggml_new_tensor_1d(g_ctx_cpu, GGML_TYPE_I32, n_expert);
            s.decode_mask = ggml_new_tensor_1d(g_ctx_cpu, GGML_TYPE_I32, n_expert);
            const char * diag_cpu_lut_env =
                getenv("LLAMA_EXPERT_DOWN_DIAG_CPU_LUT_LAYER");

            const char * diag_cpu_hot_env =
                getenv("LLAMA_EXPERT_DOWN_DIAG_CPU_HOT_LAYER");

            const bool diag_cpu_lut_alloc =
                diag_cpu_lut_env &&
                atoi(diag_cpu_lut_env) == il;

            const bool diag_cpu_hot_alloc =
                diag_cpu_hot_env &&
                atoi(diag_cpu_hot_env) == il;

            if ((diag_cpu_lut_alloc || diag_cpu_hot_alloc) &&
                w == l.ffn_down_exps) {

                g_diag_cpu_hot_mirror[w] =
                    ggml_new_tensor_3d(
                        g_ctx_cpu,
                        effective_hot_type,
                        w->ne[0],
                        w->ne[1],
                        alloc_slots);

                g_diag_cpu_lut_mirror[w] =
                    ggml_new_tensor_2d(
                        g_ctx_cpu,
                        GGML_TYPE_I32,
                        1,
                        n_expert);

                g_diag_compact_exec_mask[w] =
                    ggml_new_tensor_1d(
                        g_ctx_cpu,
                        GGML_TYPE_I32,
                        alloc_slots);
            }
            ggml_tensor * cpu_split_hot_mask =
                ggml_new_tensor_1d(
                    g_ctx_cpu,
                    GGML_TYPE_I32,
                    n_expert);

            g_cpu_split_hot_masks[w] =
                cpu_split_hot_mask;
            s.counts = ggml_new_tensor_1d(g_ctx_cpu, GGML_TYPE_I32, n_expert + 1);
            s.il = il;
            s.device_index = di;
            s.is_down = (w == l.ffn_down_exps);
            s.poolable = w->data && model.weights_discardable(w->data);
            s.discardable = g_madvise && s.poolable;
            s.ptrs = (g_pool_bytes > 0 || g_r42_strict) ? ggml_new_tensor_1d(g_ctx_cpu, GGML_TYPE_I64, n_expert) : nullptr;
            ggml_set_name(s.w_hot, (std::string(w->name) + ".hot").c_str());
            g_stores[w] = s;
            D.allocated_bytes += ggml_nbytes(s.w_hot) + ggml_nbytes(s.lut) + (s.route_lut ? ggml_nbytes(s.route_lut) : 0);
        }
    }

    // Allocate each accelerator context independently. A failure disables only
    // that device's tier; other GPUs remain usable.
    for (size_t di = 0; di < g_device_tiers.size(); ++di) {
        device_tier & D = g_device_tiers[di];
        if (D.slots <= 0 || !D.ctx) {
            continue;
        }
        D.buffer = ggml_backend_alloc_ctx_tensors_from_buft(D.ctx, ggml_backend_dev_buffer_type(D.dev));
        if (!D.buffer) {
            TIER_LOG("%s: hot-tier allocation failed on %s; disabling that device only\n",
                    __func__, ggml_backend_dev_name(D.dev));
            D.slots = 0;
            for (auto it = g_stores.begin(); it != g_stores.end();) {
                if (it->second.device_index == (int) di) {
                    it = g_stores.erase(it);
                } else {
                    ++it;
                }
            }
            continue;
        }
        ggml_backend_buffer_set_usage(D.buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        total_bytes += D.allocated_bytes;
    }

    ggml_backend_buffer_t buf_cpu = ggml_backend_alloc_ctx_tensors_from_buft(g_ctx_cpu, buft_cpu);
    if (!buf_cpu) {
        TIER_LOG("%s: CPU metadata allocation failed; disabling expert tiering\n", __func__);
        g_stores.clear();
        return;
    }
    ggml_backend_buffer_set_usage(buf_cpu, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    // Populate each per-device cache and build the existing per-layer runtime
    // structures. Dynamic repinning remains unchanged and operates on each
    // store's backend-local tensors.
    g_layers.resize(n_layer);
    for (int il = 0; il < n_layer; ++il) {
        const int di = layer_device[il];
        if (di < 0 || g_device_tiers[di].slots <= 0) {
            continue;
        }
        const int S = layer_slots[il];
        if (S <= 0) {
            continue;
        }
        const llama_layer & l = model.layers[il];
        const std::vector<int32_t> top = select_top(il, S, false);
        if (top.empty()) {
            continue;
        }

        std::fill(lut_host.begin(), lut_host.end(), (int32_t) top.size());
        std::fill(mask_host.begin(), mask_host.end(), 1);
        for (int s = 0; s < (int) top.size(); ++s) {
            lut_host[top[s]] = s;
            mask_host[top[s]] = 0;
        }

        for (ggml_tensor * w : {l.ffn_gate_exps, l.ffn_up_exps, l.ffn_down_exps, l.ffn_gate_up_exps}) {
            auto it = g_stores.find(w);
            if (it == g_stores.end()) {
                continue;
            }
            store & s = it->second;
            const size_t slice = ggml_nbytes(w) / n_expert;
            ggml_backend_tensor_set(s.lut, lut_host.data(), 0, n_expert*sizeof(int32_t));
            ggml_backend_tensor_set(s.mask, mask_host.data(), 0, n_expert*sizeof(int32_t));
            ggml_backend_tensor_set(s.decode_mask, mask_host.data(), 0, n_expert*sizeof(int32_t));

            auto diag_hot_it =
                g_diag_cpu_hot_mirror.find(w);

            auto diag_lut_it =
                g_diag_cpu_lut_mirror.find(w);

            if (diag_hot_it != g_diag_cpu_hot_mirror.end()) {
                GGML_ASSERT(
                    diag_lut_it !=
                    g_diag_cpu_lut_mirror.end());

                ggml_tensor * cpu_hot =
                    diag_hot_it->second;

                ggml_tensor * cpu_lut =
                    diag_lut_it->second;

                auto compact_mask_it =
                    g_diag_compact_exec_mask.find(w);

                GGML_ASSERT(
                    compact_mask_it !=
                    g_diag_compact_exec_mask.end());

                const size_t compact_slot_count =
                    (size_t) cpu_hot->ne[2];

                std::vector<int32_t>
                    compact_exec_mask(
                        compact_slot_count,
                        0);

                for (size_t compact_slot = 0;
                     compact_slot < top.size();
                     ++compact_slot) {
                    compact_exec_mask[compact_slot] = 1;
                }

                // Correctness isolation:
                //
                // Normally sentinel slot S is masked off. When this
                // diagnostic is enabled, execute the raw-zero sentinel
                // through MUL_MAT_ID_COLD as well.
                //
                // This distinguishes:
                //   ordinary MMID implementation bug
                // from
                //   synthetic-sentinel execution being poisonous.
                const char * compact_exec_sentinel_env =
                    getenv(
                        "LLAMA_EXPERT_DOWN_COMPACT_EXEC_SENTINEL_LAYER");

                const bool compact_exec_sentinel =
                    compact_exec_sentinel_env &&
                    atoi(compact_exec_sentinel_env) == il;

                if (compact_exec_sentinel) {
                    const size_t sentinel_slot =
                        top.size();

                    if (sentinel_slot >= compact_slot_count) {
                        GGML_ABORT(
                            "COMPACT_EXEC_SENTINEL layer=%d "
                            "sentinel=%zu total=%zu",
                            il,
                            sentinel_slot,
                            compact_slot_count);
                    }

                    compact_exec_mask[sentinel_slot] = 1;

                    fprintf(
                        stderr,
                        "expert tier: COMPACT_EXEC_SENTINEL "
                        "layer=%d sentinel=%zu total=%zu\n",
                        il,
                        sentinel_slot,
                        compact_slot_count);
                }

                ggml_backend_tensor_set(
                    compact_mask_it->second,
                    compact_exec_mask.data(),
                    0,
                    compact_slot_count*sizeof(int32_t));

                fprintf(
                    stderr,
                    "expert tier: COMPACT_EXEC_MASK_READY "
                    "layer=%d hot=%zu total=%zu sentinel=%zu\n",
                    il,
                    top.size(),
                    compact_slot_count,
                    top.size());


                ggml_backend_tensor_set(
                    cpu_lut,
                    lut_host.data(),
                    0,
                    n_expert*sizeof(int32_t));

                // Build the diagnostic mirror in the same hot representation
                // as the real store. Raw byte comparisons are meaningful only
                // when hot_type == canonical type.
                std::vector<uint8_t> diag_slice;
                std::vector<uint8_t> diag_zero_slice;
                GGML_ASSERT(r43_make_exact_zero_hot_slice(w, s.hot_type, diag_zero_slice));
                for (size_t diag_slot = 0; diag_slot < (size_t)cpu_hot->ne[2]; ++diag_slot) {
                    ggml_backend_tensor_set(cpu_hot, diag_zero_slice.data(),
                            diag_slot * s.hot_slice_bytes, s.hot_slice_bytes);
                }
                for (size_t diag_slot = 0; diag_slot < top.size(); ++diag_slot) {
                    const int diag_expert = top[diag_slot];
                    const void * src_ptr = (const char *)w->data + s.canonical_slice_bytes*(size_t)diag_expert;
                    GGML_ASSERT(convert_expert_slice(w, s.hot_type, src_ptr, diag_slice));
                    ggml_backend_tensor_set(cpu_hot, diag_slice.data(),
                            diag_slot * s.hot_slice_bytes, s.hot_slice_bytes);
                }

                fprintf(
                    stderr,
                    "expert tier: DOWN_DIAG_CPU_MIRROR_READY "
                    "layer=%d slots=%zu "
                    "slice=%zu hot_bytes=%zu\n",
                    il,
                    top.size(),
                    s.hot_slice_bytes,
                    ggml_nbytes(cpu_hot));
            }
            auto cpu_ref_mask_it =
                g_cpu_split_hot_masks.find(w);

            GGML_ASSERT(
                cpu_ref_mask_it !=
                g_cpu_split_hot_masks.end());

            std::vector<int32_t>
                cpu_ref_hot_mask_host((size_t) n_expert);

            for (int e = 0; e < n_expert; ++e) {
                cpu_ref_hot_mask_host[(size_t) e] =
                    mask_host[(size_t) e] ? 0 : 1;
            }

            ggml_backend_tensor_set(
                cpu_ref_mask_it->second,
                cpu_ref_hot_mask_host.data(),
                0,
                n_expert*sizeof(int32_t));
            if (s.ptrs) {
                for (int e = 0; e < n_expert; ++e) {
                    ((int64_t *) s.ptrs->data)[e] = (int64_t) (uintptr_t) ((const char *) w->data + slice*e);
                }
            }
            if (zeros.size() < slice) {
                zeros.assign(slice, 0);
            }
            if (s.w_hot && s.w_hot->buffer) {
                // Canonical storage and the device execution representation may
                // differ. Convert each expert independently; never reinterpret
                // quantized bytes as another ggml type.
                const bool full_resident = (int) top.size() >= n_expert;
                std::vector<uint8_t> hot_payload;
                if (!full_resident) {
                    if (!r43_make_exact_zero_hot_slice(w, s.hot_type, hot_payload)) {
                        GGML_ABORT("expert tier: cannot encode zero sentinel for %s as %s",
                                w->name, ggml_type_name(s.hot_type));
                    }
                    for (int r = 0; r < s.route_sentinels; ++r) {
                        ggml_backend_tensor_set(s.w_hot, hot_payload.data(),
                                s.hot_slice_bytes*((size_t)top.size() + (size_t)r), s.hot_slice_bytes);
                    }
                }
                for (int sl = 0; sl < (int) top.size(); ++sl) {
                    const void * src_ptr = w->data ? (const char *) w->data + s.canonical_slice_bytes*(size_t)top[sl] : nullptr;
                    if (!src_ptr || !convert_expert_slice(w, s.hot_type, src_ptr, hot_payload)) {
                        GGML_ABORT("expert tier: initial hot conversion failed for %s expert=%d %s->%s",
                                w->name, top[sl], ggml_type_name(w->type), ggml_type_name(s.hot_type));
                    }
                    ggml_backend_tensor_set(s.w_hot, hot_payload.data(),
                            s.hot_slice_bytes*(size_t)sl, s.hot_slice_bytes);
                    if (s.discardable && w->data) {
                        tier_madvise(src_ptr, s.canonical_slice_bytes, true);
                    }
                }
            }
        }

        layer_tier L;
        L.il = il;
        L.n_expert = n_expert;

        // FULL_RESIDENT fast path: when all experts are hot, use identity layout
        // (slot i = expert i), no sentinel, no cold path, no adaptation overhead.
        // This is the optimal path for Qwen3.6-35B-A3B with S=256 (N=256 experts).
        const bool all_experts_hot = (int) top.size() >= n_expert;
        L.full_resident = all_experts_hot;

        if (L.full_resident) {
            // Identity layout: slot i holds expert i
            L.sentinel = -1; // no sentinel needed
            L.n_slots = n_expert;
            L.slot_expert.resize(n_expert);
            L.dwell.assign(n_expert, 0);
            L.lut_host.resize(n_expert);
            for (int e = 0; e < n_expert; ++e) {
                L.slot_expert[e] = e;
                L.lut_host[e] = e; // identity mapping
            }
            // All experts are hot, mask is all zeros
            for (int e = 0; e < n_expert; ++e) {
                mask_host[e] = 0;
            }
        } else {
            L.sentinel = (int) top.size();
            L.n_slots = g_adapt ? S + 1 : (int) top.size() + 1;
            L.slot_expert.assign(L.n_slots, -1);
            L.dwell.assign(L.n_slots, 0);
            L.lut_host = lut_host;
        }

        L.score.assign(n_expert, 0.0f);
        L.cum.assign(n_expert, 0);
        L.jlens.assign(n_expert, 0.0f); // 0.0 = unknown; JLens will fill if available
        L.cum_prefill.assign(n_expert, 0);
        L.cum_decode.assign(n_expert, 0);
        L.prefill_seed.assign(n_expert, 0.0f);
        L.decode_seed.assign(n_expert, 0.0f);
        L.decode_recent.assign(n_expert, 0.0f);
        auto seed_phase = [&](const auto & src, std::vector<float> & dst) {
            if (il >= (int) src.size()) return;
            double mx = 0.0;
            for (const auto & p : src[il]) if (p.second >= 0 && p.second < n_expert) mx = std::max(mx, (double) std::max<int64_t>(0, p.first));
            if (mx <= 0.0) return;
            for (const auto & p : src[il]) if (p.second >= 0 && p.second < n_expert) dst[p.second] = (float) ((double) std::max<int64_t>(0, p.first) / mx);
        };
        seed_phase(heat_prefill, L.prefill_seed);
        seed_phase(heat_decode,  L.decode_seed);
        L.slot_state.assign(L.n_slots, 0); // all probationary initially
        if (il < (int) heat.size()) {
            double seed_max = 0.0;
            for (const auto & p : heat[il]) seed_max = std::max(seed_max, (double)std::max<int64_t>(0,p.first));
            for (const auto & p : heat[il]) {
                L.cum[p.second] = (uint64_t)std::max<int64_t>(0,p.first);
                L.score[p.second] = seed_max > 0.0
                        ? (float)((double)std::max<int64_t>(0,p.first)/seed_max)
                        : 0.0f;
            }
        }
        // correctness isolation:
        // Partial residency maps every cold expert through the LUT to
        // slot top.size(). That extra w_hot slot must therefore be zero.
        //
        // Do not use expert_tier_env_layer() here: init() occurs earlier
        // in this translation unit than that diagnostic helper.
        const char * zero_down_sentinel_env =
            getenv("LLAMA_EXPERT_ZERO_DOWN_SENTINEL_LAYER");

        const bool zero_down_sentinel =
            zero_down_sentinel_env &&
            atoi(zero_down_sentinel_env) == il;

        if (zero_down_sentinel) {
            auto izd = g_stores.find(l.ffn_down_exps);

            if (izd != g_stores.end()) {
                store & sd = izd->second;

                const size_t sentinel = (size_t) top.size();

                if (sd.w_hot &&
                    sentinel < (size_t) sd.w_hot->ne[2]) {

                    const size_t slice = sd.hot_slice_bytes;
                    const size_t offset = sentinel * slice;

                    std::vector<uint8_t> before(slice);
                    std::vector<uint8_t> encoded_zero;
                    std::vector<uint8_t> after(slice);
                    GGML_ASSERT(r43_make_exact_zero_hot_slice(l.ffn_down_exps, sd.hot_type, encoded_zero));
                    GGML_ASSERT(encoded_zero.size() == slice);

                    ggml_backend_tensor_get(
                        sd.w_hot,
                        before.data(),
                        offset,
                        slice);

                    size_t bad_before = 0;
                    for (size_t j = 0; j < slice; ++j) {
                        bad_before += before[j] != encoded_zero[j];
                    }

                    ggml_backend_tensor_set(
                        sd.w_hot,
                        encoded_zero.data(),
                        offset,
                        slice);

                    ggml_backend_tensor_get(
                        sd.w_hot,
                        after.data(),
                        offset,
                        slice);

                    size_t bad_after = 0;
                    for (size_t j = 0; j < slice; ++j) {
                        bad_after += after[j] != encoded_zero[j];
                    }

                    fprintf(
                        stderr,
                        "expert tier: ZERO_DOWN_SENTINEL "
                        "layer=%d slot=%zu slice=%zu type=%s "
                        "bad_before=%zu bad_after=%zu\n",
                        il,
                        sentinel,
                        slice,
                        ggml_type_name(sd.hot_type),
                        bad_before,
                        bad_after);

                    if (bad_after != 0) {
                        GGML_ABORT(
                            "ZERO_DOWN_SENTINEL verification failed: "
                            "layer=%d bad_after=%zu",
                            il,
                            bad_after);
                    }
                }
            }
        }

        // ---------------------------------------------------------
        // Correctness isolation:
        // verify layer-N down hot cache and LUT byte-for-byte.
        // ---------------------------------------------------------
        const char * verify_down_hot_env =
            getenv("LLAMA_EXPERT_VERIFY_DOWN_HOT_LAYER");

        const bool verify_down_hot =
            verify_down_hot_env &&
            atoi(verify_down_hot_env) == il;

        if (verify_down_hot) {
            ggml_tensor * vw = l.ffn_down_exps;

            auto vit = g_stores.find(vw);

            if (vit == g_stores.end()) {
                GGML_ABORT(
                    "HOTCACHE_VERIFY layer=%d down store missing",
                    il);
            }

            store & vs = vit->second;

            const size_t n_exp =
                (size_t) n_expert;

            const size_t calc_slice =
                ggml_nbytes(vw) / n_exp;

            const size_t src_stride =
                vw->nb[2];

            const size_t hot_stride =
                vs.w_hot->nb[2];

            fprintf(
                stderr,
                "expert tier: HOTCACHE_VERIFY_GEOMETRY "
                "layer=%d "
                "ne=[%lld,%lld,%lld,%lld] "
                "src_nb=[%zu,%zu,%zu,%zu] "
                "hot_ne=[%lld,%lld,%lld,%lld] "
                "hot_nb=[%zu,%zu,%zu,%zu] "
                "nbytes=%zu calc_slice=%zu "
                "src_stride=%zu hot_stride=%zu S=%zu\n",
                il,
                (long long) vw->ne[0],
                (long long) vw->ne[1],
                (long long) vw->ne[2],
                (long long) vw->ne[3],
                vw->nb[0],
                vw->nb[1],
                vw->nb[2],
                vw->nb[3],
                (long long) vs.w_hot->ne[0],
                (long long) vs.w_hot->ne[1],
                (long long) vs.w_hot->ne[2],
                (long long) vs.w_hot->ne[3],
                vs.w_hot->nb[0],
                vs.w_hot->nb[1],
                vs.w_hot->nb[2],
                vs.w_hot->nb[3],
                ggml_nbytes(vw),
                calc_slice,
                src_stride,
                hot_stride,
                top.size());

            // The existing loader assumes this when copying expert
            // slices. If false, that alone explains corrupted hot weights.
            if (src_stride != calc_slice) {
                fprintf(
                    stderr,
                    "expert tier: HOTCACHE_BAD_SOURCE_STRIDE "
                    "layer=%d src_stride=%zu calc_slice=%zu\n",
                    il,
                    src_stride,
                    calc_slice);
            }

            if (hot_stride != vs.hot_slice_bytes) {
                fprintf(
                    stderr,
                    "expert tier: HOTCACHE_BAD_DEST_STRIDE "
                    "layer=%d hot_stride=%zu expected_hot_slice=%zu\n",
                    il,
                    hot_stride,
                    vs.hot_slice_bytes);
            }

            if (src_stride < calc_slice ||
                hot_stride < vs.hot_slice_bytes) {
                GGML_ABORT(
                    "HOTCACHE_VERIFY impossible stride "
                    "layer=%d src=%zu hot=%zu slice=%zu",
                    il,
                    src_stride,
                    hot_stride,
                    calc_slice);
            }

            // -----------------------------------------------------
            // Read device LUT and CPU cold mask back.
            // -----------------------------------------------------
            std::vector<int32_t> vlut(n_exp);
            std::vector<int32_t> vmask(n_exp);

            ggml_backend_tensor_get(
                vs.lut,
                vlut.data(),
                0,
                n_exp*sizeof(int32_t));

            ggml_backend_tensor_get(
                vs.mask,
                vmask.data(),
                0,
                n_exp*sizeof(int32_t));

            const int32_t sentinel =
                (int32_t) top.size();

            std::vector<int32_t>
                expected_lut(n_exp, sentinel);

            std::vector<int32_t>
                expected_mask(n_exp, 1);

            for (size_t slot = 0;
                 slot < top.size();
                 ++slot) {

                const int e = top[slot];

                if (e < 0 || e >= n_expert) {
                    GGML_ABORT(
                        "HOTCACHE_VERIFY invalid top expert "
                        "layer=%d slot=%zu expert=%d",
                        il,
                        slot,
                        e);
                }

                expected_lut[(size_t) e] =
                    (int32_t) slot;

                expected_mask[(size_t) e] =
                    0;
            }

            size_t lut_bad = 0;
            size_t mask_bad = 0;

            for (size_t e = 0; e < n_exp; ++e) {
                if (vlut[e] != expected_lut[e]) {
                    if (lut_bad < 16) {
                        fprintf(
                            stderr,
                            "expert tier: HOTCACHE_LUT_MISMATCH "
                            "layer=%d expert=%zu got=%d expected=%d\n",
                            il,
                            e,
                            vlut[e],
                            expected_lut[e]);
                    }

                    ++lut_bad;
                }

                if (vmask[e] != expected_mask[e]) {
                    if (mask_bad < 16) {
                        fprintf(
                            stderr,
                            "expert tier: HOTCACHE_MASK_MISMATCH "
                            "layer=%d expert=%zu got=%d expected=%d\n",
                            il,
                            e,
                            vmask[e],
                            expected_mask[e]);
                    }

                    ++mask_bad;
                }
            }

            fprintf(
                stderr,
                "expert tier: HOTCACHE_LUT_RESULT "
                "layer=%d lut_bad=%zu mask_bad=%zu "
                "sentinel=%d\n",
                il,
                lut_bad,
                mask_bad,
                sentinel);

            // -----------------------------------------------------
            // Compare every resident down expert byte-for-byte.
            // -----------------------------------------------------
            std::vector<uint8_t>
                src_bytes(calc_slice);

            std::vector<uint8_t> hot_bytes(vs.hot_slice_bytes);
            std::vector<uint8_t> expected_hot;

            size_t bad_slots = 0;
            size_t total_bad_bytes = 0;

            for (size_t slot = 0;
                 slot < top.size();
                 ++slot) {

                const int expert =
                    top[slot];

                // Original expert source.
                //
                // Down weights are host-backed in this tiering path.
                // Use backend get anyway so the verification follows
                // backend semantics instead of assuming mmap layout.
                ggml_backend_tensor_get(
                    vw,
                    src_bytes.data(),
                    (size_t) expert * src_stride,
                    calc_slice);

                GGML_ASSERT(convert_expert_slice(vw, vs.hot_type, src_bytes.data(), expected_hot));
                GGML_ASSERT(expected_hot.size() == vs.hot_slice_bytes);

                // Compact device hot-cache slot in its execution encoding.
                ggml_backend_tensor_get(
                    vs.w_hot,
                    hot_bytes.data(),
                    slot * hot_stride,
                    vs.hot_slice_bytes);

                size_t bad = 0;
                size_t first = vs.hot_slice_bytes;
                for (size_t j = 0; j < vs.hot_slice_bytes; ++j) {
                    if (expected_hot[j] != hot_bytes[j]) {
                        if (first == vs.hot_slice_bytes) first = j;
                        ++bad;
                    }
                }

                if (bad != 0) {
                    ++bad_slots;
                    total_bad_bytes += bad;

                    fprintf(
                        stderr,
                        "expert tier: HOTCACHE_SLOT_MISMATCH "
                        "layer=%d slot=%zu expert=%d "
                        "bad_bytes=%zu first=%zu "
                        "src=%u hot=%u\n",
                        il,
                        slot,
                        expert,
                        bad,
                        first,
                        first < vs.hot_slice_bytes ?
                            (unsigned) expected_hot[first] : 0,
                        first < vs.hot_slice_bytes ?
                            (unsigned) hot_bytes[first] : 0);
                } else {
                    fprintf(
                        stderr,
                        "expert tier: HOTCACHE_SLOT_OK "
                        "layer=%d slot=%zu expert=%d bytes=%zu\n",
                        il,
                        slot,
                        expert,
                        vs.hot_slice_bytes);
                }
            }

            fprintf(
                stderr,
                "expert tier: HOTCACHE_VERIFY_RESULT "
                "layer=%d S=%zu "
                "bad_slots=%zu bad_bytes=%zu "
                "lut_bad=%zu mask_bad=%zu\n",
                il,
                top.size(),
                bad_slots,
                total_bad_bytes,
                lut_bad,
                mask_bad);
        }

        for (int s = 0; s < (int) top.size(); ++s) {
            L.slot_expert[s] = top[s];
        }
        L.gate_src = l.ffn_gate_exps;
        L.up_src   = l.ffn_up_exps;
        L.down_src = l.ffn_down_exps;
        for (ggml_tensor * w : {l.ffn_gate_exps, l.ffn_up_exps, l.ffn_down_exps, l.ffn_gate_up_exps}) {
            auto it = g_stores.find(w);
            if (it == g_stores.end()) {
                continue;
            }
            memset(it->second.counts->data, 0, (n_expert + 1)*sizeof(int32_t));
            L.ws.push_back({w, &it->second});
            if (it->second.is_down) {
                L.sd = &it->second;
            }
        }
        if (!L.ws.empty()) {
            L.device_index = L.ws.front().second->device_index;
            for (const auto & kv : L.ws) {
                if (kv.first && kv.second && L.n_expert > 0) {
                    L.canonical_expert_bytes += kv.second->canonical_slice_bytes;
                    L.expert_bytes += kv.second->hot_slice_bytes;
                }
            }
            for (auto & kv : L.ws) {
                r460_refresh_route_lut(*kv.second, L);
            }
            g_layers[il] = std::move(L);
        }
    }

    // R4.7 static foreign-layer stores are planned only after the primary hot
    // sets and decode priors are known, but before any source pages may be
    // discarded/materialized into their final strict host authority.
    r47_init_remote_layers(model);

    // Create one backend-neutral destination-bound stager per physical device
    // after hot-store buffers exist, then attach each layer by its store's
    // device tier. Two host slots per GPU provide a bounded double buffer.
    g_device_stagers.assign(g_device_tiers.size(), nullptr);
    if (g_adapt && g_async_promote) {
        for (size_t di = 0; di < g_device_tiers.size(); ++di) {
            device_tier & D = g_device_tiers[di];
            if (D.slots <= 0 || D.n_tensors <= 0 || !D.dev || !D.buffer) {
                continue;
            }
            const int stage_slots = [] {
                if (const char * e = getenv("LLAMA_EXPERT_STAGE_SLOTS")) return std::max(2, std::min(8, atoi(e)));
                return 3;
            }();
            const size_t stage_bytes = D.stage_bytes_per_slot ? D.stage_bytes_per_slot : D.bytes_per_slot;
            g_device_stagers[di] = create_stager_for_device(D.dev, stage_bytes, stage_slots);
            TIER_LOG("%s: device %zu %s: destination-bound async promotion %s (stage %.2f MiB x%d; residency-slot %.2f MiB)\n",
                    __func__, di, ggml_backend_dev_name(D.dev),
                    g_device_stagers[di] ? "enabled" : "unavailable; synchronous fallback",
                    (double) stage_bytes/(1024.0*1024.0), stage_slots, (double) D.bytes_per_slot/(1024.0*1024.0));
        }
        for (auto & L : g_layers) {
            if (L.ws.empty()) {
                continue;
            }
            const int di = L.ws.front().second->device_index;
            if (di >= 0 && di < (int) g_device_stagers.size()) {
                L.stager = g_device_stagers[(size_t) di];
            }
        }
        atexit(cleanup_stagers);
    } else {
        TIER_LOG("%s: destination-bound async promotion %s\n", __func__,
                g_adapt ? "disabled by LLAMA_EXPERT_ASYNC_PROMOTE=0" : "not needed (ADAPT=0)");
    }

    // RAM pool: one block per layer; slot = one expert across all its tensors
    if (g_pool_bytes > 0) {
        int n_pool_layers = 0;
        for (auto & L : g_layers) {
            if (L.sd && L.sd->poolable) {
                n_pool_layers++;
            }
        }
        const bool want_mapped_pool =
                h200_engine_enabled() && getenv("LLAMA_H200_MAPPED_MEDIUM") &&
                atoi(getenv("LLAMA_H200_MAPPED_MEDIUM")) != 0;
        const double mapped_pool_gb = [] {
            if (const char * e = getenv("LLAMA_H200_MAPPED_POOL_GB")) {
                return std::max(0.0, atof(e));
            }
            return 7.5;
        }();
        const size_t mapped_total_budget =
                (size_t) (mapped_pool_gb * 1073741824.0);
        const size_t mapped_per_layer_budget =
                n_pool_layers > 0 ? mapped_total_budget/(size_t)n_pool_layers : 0;
        size_t mapped_total_registered = 0;

        for (auto & L : g_layers) {
            if (!L.sd || !L.sd->poolable || n_pool_layers == 0) {
                continue;
            }
            size_t slot = 0;
            for (auto & kv : L.ws) {
                kv.second->pool_off = slot;
                slot += pool_align(ggml_nbytes(kv.first)/L.n_expert);
            }
            L.pool_slot_bytes = slot;
            const size_t per_layer = g_pool_bytes/(size_t) n_pool_layers;
            L.n_pool_slots = slot > 0 ? (int) (per_layer/slot) : 0;
            if (L.n_pool_slots <= 0) {
                continue;
            }
            const size_t bytes = (size_t) L.n_pool_slots*slot;
            // Phase 9: NUMA-local allocation for pool memory
            const int numa_node = tier_get_layer_numa_node(L.il, n_layer);
            L.pool = (char *) tier_numa_alloc(POOL_ALIGN, bytes, numa_node);
            if (!L.pool) {
                TIER_LOG("%s: pool alloc failed for layer %d (%zu MiB)\n", __func__, L.il, bytes >> 20);
                L.n_pool_slots = 0;
                continue;
            }
            g_pool_alloc += bytes;
            if (want_mapped_pool && !L.ws.empty() && mapped_per_layer_budget >= slot) {
                const int di = L.ws.front().second->device_index;
                if (di >= 0 && di < (int) g_device_tiers.size() &&
                        tier_resolve_h200_hooks(g_device_tiers[(size_t)di].dev) &&
                        g_fn_h200_host_map) {
                    const size_t mapped_slots = std::min<size_t>(
                            (size_t)L.n_pool_slots, mapped_per_layer_budget/slot);
                    const size_t map_bytes = mapped_slots*slot;
                    if (map_bytes > 0 &&
                            mapped_total_registered + map_bytes <= mapped_total_budget) {
                        void * dbase = nullptr;
                        if (g_fn_h200_host_map(L.pool, map_bytes, &dbase) && dbase) {
                            L.mapped_pool_registered = true;
                            L.mapped_pool_device_base = (uint64_t) (uintptr_t) dbase;
                            L.mapped_pool_bytes = map_bytes;
                            L.mapped_gate_device.assign(L.n_expert, 0);
                            L.mapped_up_device.assign(L.n_expert, 0);
                            L.mapped_down_device.assign(L.n_expert, 0);
                            mapped_total_registered += map_bytes;
                            TIER_LOG("%s: R39_MAPPED_PREFIX layer %d slots=%zu/%d mapped=%.2f MiB pool=%.2f MiB cumulative=%.2f GiB device_alias=%p\n",
                                    __func__, L.il, mapped_slots, L.n_pool_slots,
                                    map_bytes/1048576.0, bytes/1048576.0,
                                    mapped_total_registered/1073741824.0, dbase);
                        } else {
                            TIER_LOG("%s: layer %d mapped-prefix registration unavailable (%.2f MiB); retaining copy-to-HBM path\n",
                                    __func__, L.il, map_bytes/1048576.0);
                        }
                    }
                }
            }
            L.pool_slot_expert.assign(L.n_pool_slots, -1);
            L.pool_dwell.assign(L.n_pool_slots, 0);
            L.pool_slot_state.reset(new std::atomic<int32_t>[L.n_pool_slots]);
            for (int k = 0; k < L.n_pool_slots; k++) {
                L.pool_slot_state[k].store(0, std::memory_order_relaxed);
            }
            L.pool_lut.reset(new std::atomic<int32_t>[L.n_expert]);
            for (int e = 0; e < L.n_expert; e++) {
                L.pool_lut[e].store(-1, std::memory_order_relaxed);
            }
            if (!heat.empty()) {
                // seed: hottest cold experts by score
                std::vector<int32_t> cold;
                for (int e = 0; e < L.n_expert; e++) {
                    if (L.lut_host[e] == L.sentinel) {
                        cold.push_back(e);
                    }
                }
                std::sort(cold.begin(), cold.end(), [&](int32_t a, int32_t b) {
                    const float da = a < (int)L.decode_seed.size() ? L.decode_seed[a] : 0.0f;
                    const float db = b < (int)L.decode_seed.size() ? L.decode_seed[b] : 0.0f;
                    const float sa = L.score[a] +
                            (L.mapped_pool_registered ? 4.0f*da : 0.0f);
                    const float sb = L.score[b] +
                            (L.mapped_pool_registered ? 4.0f*db : 0.0f);
                    return sa != sb ? sa > sb : a < b;
                });
                for (int k = 0; k < L.n_pool_slots && k < (int) cold.size(); k++) {
                    pool_fill(L, k, cold[k]);
                }
            }
        }
        TIER_LOG("%s: expert pool: %.2f GiB over %d layers\n",
                __func__, (double) g_pool_alloc/(double) (1 << 30), n_pool_layers);
        atexit(cleanup_mapped_pools);
    }

    // pread staging ring (LLAMA_EXPERT_PREAD): bounded, page-aligned, owned
    // by the cold path; sized to hold one token's routed experts of the
    // widest layer. requires the ptrs path (LLAMA_EXPERT_RAMPOOL > 0).
    if (want_pread && !g_pread_disabled) {
        if (g_pool_bytes == 0) {
            TIER_LOG("%s: pread ring disabled (needs LLAMA_EXPERT_RAMPOOL > 0)\n", __func__);
        } else {
            g_stage_fail_test = [] {
                const char * e = getenv("LLAMA_EXPERT_PREAD_FAIL");
                return e && atoi(e) != 0;
            }();
            size_t max_slot = 0;
            for (auto & L : g_layers) {
                if (L.sd && L.sd->poolable && L.pool_slot_bytes > 0) {
                    max_slot = std::max(max_slot, L.pool_slot_bytes);
                }
            }
            const size_t page = 4096;
            g_stage_stride = max_slot > 0 ? (max_slot + page - 1) & ~(page - 1) : 0;
            size_t ring_bytes = (size_t) model.hparams.n_expert_used()*g_stage_stride;
            if (const char * e = getenv("LLAMA_EXPERT_PREAD_RING_MB")) {
                ring_bytes = (size_t) (atof(e)*1048576.0);
            }
            g_stage_n = g_stage_stride > 0 ? (int) std::max((size_t) 1, ring_bytes/g_stage_stride) : 0;
            // single-file guard: every poolable tensor must lie in the first
            // file mapping; sharded models disable the ring
            const char * mbase = (const char *) model.mmap_base();
            const size_t msize = model.mmap_size();
            if (g_stage_n > 0 && (!mbase || msize == 0)) {
                g_stage_n = 0;
            }
            for (const auto & L : g_layers) {
                if (g_stage_n == 0) {
                    break;
                }
                if (!L.sd || !L.sd->poolable || L.pool_slot_bytes == 0) {
                    continue;
                }
                for (const auto & kv : L.ws) {
                    const char * d = (const char *) kv.first->data;
                    if (d < mbase || (size_t) (d - mbase) + ggml_nbytes(kv.first) > msize) {
                        g_stage_n = 0;
                        TIER_LOG("%s: pread ring disabled (tensor outside first file mapping - sharded?)\n", __func__);
                        break;
                    }
                }
            }
            if (g_stage_n > 0) {
#if defined(_WIN32)
                g_stage_base = (char *) _aligned_malloc((size_t) g_stage_n*g_stage_stride, page);
#else
                void * p = nullptr;
                if (posix_memalign(&p, page, (size_t) g_stage_n*g_stage_stride) != 0) {
                    p = nullptr;
                }
                g_stage_base = (char *) p;
#endif
                if (!g_stage_base) {
                    TIER_LOG("%s: pread ring alloc failed (%d x %.2f MiB)\n", __func__,
                            g_stage_n, (double) g_stage_stride/(1024.0*1024.0));
                    g_stage_n = 0;
                } else {
                    g_stage_word.reset(new std::atomic<uint64_t>[g_stage_n]);
                    for (int k = 0; k < g_stage_n; k++) {
                        g_stage_word[k].store(0, std::memory_order_relaxed);
                    }
                    g_stage_mmap = mbase;
                    for (auto & L : g_layers) {
                        if (!L.sd || !L.sd->poolable || L.pool_slot_bytes == 0) {
                            continue;
                        }
                        for (auto & kv : L.ws) {
                            store & st = *kv.second;
                            if (!st.ptrs || !st.ptrs->data) {
                                continue;
                            }
                            g_stage_ix[st.ptrs->data] = stage_ctx{ L.il, (int64_t) st.pool_off,
                                    (const char *) kv.first->data, (int64_t) (ggml_nbytes(kv.first)/L.n_expert) };
                        }
                    }
                    tier_resolve_moe_hooks();
                    MOE_FETCH_HOOK(stage_fetch);
                    TIER_LOG("%s: pread ring: %d slots x %.2f MiB%s\n", __func__,
                            g_stage_n, (double) g_stage_stride/(1024.0*1024.0),
                            g_stage_fail_test ? " (FAIL-TEST)" : "");
                }
            }
        }
    }

    // spec pool (LLAMA_EXPERT_PREFETCH_GB): worker-only, probe-served; slots
    // reuse the pool-A layout (pool_slot_bytes, per-store pool_off)
    if (g_predict && g_poolB_bytes > 0) {
        int n_pool_layers = 0;
        for (auto & L : g_layers) {
            if (L.sd && L.sd->poolable) {
                n_pool_layers++;
            }
        }
        for (auto & L : g_layers) {
            if (!L.sd || !L.sd->poolable || n_pool_layers == 0) {
                continue;
            }
            const size_t per_layer = g_poolB_bytes/(size_t) n_pool_layers;
            L.n_slotsB = L.pool_slot_bytes > 0 ? (int) (per_layer/L.pool_slot_bytes) : 0;
            if (L.n_slotsB <= 0) {
                continue;
            }
            const size_t bytes = (size_t) L.n_slotsB*L.pool_slot_bytes;
            // Phase 9: NUMA-local allocation for spec pool memory
            const int numa_node = tier_get_layer_numa_node(L.il, n_layer);
            L.poolB = (char *) tier_numa_alloc(POOL_ALIGN, bytes, numa_node);
            if (!L.poolB) {
                TIER_LOG("%s: spec pool alloc failed for layer %d (%zu MiB)\n", __func__, L.il, bytes >> 20);
                L.n_slotsB = 0;
                continue;
            }
            g_poolB_alloc += bytes;
            L.ownersB.assign(L.n_slotsB, -1);
            L.stateB.reset(new std::atomic<int32_t>[L.n_slotsB]);
            for (int k = 0; k < L.n_slotsB; k++) {
                L.stateB[k].store(0, std::memory_order_relaxed);
            }
            L.lutB.reset(new std::atomic<int32_t>[L.n_expert]);
            for (int e = 0; e < L.n_expert; e++) {
                L.lutB[e].store(-1, std::memory_order_relaxed);
            }
            L.lastB.reset(new std::atomic<int64_t>[L.n_slotsB]);
            for (int k = 0; k < L.n_slotsB; k++) {
                L.lastB[k].store(0, std::memory_order_relaxed);
            }
        }
        TIER_LOG("%s: spec pool: %.2f GiB over %d layers (%d threads)\n",
                __func__, (double) g_poolB_alloc/(double) (1 << 30), n_pool_layers, g_n_workers);
    }
    TIER_LOG("%s: expert tiering on: %zu device(s), up to %d hot experts/layer, %zu tensors, %.2f GiB pinned, seed coverage %.1f%%\n",
            __func__, g_device_tiers.size(), g_S, g_stores.size(),
            (double) total_bytes/(1ULL << 30), total > 0 ? 100.0*hits/total : 0.0);
    for (size_t di = 0; di < g_device_tiers.size(); ++di) {
        const device_tier & D = g_device_tiers[di];
        if (D.slots > 0 && D.buffer) {
            TIER_LOG("%s:   device %zu %s: S=%d..%d, layers=%d, hot allocation=%.2f GiB\n",
                    __func__, di, ggml_backend_dev_name(D.dev), D.min_slots, D.slots, D.n_layers,
                    (double) D.allocated_bytes/(1ULL << 30));
        }
    }

    // Registration happens only after context/KV allocation and after the HBM
    // residency/medium tiers have been materialized. Graph topology was already
    // fixed earlier by H200_MOE_ROUTED(layer_id).
    tier_register_h200_runtime(model);


    if (g_r42_strict) {
        r446_capture_model_source_ranges(model);
        size_t host_expert_bytes = 0, gpu_expert_bytes = 0;
        int rebound_tensors = 0;

        for (int il = 0; il < n_layer; ++il) {
            const bool gpu_full = (size_t)il < g_r42_full_layer.size() && g_r42_full_layer[(size_t)il];
            const llama_layer & l = model.layers[il];
            for (ggml_tensor * w : { l.ffn_gate_exps, l.ffn_up_exps, l.ffn_down_exps, l.ffn_gate_up_exps }) {
                if (!w || !w->data || w->ne[3] != 1 || (int)w->ne[2] != n_expert) continue;
                auto it = g_stores.find(w);
                if (it == g_stores.end()) {
                    // R4.8: S=0 means "no accelerator hot representation", not
                    // "no canonical ownership".  CPU-MoE layers still need an
                    // owned, locked authority after GGUF quarantine.
                    if (gpu_full) {
                        GGML_ABORT("R4.8 strict: FULL_RESIDENT layer %d has no tier store for %s", il, w->name);
                    }
                    if (w->buffer && ggml_backend_buffer_is_host(w->buffer)) {
                        r441_materialize_owned_host_tensor(model, w, nullptr);
                        host_expert_bytes += ggml_nbytes(w);
                        continue;
                    }
                    // A tensor loaded natively into a device buffer outside the
                    // expert tier is already canonical and does not need a hot
                    // store.  It must, however, be detached from the captured
                    // model-file source.
                    if (r48_model_source_overlaps(w->data, ggml_nbytes(w))) {
                        GGML_ABORT("R4.8 strict: device-native tensor %s still overlaps captured model source", w->name);
                    }
                    gpu_expert_bytes += ggml_nbytes(w);
                    continue;
                }
                store & st = it->second;

                if (gpu_full) {
                    gpu_expert_bytes += r43_rebind_full_resident_tensor(model, w, st);
                    ++rebound_tensors;
                    continue;
                }

                if (!r43_live_host_backing(model, w)) {
                    GGML_ABORT("R4.8 strict: partial tensor %s has no CPU-live backing", w->name);
                }
                if (!st.ptrs || !st.ptrs->data) GGML_ABORT("R4.8 strict: no pointer table for %s", w->name);
                const size_t slice = ggml_nbytes(w) / (size_t)n_expert;
                r441_materialize_owned_host_tensor(model, w, &st);

                if (!st.canonical_host_buffer ||
                    !st.canonical_host_base ||
                    st.canonical_host_bytes < ggml_nbytes(w)) {
                    GGML_ABORT(
                        "R4.4.1 strict: partial store %s has no valid owned "
                        "canonical host backing",
                        w->name);
                }

                if (slice != st.canonical_slice_bytes) {
                    GGML_ABORT(
                        "R4.4.1 strict: canonical slice disagreement for %s "
                        "materialize=%zu store=%zu",
                        w->name, slice, st.canonical_slice_bytes);
                }

                int64_t * pt = (int64_t *)st.ptrs->data;
                for (int e = 0; e < n_expert; ++e) {
                    pt[e] = (int64_t)(uintptr_t)(
                        (uint8_t *)st.canonical_host_base +
                        (size_t)e * st.canonical_slice_bytes);
                }

                st.poolable = false;
                st.discardable = false;
                host_expert_bytes += ggml_nbytes(w);
            }
        }

        g_r43_rebound_tensors = rebound_tensors;
        g_r43_host_expert_bytes = host_expert_bytes;
        g_r43_gpu_expert_bytes = gpu_expert_bytes;

        TIER_LOG("resident: R4.3 FULL_RESIDENT canonical aliases rebound=%d tensors %.2f GiB; original model tensor identities now point at GPU authority\n",
                rebound_tensors, (double)gpu_expert_bytes/(1ULL<<30));

        // Pin every model-mmap/host tensor that remains CPU-live after the full
        // GPU aliases above have been rebound. Dead FULL_RESIDENT GGUF sources
        // are not part of this set and may stay evicted.
        g_r43_host_locked_bytes = r421_lock_host_weights(model);
        g_r43_model_materialized = true;

        TIER_LOG("resident: R4.3 model backing materialized host_experts=%.2f GiB gpu_experts=%.2f GiB host_locked=%.2f GiB; READY deferred until post-tier scheduler reserve + completed PP/TG execution evidence + runtime-file lock\n",
                (double)host_expert_bytes/(1ULL<<30), (double)gpu_expert_bytes/(1ULL<<30),
                (double)g_r43_host_locked_bytes/(1ULL<<30));
    }

    // R4.7 execution representations are compiled only after strict canonical
    // host authority is complete, and are immutable before READY.
    r47_init_cpu_fast_packs(model);

    pred_init(model);

    if (g_r42_strict && g_r43_model_materialized) {
        r446_quarantine_dead_model_source(model);
    }

    if (g_sidecar_migration_pending) {
        TIER_LOG("%s: R40_SIDECAR_V3 committing migrated sidecar immediately\n", __func__);
        save_sidecar();
    }

    TIER_LOG("%s: R41_POOL_RUNTIME_RESET startup_pool_fills=%llu startup_fetch_ms=%.2f "
             "runtime_fill_budget=%.2f MiB\n",
            __func__,
            (unsigned long long)g_pool_fills,
            (double)g_fetch_us/1000.0,
            (double)g_pool_fill_budget_per_update/1048576.0);
    g_fetch_us = 0;
    g_pool_fills = 0;
    g_pool_evictions = 0;
    g_pool_hits = 0;
    g_pool_cold = 0;
}

bool needs_post_init_sched_reserve() {
    return g_r42_strict && g_r43_model_materialized && !g_stores.empty();
}

bool runtime_residency_needs_execution_evidence() {
    return g_r42_strict && g_r43_model_materialized && !g_r43_runtime_finalized.load(std::memory_order_acquire);
}

void note_completed_eval(const llama_model & model, int32_t n_tokens) {
    if (!runtime_residency_needs_execution_evidence() || n_tokens <= 0) return;
    static const int32_t pp_min_tokens = [] {
        const char * e = getenv("LLAMA_RESIDENT_READY_PP_MIN_TOKENS");
        return (int32_t) std::max(2, e && *e ? atoi(e) : 256);
    }();
    if (n_tokens >= pp_min_tokens) g_r43_seen_pp.store(true, std::memory_order_release);
    if (n_tokens == 1)             g_r43_seen_tg.store(true, std::memory_order_release);
    if (!g_r43_seen_pp.load(std::memory_order_acquire) || !g_r43_seen_tg.load(std::memory_order_acquire)) {
        TIER_LOG("resident: R4.3 execution evidence PP=%d TG=%d batch_tokens=%d pp_min=%d; READY still deferred\n",
                g_r43_seen_pp.load() ? 1 : 0, g_r43_seen_tg.load() ? 1 : 0, n_tokens, pp_min_tokens);
        return;
    }

    // Multiple contexts must not race the final mmap/lock/audit transaction.
    std::lock_guard<std::mutex> guard(g_r43_finalize_mu);
    if (g_r43_runtime_finalized.load(std::memory_order_acquire)) return;

    // Caller synchronizes the scheduler before reporting completion. At this
    // point both real execution regimes have run against the final topology, so
    // lazy backend DSOs/cache files needed by PP or TG have had an opportunity
    // to map. Seal those regular-file mappings and audit the complete invariant.
    r446_freeze_cuda_graphs();
    g_r43_runtime_locked_bytes = r43_lock_runtime_files(model);
    r43_audit_model_backing(model);
    r446_audit_source_quarantine(model);
    for (const r42_range & r : g_r43_runtime_lock_ranges) {
        if (!r423_range_resident((void *)r.lo, (size_t)(r.hi-r.lo))) {
            GGML_ABORT("R4.3 READY audit: runtime mapping contains a nonresident page");
        }
    }

    g_r43_runtime_finalized.store(true, std::memory_order_release);
    TIER_LOG("resident: materialized R4.3 host_experts=%.2f GiB gpu_experts=%.2f GiB host_locked=%.2f GiB runtime_file_locked=%.2f GiB avail=%.2f GiB VmLck=%.2f GiB pid=%d\n",
            (double)g_r43_host_expert_bytes/(1ULL<<30),
            (double)g_r43_gpu_expert_bytes/(1ULL<<30),
            (double)g_r43_host_locked_bytes/(1ULL<<30),
            (double)g_r43_runtime_locked_bytes/(1ULL<<30),
            (double)r42_mem_available()/(1ULL<<30),
            (double)r423_vmlck_bytes()/(1ULL<<30), (int)getpid());
    TIER_LOG("resident: READY R4.5.0 strict invariant established: PP+TG executed and synchronized, CPU-live model mappings are mlocked, FULL_RESIDENT tensors use canonical GPU storage, scheduler reserve matches final topology, runtime regular-file mappings are resident, and generic CUDA staged-cold workspace is budgeted before packing\n");
}


// -----------------------------------------------------------------------------
// Expert-tier correctness isolation controls.
//
// LLAMA_EXPERT_DISABLE_FUSED_COLD_LAYER=N
//   Keep partial hot residency on layer N, but do not use the fused
//   ggml_moe_cold path. build_mul_mat_id() therefore falls back to the
//   existing hot + ggml_mul_mat_id_cold decomposition.
//
// LLAMA_EXPERT_BYPASS_LAYER=N
//   Completely bypass expert tiering for layer N and use the original
//   ggml_mul_mat_id graph for that layer.
//
// These controls alter graph construction only and are intentionally
// deterministic. They are useful for distinguishing a MOE_COLD implementation
// bug from a more general partial-residency/LUT bug.
// -----------------------------------------------------------------------------
static bool expert_tier_env_layer(const char * name, int il) {
    const char * e = getenv(name);
    if (!e || !*e) {
        return false;
    }

    char * end = nullptr;
    const long v = strtol(e, &end, 10);

    return end != e && *end == '\0' && v == il;
}

static bool cpu_cold_strict() {
    static const bool strict = [] {
        const char * e = getenv("LLAMA_EXPERT_CPU_COLD_STRICT");
        return e && *e && atoi(e) != 0;
    }();
    return strict;
}

static void note_cpu_cold_graph_path(const char * kind, int layer, int64_t n_tokens) {
    static std::atomic<bool> warned{false};
    bool expected = false;
    if (warned.compare_exchange_strong(expected, true)) {
        TIER_LOG("expert-tier: CPU-cold execution path is active (first=%s layer=%d tokens=%lld); "
                 "set LLAMA_EXPERT_CPU_COLD_STRICT=1 to fail closed while validating GPU-cold work\n",
                 kind, layer, (long long) n_tokens);
    }
    if (cpu_cold_strict()) {
        GGML_ABORT("LLAMA_EXPERT_CPU_COLD_STRICT=1: CPU-cold MoE path reached");
    }
}

ggml_tensor * build_mul_mat_id(ggml_context * ctx, ggml_tensor * w, ggml_tensor * x, ggml_tensor * ids) {
    auto it = g_stores.find(w);
    if (it == g_stores.end()) {
        return ggml_mul_mat_id(ctx, w, x, ids);
    }

    const store & s = it->second;
    const layer_tier & L = g_layers[s.il];

    // Correctness isolation / safe per-layer fallback.
    // This removes LUT remapping, hot sentinel slots and all custom CPU-cold
    // operations for this layer while retaining expert tiering everywhere else.
    const bool bypass_gate =
        expert_tier_env_layer("LLAMA_EXPERT_BYPASS_GATE_LAYER", s.il) &&
        std::strstr(w->name, "ffn_gate_exps") != nullptr;

    const bool bypass_up =
        expert_tier_env_layer("LLAMA_EXPERT_BYPASS_UP_LAYER", s.il) &&
        std::strstr(w->name, "ffn_up_exps") != nullptr;

    const bool bypass_down =
        expert_tier_env_layer("LLAMA_EXPERT_BYPASS_DOWN_LAYER", s.il) &&
        std::strstr(w->name, "ffn_down_exps") != nullptr;

    if (expert_tier_env_layer("LLAMA_EXPERT_BYPASS_LAYER", s.il) ||
        bypass_gate || bypass_up || bypass_down) {
        if (g_r42_strict) GGML_ABORT("R4.2 strict: diagnostic mmap expert bypass requested for layer %d", s.il);
        return ggml_mul_mat_id(ctx, w, x, ids);
    }

    // ------------------------------------------------------------------
    // Down-projection correctness isolation.
    //
    // DOWN_CONTIG:
    //   Materialize the post-SwiGLU down input through GGML_CONT before
    //   feeding either the hot or cold down matmul.
    //
    // DOWN_ALL_COLD:
    //   Mark every expert cold and return only MUL_MAT_ID_COLD.
    //   No LUT remap, no w_hot matmul and no hot+cold ggml_add participate.
    //   This tests the CPU cold operator on the exact original IDs.
    // ------------------------------------------------------------------
    const bool down_contig =
        s.is_down &&
        expert_tier_env_layer("LLAMA_EXPERT_DOWN_CONTIG_LAYER", s.il);

    const bool down_all_cold =
        s.is_down &&
        expert_tier_env_layer("LLAMA_EXPERT_DOWN_ALL_COLD_LAYER", s.il);

    ggml_tensor * tier_x = down_contig ? ggml_cont(ctx, x) : x;

    if (down_all_cold) {
        const int64_t n_expert = w->ne[2];
        std::vector<int32_t> all_cold((size_t) n_expert, 1);

        ggml_backend_tensor_set(
            s.mask,
            all_cold.data(),
            0,
            all_cold.size() * sizeof(int32_t));

        TIER_LOG(
            "expert tier: DOWN_ALL_COLD layer=%d contig=%d "
            "experts=%lld x=[%lld,%lld,%lld,%lld] "
            "w=[%lld,%lld,%lld,%lld]\n",
            s.il,
            down_contig ? 1 : 0,
            (long long) n_expert,
            (long long) tier_x->ne[0],
            (long long) tier_x->ne[1],
            (long long) tier_x->ne[2],
            (long long) tier_x->ne[3],
            (long long) w->ne[0],
            (long long) w->ne[1],
            (long long) w->ne[2],
            (long long) w->ne[3]);

        note_cpu_cold_graph_path(
            "mul_mat_id_cold-all",
            s.il,
            ids->ne[1]);

        return ggml_mul_mat_id_cold(
            ctx,
            w,
            tier_x,
            ids,
            s.mask,
            s.ptrs);
    }

    // Large batches must NOT globally bypass expert tiering.
    //
    // g_tmax limits the specialized fused cold/decode path; it is not a
    // residency limit.  The old unconditional check sent every prompt-sized
    // MUL_MAT_ID back through the original host tensor, effectively disabling
    // the hot GPU expert cache during prefill.
    //
    // Preserve the historical large-batch workaround only for the tensor type
    // that originally required it.
    if (env_truthy("LLAMA_EXPERT_IQ4_XS_LARGE_BATCH_BYPASS", false) &&
        !g_hot_only && ids->ne[1] > (int64_t) g_tmax && w->type == GGML_TYPE_IQ4_XS) {
        return ggml_mul_mat_id(ctx, w, x, ids);
    }

    // FULL_RESIDENT fast path: all experts on GPU, identity layout.
    // No LUT get_rows, no sentinel, no cold path. Direct MUL_MAT_ID with ids.
    // Only used for decode-sized batches after large-batch guard above.
    if (L.full_resident) {
        return ggml_mul_mat_id(ctx, s.w_hot, x, ids);
    }

    // Partial-resident path: use LUT to map expert ids to hot slots,
    // add cold experts from CPU if needed.

    // R4.6.0 fast path: route-position LUT gives every cold top-k position
    // its own exact-zero sentinel. That preserves the ordinary MUL_MAT_ID
    // uniqueness contract and therefore allows tiled/MMQ/grouped kernels.
    // Legacy one-sentinel mode is retained as an explicit A/B fallback.
    ggml_tensor * ids_flat = nullptr;
    ggml_tensor * hot_lut = s.lut;

    const bool diag_cpu_lut =
        s.is_down &&
        expert_tier_env_layer(
            "LLAMA_EXPERT_DOWN_DIAG_CPU_LUT_LAYER",
            s.il);

    if (diag_cpu_lut) {
        auto dit =
            g_diag_cpu_lut_mirror.find(w);

        if (dit == g_diag_cpu_lut_mirror.end()) {
            GGML_ABORT(
                "DOWN_DIAG_CPU_LUT layer=%d mirror missing",
                s.il);
        }

        hot_lut = dit->second;

        fprintf(
            stderr,
            "expert tier: DOWN_DIAG_CPU_LUT layer=%d\n",
            s.il);
    }

    ggml_tensor * ids_hot = nullptr;
    const bool use_route_lut = s.route_lut && !diag_cpu_lut && ids->ne[0] == s.route_sentinels;
    if (use_route_lut && !s.r460_fast_ids_logged) {
        TIER_LOG("expert tier: R4.6.0 unique-ID fast MMID active layer=%d tensor=%s topk=%d hot_slots=%d physical_slots=%lld\n",
                s.il, w->name, s.route_sentinels, g_layers[s.il].sentinel, (long long)s.w_hot->ne[2]);
        s.r460_fast_ids_logged = true;
    }
    if (use_route_lut) {
        // route_lut is [1, n_expert, topk]. GET_ROWS batches over topk, so
        // transpose ids from [topk,tokens] to [tokens,topk].
        ggml_tensor * ids_by_route = ggml_cont(ctx, ggml_transpose(ctx, ids));
        ggml_tensor * hot_rows = ggml_get_rows(ctx, s.route_lut, ids_by_route);
        ggml_tensor * hot_rows_2d = ggml_reshape_2d(ctx, hot_rows, ids->ne[1], ids->ne[0]);
        ids_hot = ggml_cont(ctx, ggml_transpose(ctx, hot_rows_2d));
    } else {
        ids_flat = ggml_reshape_1d(ctx, ggml_cont(ctx, ids), ids->ne[0]*ids->ne[1]);
        ggml_tensor * hot_flat = ggml_get_rows(ctx, hot_lut, ids_flat);
        ids_hot = ggml_reshape_2d(ctx, hot_flat, ids->ne[0], ids->ne[1]);
    }

    // ---------------------------------------------------------
    // Correctness isolation:
    //
    // Keep:
    //   - compact S+1 weight layout
    //   - LUT remapping
    //   - ids_hot
    //   - exact compact hot weight bytes
    //
    // Replace ONLY ordinary GGML_OP_MUL_MAT_ID for the hot
    // contribution with the already-proven MUL_MAT_ID_COLD
    // CPU worker.
    //
    // If this is coherent, ids_hot is valid and ordinary
    // compact MUL_MAT_ID is causal.
    // ---------------------------------------------------------
    const bool down_compact_cold_ref =
        s.is_down &&
        expert_tier_env_layer(
            "LLAMA_EXPERT_DOWN_COMPACT_COLD_REF_LAYER",
            s.il);

    if (down_compact_cold_ref) {
        auto hot_it =
            g_diag_cpu_hot_mirror.find(w);

        auto mask_it =
            g_diag_compact_exec_mask.find(w);

        if (hot_it ==
                g_diag_cpu_hot_mirror.end() ||
            mask_it ==
                g_diag_compact_exec_mask.end()) {

            GGML_ABORT(
                "DOWN_COMPACT_COLD_REF "
                "layer=%d mirror/mask missing",
                s.il);
        }

        ggml_tensor * compact_hot_w =
            hot_it->second;

        ggml_tensor * compact_mask =
            mask_it->second;

        fprintf(
            stderr,
            "expert tier: DOWN_COMPACT_COLD_REF "
            "layer=%d compact_experts=%lld "
            "routes=%lld tokens=%lld\n",
            s.il,
            (long long) compact_hot_w->ne[2],
            (long long) ids_hot->ne[0],
            (long long) ids_hot->ne[1]);

        note_cpu_cold_graph_path(
            "mul_mat_id_cold-compact-hot-ref",
            s.il,
            ids->ne[1]);

        // Hot routes:
        //
        // w = compact CPU mirror [S+1]
        // ids = existing ids_hot
        // mask[0..S-1] = 1
        // mask[S] = 0
        //
        // Therefore cold/sentinel routes contribute exactly zero.
        ggml_tensor * compact_hot_ref =
            ggml_mul_mat_id_cold(
                ctx,
                compact_hot_w,
                x,
                ids_hot,
                compact_mask,
                nullptr);

        // Existing cold contribution using original IDs/weights.
        ggml_tensor * cold_ref =
            ggml_mul_mat_id_cold(
                ctx,
                w,
                x,
                ids,
                s.mask,
                s.ptrs);

        return ggml_add(
            ctx,
            compact_hot_ref,
            cold_ref);
    }

    const bool down_cpu_split_ref =
        s.is_down &&
        expert_tier_env_layer(
            "LLAMA_EXPERT_DOWN_CPU_SPLIT_REF_LAYER",
            s.il);

    if (down_cpu_split_ref) {
        auto cpu_ref_mask_it =
            g_cpu_split_hot_masks.find(w);

        if (cpu_ref_mask_it ==
            g_cpu_split_hot_masks.end()) {
            GGML_ABORT(
                "DOWN_CPU_SPLIT_REF layer=%d missing hot mask",
                s.il);
        }

        fprintf(
            stderr,
            "expert tier: DOWN_CPU_SPLIT_REF "
            "layer=%d S=%lld experts=%lld tokens=%lld\\n",
            s.il,
            (long long) s.w_hot->ne[2] - 1,
            (long long) w->ne[2],
            (long long) ids->ne[1]);

        // Compute the HOT subset from the ORIGINAL weight tensor,
        // using the same proven filtered CPU worker.
        note_cpu_cold_graph_path(
            "mul_mat_id_cold-hot-ref",
            s.il,
            ids->ne[1]);

        ggml_tensor * hot_ref =
            ggml_mul_mat_id_cold(
                ctx,
                w,
                tier_x,
                ids,
                cpu_ref_mask_it->second,
                s.ptrs);

        // Compute the COLD subset normally.
        ggml_tensor * cold_ref =
            ggml_mul_mat_id_cold(
                ctx,
                w,
                tier_x,
                ids,
                s.mask,
                s.ptrs);

        // If this is coherent, complementary masking + add are
        // correct and the real GPU hot branch is causal.
        return ggml_add(
            ctx,
            hot_ref,
            cold_ref);
    }

    ggml_tensor * hot_weight =
        s.w_hot;

    const bool diag_cpu_hot =
        s.is_down &&
        expert_tier_env_layer(
            "LLAMA_EXPERT_DOWN_DIAG_CPU_HOT_LAYER",
            s.il);

    if (diag_cpu_hot) {
        auto dit =
            g_diag_cpu_hot_mirror.find(w);

        if (dit == g_diag_cpu_hot_mirror.end()) {
            GGML_ABORT(
                "DOWN_DIAG_CPU_HOT layer=%d mirror missing",
                s.il);
        }

        hot_weight = dit->second;

        fprintf(
            stderr,
            "expert tier: DOWN_DIAG_CPU_HOT layer=%d\n",
            s.il);
    }

    ggml_tensor * hot =
        ggml_mul_mat_id(
            ctx,
            hot_weight,
            tier_x,
            ids_hot);

    // Legacy one-sentinel mode needs the repeat-safe backend path. R4.6.0's
    // route-position fanout has unique IDs and deliberately leaves these flags
    // clear so CUDA MMQ and Vulkan tiled MMID are available.
    if (!use_route_lut) {
        ggml_mul_mat_id_set_flags(
            hot,
            GGML_MUL_MAT_ID_FLAG_IDS_MAY_REPEAT |
            GGML_MUL_MAT_ID_FLAG_LAST_EXPERT_ZERO_SENTINEL);
    }

    if (g_hot_only) {
        return hot;
    }

    note_cpu_cold_graph_path("mul_mat_id_cold", s.il, ids->ne[1]);
    ggml_tensor * cold     = ggml_mul_mat_id_cold(ctx, w, tier_x, ids, s.mask, s.ptrs); // CPU

    return ggml_add(ctx, hot, cold);
}

static int64_t tier_gpu_cold_handle(
        ggml_tensor * gate_w, ggml_tensor * up_w, ggml_tensor * down_w) {
    auto ig = g_stores.find(gate_w);
    auto iu = g_stores.find(up_w);
    auto id = g_stores.find(down_w);
    if (ig == g_stores.end() || iu == g_stores.end() || id == g_stores.end()) return 0;
    store & sg = ig->second;
    store & su = iu->second;
    store & sd = id->second;
    if (sg.il != su.il || sg.il != sd.il || sg.device_index != su.device_index ||
        sg.device_index != sd.device_index || sg.device_index < 0) return 0;
    layer_tier & L = g_layers[sg.il];
    if (L.gpu_cold_handle > 0) return L.gpu_cold_handle;
    if (L.gpu_cold_attempted) return 0;
    L.gpu_cold_attempted = true;

    auto reject = [&](const char * why) -> int64_t {
        TIER_LOG("expert tier: R4.5.0 CUDA cold reject layer=%d reason=%s canonical=%s/%s/%s hot=%s/%s/%s converted=%d/%d/%d\n",
                L.il, why,
                ggml_type_name(gate_w->type), ggml_type_name(up_w->type), ggml_type_name(down_w->type),
                ggml_type_name(sg.hot_type), ggml_type_name(su.hot_type), ggml_type_name(sd.hot_type),
                sg.hot_converted ? 1 : 0, su.hot_converted ? 1 : 0, sd.hot_converted ? 1 : 0);
        return 0;
    };

    device_tier & D = g_device_tiers[sg.device_index];
    if (!D.dev) return reject("missing tier device");
    if (llama_kernel_atlas::backend_of(D.dev) != llama_kernel_atlas::backend_kind::cuda) {
        return reject("layer owner is not CUDA");
    }
    // R4.5.0: hot conversion is orthogonal to cold authority.  Staged-cold
    // always copies the exact canonical host slices through ptrs[]; w_hot and
    // hot_type remain the resident-hit representation.  This is required for
    // low-bit CPU canonical formats and backend-specific hot formats to coexist.
    if (!sg.ptrs || !sg.ptrs->data || !su.ptrs || !su.ptrs->data || !sd.ptrs || !sd.ptrs->data) {
        return reject("canonical host pointer table missing");
    }
    // R4.5.0 strict residency publishes owned, locked canonical host authority
    // before the post-tier scheduler reserve.  Require it in strict mode.
    // Preserve the pre-existing non-strict path, where ptrs[] may legitimately
    // reference another stable host authority.
    if (g_r42_strict &&
        (!sg.canonical_host_base || !su.canonical_host_base || !sd.canonical_host_base)) {
        return reject("owned canonical host backing missing");
    }
    if (sg.canonical_slice_bytes == 0 || su.canonical_slice_bytes == 0 || sd.canonical_slice_bytes == 0) {
        return reject("canonical slice geometry missing");
    }

    const int cuda_ordinal = llama_kernel_atlas::backend_local_ordinal(D.dev);
    if (cuda_ordinal < 0) return reject("invalid CUDA ordinal");
    if (!tier_resolve_gpu_cold_hooks(D.dev)) return reject("CUDA staged-cold ABI unavailable");
    if (!g_fn_gpu_cold_available(cuda_ordinal)) return reject("CUDA capability rejected generic staged-cold");

    ggml_cuda_expert_cold_desc_v1 d{};
    d.abi_version = GGML_CUDA_EXPERT_COLD_ABI_VERSION;
    d.cuda_device = cuda_ordinal;
    d.gate = gate_w;
    d.up = up_w;
    d.down = down_w;
    d.ptrs_gate_host = (const int64_t *) sg.ptrs->data;
    d.ptrs_up_host = (const int64_t *) su.ptrs->data;
    d.ptrs_down_host = (const int64_t *) sd.ptrs->data;
    d.cold_mask_host = sd.mask ? (const int32_t *) sd.mask->data : nullptr;
    d.counts_host = sd.counts ? (int32_t *) sd.counts->data : nullptr;
    L.gpu_cold_handle = g_fn_gpu_cold_register(&d);
    if (L.gpu_cold_handle > 0) {
        LLAMA_LOG_INFO("expert tier: R4.5.0 layer %d CUDA staged-cold handle=%" PRId64 " enabled canonical=%s/%s/%s hot=%s/%s/%s\n",
                L.il, L.gpu_cold_handle,
                ggml_type_name(gate_w->type), ggml_type_name(up_w->type), ggml_type_name(down_w->type),
                ggml_type_name(sg.hot_type), ggml_type_name(su.hot_type), ggml_type_name(sd.hot_type));
        return L.gpu_cold_handle;
    }
    return reject("backend descriptor registration rejected layer");
}

bool begin_moe_cold(bool eligible, bool gpu_swiglu_eligible,
        ggml_tensor * gate_w, ggml_tensor * up_w, ggml_tensor * down_w,
        ggml_tensor * ids) {
    g_hot_only = false;
    g_active_gpu_cold_handle = 0;
    static uint32_t diag_mask = 0;
    auto diag_once = [&](uint32_t bit, const char * why) {
        if (!(diag_mask & bit)) {
            TIER_LOG("expert tier: GPU-cold graph ineligible: %s\n", why);
            diag_mask |= bit;
        }
    };
    if (!eligible) { diag_once(1u << 0, "MoE graph shape/semantics not eligible"); return false; }
    if (g_stores.empty()) { diag_once(1u << 1, "tier stores not initialized when graph was built"); return false; }

    auto ig = g_stores.find(gate_w);
    auto iu = g_stores.find(up_w);
    auto id = g_stores.find(down_w);
    if (ig == g_stores.end() || iu == g_stores.end() || id == g_stores.end()) {
        diag_once(1u << 2, "one or more routed expert tensors are absent from tier stores");
        return false;
    }

    const int tier_il = ig->second.il;

    if (expert_tier_env_layer("LLAMA_EXPERT_BYPASS_LAYER", tier_il)) {
        diag_once(1u << 5, "layer explicitly bypassed for correctness isolation");
        return false;
    }

    if (expert_tier_env_layer("LLAMA_EXPERT_DISABLE_FUSED_COLD_LAYER", tier_il)) {
        diag_once(1u << 6, "fused CPU MOE_COLD disabled for correctness isolation");
        return false;
    }

    if (g_layers[tier_il].full_resident) return false;
    if (!gpu_swiglu_eligible) {
        diag_once(1u << 3, "layer is not ordinary unclamped SwiGLU");
    }

    // R4.6.0: generic staged-cold copies canonical expert weights over PCIe.
    // That is useful for decode-sized batches, where only a handful of cold
    // experts are selected, but prompt routing rapidly approaches the whole
    // cold bank and turns the path into a weight-streaming pipeline.  Keep
    // staged-cold off the PP critical path by default.  This gate is graph
    // shape based and therefore deterministic; it never changes residency.
    static const int r460_gpu_cold_max_tokens = [] {
        const char * e = getenv("LLAMA_EXPERT_GPU_COLD_MAX_TOKENS");
        return e ? std::max(0, atoi(e)) : 16;
    }();
    static bool r460_gpu_cold_pp_bypass_logged = false;
    const bool r460_gpu_cold_size_ok =
        r460_gpu_cold_max_tokens > 0 && ids->ne[1] <= (int64_t) r460_gpu_cold_max_tokens;

    g_active_gpu_cold_handle =
        (!r47_enabled() && gpu_swiglu_eligible && r460_gpu_cold_size_ok)
            ? tier_gpu_cold_handle(gate_w, up_w, down_w)
            : 0;
    if (g_active_gpu_cold_handle > 0) {
        g_hot_only = true;
        return true;
    }
    if (gpu_swiglu_eligible && !r460_gpu_cold_size_ok && !r460_gpu_cold_pp_bypass_logged) {
        TIER_LOG(
            "expert tier: R4.6.0 bypassing CUDA staged-cold for PP tokens=%lld max=%d; "
            "using resident-hot plus CPU-cold path to avoid prompt weight streaming\n",
            (long long) ids->ne[1], r460_gpu_cold_max_tokens);
        r460_gpu_cold_pp_bypass_logged = true;
    } else if (gpu_swiglu_eligible && r460_gpu_cold_size_ok) {
        diag_once(1u << 4, "CUDA registration/availability rejected the layer");
    }

    if (ids->ne[1] > (int64_t) g_tmax) return false;
    g_hot_only = true;
    return true;
}

ggml_tensor * build_r47_remote_moe(ggml_context * ctx,
        ggml_tensor * gate_w, ggml_tensor * up_w, ggml_tensor * down_w,
        ggml_tensor * x, ggml_tensor * ids) {
    if (!r47_enabled() || !ctx || !gate_w || !up_w || !down_w || !x || !ids ||
        gate_w == up_w || ids->ne[1] > (int64_t)g_tmax) return nullptr;
    auto it = g_stores.find(down_w);
    if (it == g_stores.end()) return nullptr;
    const int il = it->second.il;
    if (il < 0 || il >= (int)g_r47_remote_layers.size()) return nullptr;
    r47_remote_layer & R = g_r47_remote_layers[(size_t)il];
    if (!R.active || !R.gate || !R.up || !R.down || !R.route_lut ||
        R.n_route_sentinels <= 0 || ids->ne[0] != R.n_route_sentinels) return nullptr;

    // route_lut[r,e] maps remote experts to compact resident slots and every
    // other route position to a distinct exact-zero sentinel. Thus IDs remain
    // unique and the ordinary fast MMID kernels are valid on both CUDA/Vulkan.
    ggml_tensor * ids_by_route = ggml_cont(ctx, ggml_transpose(ctx, ids));
    ggml_tensor * remote_rows = ggml_get_rows(ctx, R.route_lut, ids_by_route);
    ggml_tensor * remote_rows_2d = ggml_reshape_2d(ctx, remote_rows, ids->ne[1], ids->ne[0]);
    ggml_tensor * ids_remote = ggml_cont(ctx, ggml_transpose(ctx, remote_rows_2d));
    char name[64];
    snprintf(name, sizeof(name), "r47.remote.ids.L%d", il);
    ggml_set_name(ids_remote, name);

    ggml_tensor * gate = ggml_mul_mat_id(ctx, R.gate, x, ids_remote);
    snprintf(name, sizeof(name), "r47.remote.gate.L%d", il);
    ggml_set_name(gate, name);
    ggml_tensor * up = ggml_mul_mat_id(ctx, R.up, x, ids_remote);
    snprintf(name, sizeof(name), "r47.remote.up.L%d", il);
    ggml_set_name(up, name);
    ggml_tensor * act = ggml_swiglu_split(ctx, gate, up);
    snprintf(name, sizeof(name), "r47.remote.silu.L%d", il);
    ggml_set_name(act, name);
    ggml_tensor * down = ggml_mul_mat_id(ctx, R.down, act, ids_remote);
    snprintf(name, sizeof(name), "r47.remote.down.L%d", il);
    ggml_set_name(down, name);
    down->flags |= GGML_TENSOR_FLAG_ASYNC_BRANCH;
    return down;
}

ggml_tensor * end_moe_cold(ggml_context * ctx,
        ggml_tensor * gate_w, ggml_tensor * up_w, ggml_tensor * down_w,
        ggml_tensor * x, ggml_tensor * ids, bool remote_active) {
    if (!g_hot_only) return nullptr;
    store & sd = g_stores[down_w];
    if (g_active_gpu_cold_handle > 0) {
        ggml_tensor * node = ggml_moe_cold_gpu(ctx, x, ids, g_active_gpu_cold_handle, down_w->ne[1]);
        char name[64];
        snprintf(name, sizeof(name), "moe_cold_gpu.L%d", sd.il);
        ggml_set_name(node, name);
        return node;
    }
    note_cpu_cold_graph_path("moe_cold", sd.il, ids->ne[1]);
    ggml_tensor * cold_mask = remote_active && sd.decode_mask ? sd.decode_mask : sd.mask;
    ggml_tensor * node = ggml_moe_cold(ctx, gate_w, up_w, down_w, x, ids, cold_mask, sd.counts,
            g_stores[gate_w].ptrs, g_stores[up_w].ptrs, sd.ptrs);
    char name[64];
    snprintf(name, sizeof(name), "moe_cold.L%d", sd.il);
    ggml_set_name(node, name);
    if (r47_enabled()) {
        node->flags |= GGML_TENSOR_FLAG_ASYNC_BRANCH;
    }
    return node;
}

ggml_tensor * build_moe_count(ggml_context * ctx, ggml_tensor * down_w, ggml_tensor * ids) {
    // prompt-sized batches skip the fused path; harvest router decisions anyway
    if (g_hot_only || g_stores.empty()) {
        return nullptr;
    }
    auto it = g_stores.find(down_w);
    if (it == g_stores.end()) {
        return nullptr;
    }

    if (expert_tier_env_layer("LLAMA_EXPERT_BYPASS_LAYER", it->second.il)) {
        return nullptr;
    }

    if (ids->ne[1] <= (int64_t) g_tmax) {
        return nullptr;
    }
    // FULL_RESIDENT layers skip count machinery entirely
    if (g_layers[it->second.il].full_resident) {
        return nullptr;
    }
    return ggml_moe_count(ctx, ids, it->second.counts);
}

// ============================================================================
// llama_expert_stager integration
// ============================================================================
//
// Integration of the C-style stager interface from llama-expert-stager.h.
// Stagers are created per device tier during init() and used in pool_fill()
// to trigger async GPU staging after CPU pool fill.

// Helper: create a stager for a device tier.
// Returns nullptr if the backend type is not supported.
static llama_expert_stager * create_stager_for_device(
    ggml_backend_dev_t dev,
    size_t max_slot_bytes,
    int max_slots)
{
    if (!dev) return nullptr;

    // Use the factory function from llama-expert-stager.cpp.
    return llama_expert_stager_create_from_device(dev, max_slot_bytes, max_slots);
}

// Pack one expert across this layer's tiered tensors into an acquired pinned
// host slot, then submit destination-bound async copies directly into the real
// w_hot[hot_slot] regions. No residency metadata is published here.
static bool stage_expert_to_gpu(layer_tier & L, int hot_slot, int expert) {
    if (!L.stager || hot_slot < 0 || expert < 0 || expert >= L.n_expert) {
        return false;
    }

    const llama_expert_stager_slot_id slot_id = llama_expert_stager_acquire_slot(L.stager);
    if (slot_id < 0) {
        g_async_busy++;
        return false;
    }

    auto * host_ptr = (unsigned char *) llama_expert_stager_get_host_ptr(L.stager, slot_id);
    if (!host_ptr) {
        llama_expert_stager_release_slot(L.stager, slot_id);
        g_async_submit_fail++;
        return false;
    }

    std::vector<llama_expert_stager_copy> copies;
    copies.reserve(L.ws.size());
    size_t packed_offset = 0;

    for (auto & kv : L.ws) {
        const ggml_tensor * w = kv.first;
        store & st = *kv.second;
        if (!w || !st.w_hot) {
            llama_expert_stager_release_slot(L.stager, slot_id);
            g_async_submit_fail++;
            return false;
        }

        const size_t canonical_slice = st.canonical_slice_bytes;
        const size_t hot_slice = st.hot_slice_bytes;
        if (packed_offset > llama_expert_stager_get_max_slot_bytes(L.stager) ||
            hot_slice > llama_expert_stager_get_max_slot_bytes(L.stager) - packed_offset) {
            llama_expert_stager_release_slot(L.stager, slot_id);
            g_async_submit_fail++;
            return false;
        }

        const char * src = st.ptrs
            ? (const char *) (uintptr_t) ((const int64_t *) st.ptrs->data)[expert]
            : (const char *) w->data + canonical_slice*(size_t) expert;
        if (!src) {
            llama_expert_stager_release_slot(L.stager, slot_id);
            g_async_submit_fail++;
            return false;
        }

        // Convert before any DMA is submitted. The whole promotion therefore
        // fails closed if one projection cannot be represented.
        std::vector<uint8_t> payload;
        if (!convert_expert_slice(w, st.hot_type, src, payload) || payload.size() != hot_slice) {
            llama_expert_stager_release_slot(L.stager, slot_id);
            g_async_submit_fail++;
            return false;
        }
        memcpy(host_ptr + packed_offset, payload.data(), hot_slice);

        llama_expert_stager_copy c{};
        c.dst = st.w_hot;
        c.src_offset = packed_offset;
        c.dst_offset = hot_slice*(size_t) hot_slot;
        c.size = hot_slice;
        copies.push_back(c);

        // mmap pages are no longer needed once canonical bytes have been
        // converted into the pinned destination representation.
        if (st.discardable) {
            tier_madvise((const char *) w->data + canonical_slice*(size_t) expert, canonical_slice, true);
        }

        packed_offset += hot_slice;
    }

    if (copies.empty()) {
        llama_expert_stager_release_slot(L.stager, slot_id);
        g_async_submit_fail++;
        return false;
    }

    const int rc = llama_expert_stager_submit_copies(
        L.stager, slot_id, copies.data(), copies.size());
    if (rc != 0) {
        llama_expert_stager_release_slot(L.stager, slot_id);
        g_async_submit_fail++;
        return false;
    }

    // Transport is now in flight; expert-tier records the transaction but does
    // not publish it. The caller fills expert_old after this returns true.
    L.pending.active = true;
    L.pending.slot = hot_slot;
    L.pending.expert_new = expert;
    L.pending.expert_old = -1;
    L.pending.stage_slot = slot_id;

    g_async_submit++;
    return true;
}

// Helper: clean up all stagers.
static void cleanup_stagers() {
    for (auto * stager : g_device_stagers) {
        if (stager) {
            llama_expert_stager_free(stager);
        }
    }
    g_device_stagers.clear();

    // Layer stager pointers are borrowed aliases of g_device_stagers. Never
    // free them a second time. On process/model teardown there is no reason to
    // publish a transaction that completed while shutdown was in progress.
    for (auto & L : g_layers) {
        L.stager = nullptr;
        L.pending = {};
    }
}

// ============================================================================
// Runtime state machine implementation (PHASE 7)
// ============================================================================

void llama_expert_tier_set_runtime_state(llama_runtime_state state) {
    switch (state) {
        case LLAMA_RUNTIME_IDLE:
            g_runtime_state = RUNTIME_IDLE;
            break;
        case LLAMA_RUNTIME_PREFILL:
            g_runtime_state = RUNTIME_PREFILL;
            break;
        case LLAMA_RUNTIME_TRANSITION:
            g_runtime_state = RUNTIME_TRANSITION;
            break;
        case LLAMA_RUNTIME_DECODE:
            g_runtime_state = RUNTIME_DECODE;
            break;
    }
    TIER_LOG("[expert-tier] runtime state -> %s\n",
        state == LLAMA_RUNTIME_PREFILL ? "PREFILL" :
        state == LLAMA_RUNTIME_TRANSITION ? "TRANSITION" :
        state == LLAMA_RUNTIME_DECODE ? "DECODE" : "IDLE");
}

llama_runtime_state llama_expert_tier_get_runtime_state() {
    switch (g_runtime_state) {
        case RUNTIME_IDLE: return LLAMA_RUNTIME_IDLE;
        case RUNTIME_PREFILL: return LLAMA_RUNTIME_PREFILL;
        case RUNTIME_TRANSITION: return LLAMA_RUNTIME_TRANSITION;
        case RUNTIME_DECODE: return LLAMA_RUNTIME_DECODE;
    }
    return LLAMA_RUNTIME_IDLE;
}

void llama_expert_tier_set_prefill_profile(const llama_runtime_memory_profile & profile) {
    g_prefill_profile.expert_cache_budget_per_device = profile.expert_cache_budget_per_device;
    g_prefill_profile.graph_scratch_budget_per_device = profile.graph_scratch_budget_per_device;
    g_prefill_profile.kv_budget = profile.kv_budget;
    g_prefill_profile.staging_budget = profile.staging_budget;
    g_prefill_profile.cpu_moe_count = profile.cpu_moe_count;
    g_prefill_profile.batch = profile.batch;
    g_prefill_profile.ubatch = profile.ubatch;
    g_prefill_profile.threads = profile.threads;
    g_prefill_profile.threads_batch = profile.threads_batch;
    TIER_LOG("[expert-tier] prefill profile set: cache=%zu scratch=%zu kv=%zu staging=%zu cpu_moe=%d batch=%d ubatch=%d\n",
        g_prefill_profile.expert_cache_budget_per_device,
        g_prefill_profile.graph_scratch_budget_per_device,
        g_prefill_profile.kv_budget,
        g_prefill_profile.staging_budget,
        g_prefill_profile.cpu_moe_count,
        g_prefill_profile.batch,
        g_prefill_profile.ubatch);
}

void llama_expert_tier_set_decode_profile(const llama_runtime_memory_profile & profile) {
    g_decode_profile.expert_cache_budget_per_device = profile.expert_cache_budget_per_device;
    g_decode_profile.graph_scratch_budget_per_device = profile.graph_scratch_budget_per_device;
    g_decode_profile.kv_budget = profile.kv_budget;
    g_decode_profile.staging_budget = profile.staging_budget;
    g_decode_profile.cpu_moe_count = profile.cpu_moe_count;
    g_decode_profile.batch = profile.batch;
    g_decode_profile.ubatch = profile.ubatch;
    g_decode_profile.threads = profile.threads;
    g_decode_profile.threads_batch = profile.threads_batch;
    TIER_LOG("[expert-tier] decode profile set: cache=%zu scratch=%zu kv=%zu staging=%zu cpu_moe=%d batch=%d ubatch=%d\n",
        g_decode_profile.expert_cache_budget_per_device,
        g_decode_profile.graph_scratch_budget_per_device,
        g_decode_profile.kv_budget,
        g_decode_profile.staging_budget,
        g_decode_profile.cpu_moe_count,
        g_decode_profile.batch,
        g_decode_profile.ubatch);
}

llama_runtime_memory_profile llama_expert_tier_get_prefill_profile() {
    llama_runtime_memory_profile p;
    p.expert_cache_budget_per_device = g_prefill_profile.expert_cache_budget_per_device;
    p.graph_scratch_budget_per_device = g_prefill_profile.graph_scratch_budget_per_device;
    p.kv_budget = g_prefill_profile.kv_budget;
    p.staging_budget = g_prefill_profile.staging_budget;
    p.cpu_moe_count = g_prefill_profile.cpu_moe_count;
    p.batch = g_prefill_profile.batch;
    p.ubatch = g_prefill_profile.ubatch;
    p.threads = g_prefill_profile.threads;
    p.threads_batch = g_prefill_profile.threads_batch;
    return p;
}

llama_runtime_memory_profile llama_expert_tier_get_decode_profile() {
    llama_runtime_memory_profile p;
    p.expert_cache_budget_per_device = g_decode_profile.expert_cache_budget_per_device;
    p.graph_scratch_budget_per_device = g_decode_profile.graph_scratch_budget_per_device;
    p.kv_budget = g_decode_profile.kv_budget;
    p.staging_budget = g_decode_profile.staging_budget;
    p.cpu_moe_count = g_decode_profile.cpu_moe_count;
    p.batch = g_decode_profile.batch;
    p.ubatch = g_decode_profile.ubatch;
    p.threads = g_decode_profile.threads;
    p.threads_batch = g_decode_profile.threads_batch;
    return p;
}

bool llama_expert_tier_transition_prefill_to_decode() {
    if (g_runtime_state != RUNTIME_PREFILL && g_runtime_state != RUNTIME_TRANSITION) {
        TIER_LOG("[expert-tier] transition_prefill_to_decode: not in PREFILL or TRANSITION state (current=%d)\n", g_runtime_state);
        return false;
    }

    g_runtime_state = RUNTIME_TRANSITION;
    TIER_LOG("[expert-tier] transitioning from PREFILL to DECODE (phase-local ranking + request cache)\n");
    // Promote decode priors immediately in the replacement score.  Actual H2D
    // remains bounded by the shared asynchronous stagers; subsequent decode
    // graphs drain the transition without a synchronous multi-GiB copy storm.
    for (auto & L : g_layers) {
        for (int e = 0; e < L.n_expert && e < (int)L.decode_seed.size(); ++e) {
            // Prime request-local decode pressure from the permanent normalized
            // decode prior. Do not mutate the phase-neutral persistent score.
            if (e < (int)L.decode_recent.size())
                L.decode_recent[e] = std::max(L.decode_recent[e], L.decode_seed[e]);
        }
        // Force bounded urgent promotion cadence immediately. Initial placement
        // already preserves a decode fraction, so this gradually retargets the
        // remaining prefill-only slots without a prompt-end multi-GiB copy wall.
        L.cold_ewma = std::max(L.cold_ewma, g_adapt_cold_high);
        L.cold_ewma_initialized = true;
    }

    // In-place reprioritization: adjust slot states based on decode profile
    // Protected slots that have high decode_heat are preserved
    // Probationary slots with only prefill_heat are candidates for eviction
    for (auto & L : g_layers) {
        for (int k = 0; k < L.n_slots; k++) {
            int e = L.slot_expert[k];
            if (e < 0) continue;

            // If slot is probationary and expert was mostly used during prefill,
            // mark it as eviction candidate
            if (L.slot_state[k] == 0 && e < (int)L.cum_prefill.size() && e < (int)L.cum_decode.size()) {
                uint64_t prefill = L.cum_prefill[e];
                uint64_t decode = L.cum_decode[e];
                if (prefill > 0 && decode == 0) {
                    // Prefill-only expert, mark as eviction candidate
                    L.slot_state[k] = 0; // remains probationary, eligible for eviction
                } else if (decode > 0 && L.dwell[k] >= 64) {
                    // Decode-used expert with sufficient dwell, protect it
                    L.slot_state[k] = 1;
                }
            }
        }
    }

    // Apply decode profile budgets to device tiers
    for (auto & D : g_device_tiers) {
        if (g_decode_profile.expert_cache_budget_per_device > 0) {
            D.expert_cache_budget = g_decode_profile.expert_cache_budget_per_device;
        }
        if (g_decode_profile.graph_scratch_budget_per_device > 0) {
            D.graph_scratch_budget = g_decode_profile.graph_scratch_budget_per_device;
        }
        if (g_decode_profile.kv_budget > 0) {
            D.kv_budget = g_decode_profile.kv_budget;
        }
    }

    g_runtime_state = RUNTIME_DECODE;
    TIER_LOG("[expert-tier] transition complete: now in DECODE state\n");
    return true;
}

void llama_expert_tier_force_reload_decode() {
    TIER_LOG("[expert-tier] force_reload_decode: full runtime reload requested\n");

    // In a full reload, we would:
    // 1. Flush all staging buffers
    // 2. Reset expert cache to decode profile
    // 3. Reload weights according to decode placement
    // For now, this is a no-op that transitions to decode state
    // Full implementation requires backend-specific reload logic

    g_runtime_state = RUNTIME_DECODE;
    TIER_LOG("[expert-tier] force_reload_decode: now in DECODE state (weights not reloaded)\n");
}

void llama_expert_tier_dump_runtime_state() {
    TIER_LOG("[expert-tier] runtime state dump:\n");
    TIER_LOG("  state = %s\n",
        g_runtime_state == RUNTIME_PREFILL ? "PREFILL" :
        g_runtime_state == RUNTIME_TRANSITION ? "TRANSITION" :
        g_runtime_state == RUNTIME_DECODE ? "DECODE" : "IDLE");
    TIER_LOG("  prefill profile:\n");
    TIER_LOG("    expert_cache_budget_per_device = %zu\n", g_prefill_profile.expert_cache_budget_per_device);
    TIER_LOG("    graph_scratch_budget_per_device = %zu\n", g_prefill_profile.graph_scratch_budget_per_device);
    TIER_LOG("    kv_budget = %zu\n", g_prefill_profile.kv_budget);
    TIER_LOG("    staging_budget = %zu\n", g_prefill_profile.staging_budget);
    TIER_LOG("    cpu_moe_count = %d\n", g_prefill_profile.cpu_moe_count);
    TIER_LOG("    batch = %d\n", g_prefill_profile.batch);
    TIER_LOG("    ubatch = %d\n", g_prefill_profile.ubatch);
    TIER_LOG("    threads = %d\n", g_prefill_profile.threads);
    TIER_LOG("    threads_batch = %d\n", g_prefill_profile.threads_batch);
    TIER_LOG("  decode profile:\n");
    TIER_LOG("    expert_cache_budget_per_device = %zu\n", g_decode_profile.expert_cache_budget_per_device);
    TIER_LOG("    graph_scratch_budget_per_device = %zu\n", g_decode_profile.graph_scratch_budget_per_device);
    TIER_LOG("    kv_budget = %zu\n", g_decode_profile.kv_budget);
    TIER_LOG("    staging_budget = %zu\n", g_decode_profile.staging_budget);
    TIER_LOG("    cpu_moe_count = %d\n", g_decode_profile.cpu_moe_count);
    TIER_LOG("    batch = %d\n", g_decode_profile.batch);
    TIER_LOG("    ubatch = %d\n", g_decode_profile.ubatch);
    TIER_LOG("    threads = %d\n", g_decode_profile.threads);
    TIER_LOG("    threads_batch = %d\n", g_decode_profile.threads_batch);
}

}
