#include "ggml-cuda.h"
#include "ggml-expert-cold.h"
#include "deepgemm-bridge.h"
#include "deepgemm-promote.h"

bool ggml_cuda_deepgemm_promote_weight_transient_bf16_oracle(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * weight,
        ggml_cuda_deepgemm_promoted_weight * out);
#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#include "ggml-cuda/allreduce.cuh"
#include "ggml-cuda/common.cuh"
#include "ggml-cuda/acc.cuh"
#include "ggml-cuda/add-id.cuh"
#include "ggml-cuda/arange.cuh"
#include "ggml-cuda/argmax.cuh"
#include "ggml-cuda/argsort.cuh"
#include "ggml-cuda/binbcast.cuh"
#include "ggml-cuda/clamp.cuh"
#include "ggml-cuda/col2im-1d.cuh"
#include "ggml-cuda/concat.cuh"
#include "ggml-cuda/conv-transpose-1d.cuh"
#include "ggml-cuda/conv2d.cuh"
#include "ggml-cuda/conv2d-dw.cuh"
#include "ggml-cuda/conv2d-transpose.cuh"
#include "ggml-cuda/convert.cuh"
#include "ggml-cuda/count-equal.cuh"
#include "ggml-cuda/repack-gcn.cuh"
#include "ggml-cuda/cpy.cuh"
#include "ggml-cuda/cross-entropy-loss.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/diagmask.cuh"
#include "ggml-cuda/diag.cuh"
#include "ggml-cuda/fattn.cuh"
#include "ggml-cuda/fwht.cuh"
#include "ggml-cuda/getrows.cuh"
#include "ggml-cuda/im2col.cuh"
#include "ggml-cuda/mmf.cuh"
#include "ggml-cuda/mmid.cuh"
#include "ggml-cuda/mmq.cuh"
#include "ggml-cuda/mmvf.cuh"
#include "ggml-cuda/mmvq.cuh"
#include "ggml-cuda/norm.cuh"
#include "ggml-cuda/opt-step-adamw.cuh"
#include "ggml-cuda/opt-step-sgd.cuh"
#include "ggml-cuda/out-prod.cuh"
#include "ggml-cuda/pad.cuh"
#include "ggml-cuda/pool2d.cuh"
#include "ggml-cuda/quantize.cuh"
#include "ggml-cuda/rope.cuh"
#include "ggml-cuda/roll.cuh"
#include "ggml-cuda/scale.cuh"
#include "ggml-cuda/snake.cuh"
#include "ggml-cuda/softcap.cuh"
#include "ggml-cuda/softmax.cuh"
#include "ggml-cuda/ssm-conv.cuh"
#include "ggml-cuda/ssm-scan.cuh"
#include "ggml-cuda/sum.cuh"
#include "ggml-cuda/sumrows.cuh"
#include "ggml-cuda/top-k.cuh"
#include "ggml-cuda/mean.cuh"
#include "ggml-cuda/tsembd.cuh"
#include "ggml-cuda/topk-moe.cuh"
#include "ggml-cuda/unary.cuh"
#include "ggml-cuda/upscale.cuh"
#include "ggml-cuda/wkv.cuh"
#include "ggml-cuda/gla.cuh"
#include "ggml-cuda/gated_delta_net.cuh"
#include "ggml-cuda/dsv4-hc.cuh"
#include "ggml-cuda/set.cuh"
#include "ggml-cuda/set-rows.cuh"
#include "ggml-cuda/pad_reflect_1d.cuh"
#include "ggml-cuda/solve_tri.cuh"
#include "ggml-cuda/tri.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/fill.cuh"
#include "ggml-cuda/lightning-indexer.cuh"
#include "ggml.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cinttypes>
#include <condition_variable>
#include <cstring>
#include <cstddef>
#include <cstdint>
#include <cfloat>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <vector>

// Measurement-only gate for MMVQ fusion paths that are disabled in this fork.
// Default remains OFF so production behavior is unchanged.  The calibration
// suite enables this only inside test-backend-ops and validates against CPU.
static bool ggml_cuda_h200_mmvq_validation_marker() {
    const char * path = std::getenv("GGML_CUDA_MMVQ_FUSION_VALIDATED");
    if (!path || !*path) path = "/var/lib/llm-serve/h200-mmvq-fusion.validated";
    FILE * f = std::fopen(path, "rb");
    if (!f) return false;
    char buf[160] = {};
    const size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
    std::fclose(f);
    return n > 0 && (std::strstr(buf, "GLM-5.2") || std::strstr(buf, "glm52")) &&
           (std::strstr(buf, "H200") || std::strstr(buf, "sm90"));
}

static bool ggml_cuda_mmvq_fusion_bench_enabled() {
    // Primitive microbench mode deliberately bypasses the production marker.
    if (const char * e = std::getenv("GGML_CUDA_MMVQ_FUSION_BENCH"); e && *e) return std::atoi(e) != 0;
    const char * e = std::getenv("GGML_CUDA_MMVQ_FUSION");
    if (!e || !*e || std::atoi(e) == 0) return false;
    if (const char * force = std::getenv("GGML_CUDA_MMVQ_FUSION_FORCE"); force && std::atoi(force) != 0) return true;
    const bool ok = ggml_cuda_h200_mmvq_validation_marker();
    if (!ok) {
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true)) {
            GGML_LOG_WARN("H200 MMVQ scheduler fusion requested but validation marker is absent; staying fail-closed\n");
        }
    }
    return ok;
}

static_assert(sizeof(half) == sizeof(ggml_fp16_t), "wrong fp16 size");

#define GGML_LOG_WARN_ONCE(str) \
    { static std::once_flag warn_flag; std::call_once(warn_flag, []() { GGML_LOG_WARN(str); }); }

[[noreturn]]
void ggml_cuda_error(const char * stmt, const char * func, const char * file, int line, const char * msg) {
    int id = -1; // in case cudaGetDevice fails
    (void)cudaGetDevice(&id);

    GGML_LOG_ERROR(GGML_CUDA_NAME " error: %s\n", msg);
    GGML_LOG_ERROR("  current device: %d, in function %s at %s:%d\n", id, func, file, line);
    GGML_LOG_ERROR("  %s\n", stmt);
    // abort with GGML_ABORT to get a stack trace
    GGML_ABORT(GGML_CUDA_NAME " error");
}

// map a (possibly virtual) device id to the physical CUDA device that backs it
static int ggml_cuda_get_physical_device(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    GGML_ASSERT(device >= 0 && device < info.device_count);
    return info.devices[device].physical_device;
}

// this is faster on Windows
// probably because the Windows CUDA libraries forget to make this check before invoking the drivers
void ggml_cuda_set_device(int device) {
    // translate the (possibly virtual) device id to the physical CUDA device that backs it
    const int physical_device = ggml_cuda_get_physical_device(device);

    int current_device;
    CUDA_CHECK(cudaGetDevice(&current_device));

    if (physical_device == current_device) {
        return;
    }

    CUDA_CHECK(cudaSetDevice(physical_device));
}

int ggml_cuda_get_device() {
    int id;
    CUDA_CHECK(cudaGetDevice(&id));
    return id;
}

static cudaError_t ggml_cuda_device_malloc(void ** ptr, size_t size, int device) {
    ggml_cuda_set_device(device);
    cudaError_t err;
    if (getenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY") != nullptr) {
        err = cudaMallocManaged(ptr, size);
#if defined(GGML_USE_HIP)
        if (err == hipSuccess) {
            // hipMemAdviseSetCoarseGrain is an optional performance hint;
            // ignore errors (e.g. hipErrorInvalidValue on some APU/iGPU configs).
            (void)cudaMemAdvise(*ptr, size, hipMemAdviseSetCoarseGrain, device);
            (void)hipGetLastError(); // clear any error
        }

        // fall back to cudaMalloc if not supported (e.g. on Windows)
        if (err == hipErrorNotSupported) {
            static bool warned_unsupported = false;
            if (!warned_unsupported) {
                GGML_LOG_WARN("hipMallocManaged unsupported, falling back to hipMalloc.\n");
                warned_unsupported = true;
            }

            err = cudaMalloc(ptr, size);
        }
#endif // defined(GGML_USE_HIP)
    } else {
        err = cudaMalloc(ptr, size);
    }
    return err;
}

#if defined(GGML_USE_HIP)
static int ggml_cuda_parse_id(char devName[]) {
    // A list of possible Target IDs can be found under the rocclr/clr repo in device.cpp
    // these values are not stable so this is susceptible to breakage
    // https://github.com/ROCm/clr/blob/amd-staging/rocclr/device/device.cpp
    int archMajor = 0x0;
    int archMinor = 0x0;
    int archNum = GGML_CUDA_CC_OFFSET_AMD;
    int archLen = strlen(devName);
    char archName[archLen + 1];

    // strip leading 'gfx' while copying into our buffer
    if (archLen > 3) {
        strcpy(archName, &devName[3]);
        archLen -= 3;
    }

    // trim trailing :xnack- or :sramecc- statuses
    archLen = strcspn(archName, ":");
    archName[archLen] = '\0';

    // tease out the version information
    if (archLen > 8) {
        // versions labeled generic use '-' as delimiter
        // strip the trailing "-generic" then iterate through what remains
        if ((strstr(archName, "-generic"))) {
            archName[archLen - 8] = '\0';
            char * pch;
            if ((pch = strtok(archName, "-"))) {
                archMajor = (int)strtoul(pch, 0, 16);
                if ((pch = strtok(NULL, "-"))) {
                    archMinor = 0x10 * (int)strtoul(pch, 0, 16);
                }
            }
        }
    } else if (archLen >= 3) {
        // last two digits should be the minor * 0x10 + stepping
        archMinor = (int)strtoul(&archName[archLen - 2], 0, 16);
        archName[archLen - 2] = '\0';

        // only the major version remains
        archMajor = (int)strtoul(archName, 0, 16);
    }
    archNum += archMajor * 0x100;
    archNum += archMinor;
    return archNum;
}
#endif // defined(GGML_USE_HIP)

static ggml_cuda_device_info ggml_cuda_init() {
    ggml_cuda_device_info info = {};

    cudaError_t err = cudaGetDeviceCount(&info.physical_device_count);
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: failed to initialize " GGML_CUDA_NAME ": %s\n", __func__, cudaGetErrorString(err));
        return info;
    }

    GGML_ASSERT(info.physical_device_count <= GGML_CUDA_MAX_DEVICES);

    // by default expose exactly the physical devices; GGML_CUDA_DEVICES can request a different
    // number of (virtual) devices to emulate multi-GPU systems on a machine with fewer GPUs
    info.device_count = info.physical_device_count;

    const char * devices_env = getenv("GGML_CUDA_DEVICES");
    if (devices_env != nullptr && info.physical_device_count > 0) {
        const int requested = atoi(devices_env);
        if (requested > 0) {
            info.device_count = requested;
        } else {
            GGML_LOG_WARN("%s: ignoring invalid GGML_CUDA_DEVICES=\"%s\"\n", __func__, devices_env);
        }
    }

    if (info.device_count > GGML_CUDA_MAX_DEVICES) {
        GGML_LOG_WARN("%s: requested %d devices, clamping to GGML_CUDA_MAX_DEVICES=%d\n",
                      __func__, info.device_count, GGML_CUDA_MAX_DEVICES);
        info.device_count = GGML_CUDA_MAX_DEVICES;
    }

    // map each (virtual) device to a backing physical device (round-robin), assign each its index
    // among the (virtual) devices sharing that physical GPU, and store the per-physical share count
    int physical_share_count[GGML_CUDA_MAX_DEVICES] = {};
    GGML_ASSERT(info.device_count == 0 || info.physical_device_count > 0);
    for (int id = 0; id < info.device_count; ++id) {
        info.devices[id].physical_device = id % info.physical_device_count;
        info.devices[id].virtual_index  = physical_share_count[info.devices[id].physical_device]++;
    }

    int64_t total_vram = 0;
    for (int id = 0; id < info.physical_device_count; ++id) {
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, id));
        total_vram += prop.totalGlobalMem;
    }
    GGML_LOG_INFO("%s: found %d " GGML_CUDA_NAME " devices (Total VRAM: %zu MiB):\n",
                  __func__, info.physical_device_count, (size_t)(total_vram / (1024 * 1024)));
    if (info.device_count != info.physical_device_count) {
        GGML_LOG_INFO("%s: emulating %d virtual device(s) on %d physical device(s) (GGML_CUDA_DEVICES)\n",
                      __func__, info.device_count, info.physical_device_count);
    }
    total_vram = 0;

    std::vector<std::pair<int, std::string>> turing_devices_without_mma;
    for (int id = 0; id < info.device_count; ++id) {
        const int physical_id = info.devices[id].physical_device;

        int device_vmm = 0;

#if defined(GGML_USE_VMM)
        CUdevice device;
        CU_CHECK(cuDeviceGet(&device, physical_id));
        CU_CHECK(cuDeviceGetAttribute(&device_vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, device));

        if (device_vmm) {
            CUmemAllocationProp alloc_prop = {};
            alloc_prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            alloc_prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            alloc_prop.location.id = physical_id;
            CU_CHECK(cuMemGetAllocationGranularity(&info.devices[id].vmm_granularity, &alloc_prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
        }
#endif // defined(GGML_USE_VMM)
        info.devices[id].vmm = !!device_vmm;

        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, physical_id));

        // a virtual device owns only a share of its physical GPU's memory; report that share so the
        // logged per-device VRAM sums to the physical total above.
        GGML_ASSERT(physical_share_count[physical_id] > 0);
        info.devices[id].physical_share_count = physical_share_count[physical_id];
        const size_t device_vram = prop.totalGlobalMem / info.devices[id].physical_share_count;
        const size_t device_vram_mib = device_vram / (1024 * 1024);

        info.default_tensor_split[id] = total_vram;
        total_vram += device_vram;
#if defined(GGML_USE_HIP)
        info.devices[id].integrated = prop.integrated;
#else
        info.devices[id].integrated = false; // Temporarily disabled due to issues with corrupted output (e.g. #15034)
#endif
        info.devices[id].nsm        = prop.multiProcessorCount;
        info.devices[id].smpb       = prop.sharedMemPerBlock;
        info.devices[id].warp_size  = prop.warpSize;

#ifndef GGML_USE_MUSA
        int supports_coop_launch = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&supports_coop_launch, cudaDevAttrCooperativeLaunch, physical_id));
        info.devices[id].supports_cooperative_launch = !!supports_coop_launch;
#else
        info.devices[id].supports_cooperative_launch = false;
#endif // !(GGML_USE_MUSA)

#if defined(GGML_USE_HIP)
        info.devices[id].smpbo = prop.sharedMemPerBlock;

        info.devices[id].cc = ggml_cuda_parse_id(prop.gcnArchName);
        if ((info.devices[id].cc & 0xff00) == 0x0) {
            GGML_LOG_WARN("invalid architecture ID received for device %d %s: %s  cc %d.%d\n",
                            id, prop.name, prop.gcnArchName, prop.major, prop.minor);

            // Fallback to prop.major and prop.minor
            if (prop.major > 0) {
                info.devices[id].cc = GGML_CUDA_CC_OFFSET_AMD + prop.major * 0x100;
                info.devices[id].cc += prop.minor * 0x10;
            }
        }
        GGML_LOG_INFO("  Device %d: %s, %s (0x%x), VMM: %s, Wave Size: %d, VRAM: %zu MiB\n",
                      id, prop.name, prop.gcnArchName, info.devices[id].cc & 0xffff,
                      device_vmm ? "yes" : "no", prop.warpSize,
                      device_vram_mib);
#elif defined(GGML_USE_MUSA)
        // FIXME: Ensure compatibility with varying warp sizes across different MUSA archs.
        info.devices[id].warp_size = 32;
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = GGML_CUDA_CC_OFFSET_MTHREADS + prop.major * 0x100;
        info.devices[id].cc += prop.minor * 0x10;
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
#else
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = 100*prop.major + 10*prop.minor;
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
        std::string device_name(prop.name);
        if (device_name == "NVIDIA GeForce MX450") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name == "NVIDIA GeForce MX550") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name.substr(0, 21) == "NVIDIA GeForce GTX 16") {
            turing_devices_without_mma.push_back({ id, device_name });
        }

        // Temporary performance fix:
        // Setting device scheduling strategy for iGPUs with cc121 to "spinning" to avoid delays in cuda synchronize calls.
        // TODO: Check for future drivers the default scheduling strategy and
        // remove this call again when cudaDeviceScheduleSpin is default.
        if (prop.major == 12 && prop.minor == 1) {
            CUDA_CHECK(cudaSetDevice(physical_id));
            CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceScheduleSpin));
        }

#endif  // defined(GGML_USE_HIP)
    }

    if (ggml_cuda_highest_compiled_arch(GGML_CUDA_CC_TURING) >= GGML_CUDA_CC_TURING && !turing_devices_without_mma.empty()) {
        GGML_LOG_INFO("The following devices will have suboptimal performance due to a lack of tensor cores:\n");
        for (size_t device_pos = 0; device_pos < turing_devices_without_mma.size(); device_pos++) {
            GGML_LOG_INFO(
                "  Device %d: %s\n", turing_devices_without_mma[device_pos].first, turing_devices_without_mma[device_pos].second.c_str());
        }
        GGML_LOG_INFO(
            "Consider compiling with CMAKE_CUDA_ARCHITECTURES=61-virtual;80-virtual and DGGML_CUDA_FORCE_MMQ to force the use of the Pascal code for Turing.\n");
    }

    for (int id = 0; id < info.device_count; ++id) {
        info.default_tensor_split[id] /= total_vram;
    }

    // configure logging to stdout
    // CUBLAS_CHECK(cublasLoggerConfigure(1, 1, 0, nullptr));

    if (getenv("GGML_CUDA_P2P") != nullptr) {
        for (int id = 0; id < info.physical_device_count; ++id) {
            CUDA_CHECK(cudaSetDevice(id));
            for (int id_other = 0; id_other < info.physical_device_count; ++id_other) {
                if (id == id_other) {
                    continue;
                }
                int can_access_peer;
                CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, id, id_other));
                if (can_access_peer) {
                    CUDA_CHECK(cudaDeviceEnablePeerAccess(id_other, 0));
                }
            }
        }
    }

    return info;
}

const ggml_cuda_device_info & ggml_cuda_info() {
    static ggml_cuda_device_info info = ggml_cuda_init();
    return info;
}

// #define DEBUG_CUDA_MALLOC

// buffer pool for cuda (legacy)
struct ggml_cuda_pool_leg : public ggml_cuda_pool {
    static const int MAX_BUFFERS = 256;

    int device;
    struct ggml_cuda_buffer {
        void * ptr = nullptr;
        size_t size = 0;
    };

    ggml_cuda_buffer buffer_pool[MAX_BUFFERS] = {};
    size_t pool_size = 0;

    explicit ggml_cuda_pool_leg(int device) :
        device(device) {
    }

    ~ggml_cuda_pool_leg() {
        clear_pool();
        GGML_ASSERT(pool_size == 0);
    }

    void clear_pool() {
        ggml_cuda_set_device(device);
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer & b = buffer_pool[i];
            if (b.ptr != nullptr) {
                CUDA_CHECK(cudaFree(b.ptr));
                pool_size -= b.size;
                b.ptr  = nullptr;
                b.size = 0;
            }
        }
    }

    void * alloc(size_t size, size_t * actual_size) override {
#ifdef DEBUG_CUDA_MALLOC
        int nnz = 0;
        size_t max_size = 0;
#endif
        size_t best_diff = 1ull << 36;
        int ibest = -1;
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer& b = buffer_pool[i];
            if (b.ptr != nullptr) {
#ifdef DEBUG_CUDA_MALLOC
                ++nnz;
                if (b.size > max_size) max_size = b.size;
#endif
                if (b.size >= size) {
                    size_t diff = b.size - size;
                    if (diff < best_diff) {
                        best_diff = diff;
                        ibest = i;
                        if (!best_diff) {
                            void * ptr = b.ptr;
                            *actual_size = b.size;
                            b.ptr = nullptr;
                            b.size = 0;
                            return ptr;
                        }
                    }
                }
            }
        }
        if (ibest >= 0) {
            ggml_cuda_buffer& b = buffer_pool[ibest];
            void * ptr = b.ptr;
            *actual_size = b.size;
            b.ptr = nullptr;
            b.size = 0;
            return ptr;
        }
        void * ptr;
        size_t look_ahead_size = (size_t) (1.05 * size);
        look_ahead_size = 256 * ((look_ahead_size + 255)/256);
        ggml_cuda_set_device(device);
        cudaError_t err = ggml_cuda_device_malloc(&ptr, look_ahead_size, device);
        if (err == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            const size_t cached_bytes = pool_size;
            GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: alloc of %.2f MiB failed, flushing %.2f MiB of cached buffers and retrying\n",
                           device, look_ahead_size/1024.0/1024.0, cached_bytes/1024.0/1024.0);
            CUDA_CHECK(cudaDeviceSynchronize());
            clear_pool();
            err = ggml_cuda_device_malloc(&ptr, look_ahead_size, device);
            if (err == cudaSuccess) {
                GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: retry succeeded\n", device);
            }
        }
        CUDA_CHECK(err);
        *actual_size = look_ahead_size;
        pool_size += look_ahead_size;
#ifdef DEBUG_CUDA_MALLOC
        GGML_LOG_INFO("%s[%d]: %d buffers, max_size = %u MB, pool_size = %u MB, requested %u MB\n", __func__, device, nnz,
                           (uint32_t)(max_size / 1024 / 1024), (uint32_t)(pool_size / 1024 / 1024), (uint32_t)(size / 1024 / 1024));
#endif
        return ptr;
    }

    void free(void * ptr, size_t size) override {
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer& b = buffer_pool[i];
            if (b.ptr == nullptr) {
                b.ptr = ptr;
                b.size = size;
                return;
            }
        }
        GGML_LOG_DEBUG(GGML_CUDA_NAME " buffer pool full, increase MAX_CUDA_BUFFERS\n");
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaFree(ptr));
        pool_size -= size;
    }
};

// pool with virtual memory
#if defined(GGML_USE_VMM)
struct ggml_cuda_pool_vmm : public ggml_cuda_pool {
    static const size_t CUDA_POOL_VMM_MAX_SIZE = 1ull << 35; // 32 GB

    int device;
    int physical_device;
    CUdeviceptr pool_addr = 0;
    size_t pool_used = 0;
    size_t pool_size = 0;
    size_t granularity;
#if defined(GGML_USE_HIP)
    std::vector<std::pair<CUdeviceptr, size_t>> mappings;
#endif

    explicit ggml_cuda_pool_vmm(int device) :
        device(device),
        physical_device(ggml_cuda_get_physical_device(device)),
        granularity(ggml_cuda_info().devices[device].vmm_granularity) {
    }

    ~ggml_cuda_pool_vmm() {
        if (pool_addr != 0) {
#if defined(GGML_USE_HIP)
            // Workaround for https://github.com/ROCm/ROCR-Runtime/issues/285
            for (std::pair<CUdeviceptr, size_t> & mapping : mappings) {
                CU_CHECK(cuMemUnmap(mapping.first, mapping.second));
            }
#else
            CU_CHECK(cuMemUnmap(pool_addr, pool_size));
#endif
            CU_CHECK(cuMemAddressFree(pool_addr, CUDA_POOL_VMM_MAX_SIZE));
        }
    }

    void * alloc(size_t size, size_t * actual_size) override {
        // round up the allocation size to the alignment to ensure that all allocations are aligned for all data types
        const size_t alignment = 128;
        size = alignment * ((size + alignment - 1) / alignment);

        size_t avail = pool_size - pool_used;

        if (size > avail) {
            // round up to the next multiple of the granularity
            size_t reserve_size = size - avail;
            reserve_size = granularity * ((reserve_size + granularity - 1) / granularity);

            GGML_ASSERT(pool_size + reserve_size <= CUDA_POOL_VMM_MAX_SIZE);

            // allocate more physical memory
            CUmemAllocationProp prop = {};
            prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            prop.location.id = physical_device;
            CUmemGenericAllocationHandle handle;
            CU_CHECK(cuMemCreate(&handle, reserve_size, &prop, 0));

            // reserve virtual address space (if not already reserved)
            if (pool_addr == 0) {
                CU_CHECK(cuMemAddressReserve(&pool_addr, CUDA_POOL_VMM_MAX_SIZE, 0, 0, 0));
            }

            // map at the end of the pool
            CUdeviceptr start_ptr = (CUdeviceptr)((char *)(pool_addr) + pool_size);
            CU_CHECK(cuMemMap(start_ptr, reserve_size, 0, handle, 0));
#if defined(GGML_USE_HIP)
            mappings.push_back({start_ptr, reserve_size});
#endif

            // the memory allocation handle is no longer needed after mapping
            CU_CHECK(cuMemRelease(handle));

            // VMM Bug fix for P2P access if GGML_CUDA_P2P is set, or if NCCL build
            bool use_peer_access = getenv("GGML_CUDA_P2P") != nullptr;
#if defined(GGML_USE_NCCL)
            use_peer_access = true;
#endif // defined(GGML_USE_NCCL)

            if (use_peer_access) {
                // NCCL implicitly enables peer access (cudaDeviceEnablePeerAccess), and
                // GGML_CUDA_P2P enables it explicitly. Unlike cudaMalloc buffers, VMM
                // allocations do not become peer-accessible from that alone, so access
                // must be granted explicitly here. With virtual devices, grant access
                // on the backing *physical* devices (deduplicated, since several
                // virtual devices can map to the same physical GPU).
                std::vector<CUmemAccessDesc> access_descs;
                bool physical_seen[GGML_CUDA_MAX_DEVICES] = {};
                const int device_count = ggml_cuda_info().device_count;
                for (int id = 0; id < device_count; ++id) {
                    const int id_physical = ggml_cuda_get_physical_device(id);
                    if (id_physical != physical_device) {
                        int can_access_peer = 0;
                        CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, id_physical, physical_device));
                        if (!can_access_peer) {
                            continue;
                        }
                    }
                    if (physical_seen[id_physical]) {
                        continue;
                    }
                    physical_seen[id_physical] = true;
                    CUmemAccessDesc access = {};
                    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                    access.location.id = id_physical;
                    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                    access_descs.push_back(access);
                }
                CU_CHECK(cuMemSetAccess(start_ptr, reserve_size, access_descs.data(), access_descs.size()));
            } else {
                // set access for non P2P
                CUmemAccessDesc access = {};
                access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                access.location.id = physical_device;
                access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                CU_CHECK(cuMemSetAccess(start_ptr, reserve_size, &access, 1));
            }

            // add to the pool
            pool_size += reserve_size;

            //printf("cuda pool[%d]: size increased to %llu MB (reserved %llu MB)\n",
            //       device, (unsigned long long) (pool_size/1024/1024),
            //       (unsigned long long) (reserve_size/1024/1024));
        }

        GGML_ASSERT(pool_addr != 0);

        void * ptr = (void *) ((CUdeviceptr)((char *)(pool_addr) + pool_used));
        *actual_size = size;
        pool_used += size;

#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: allocated %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        return ptr;
    }

    void free(void * ptr, size_t size) override {
#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: freed %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        pool_used -= size;

        // all deallocations must be in reverse order of the allocations
        GGML_ASSERT(ptr == (void *) ((char *)(pool_addr) + pool_used));
    }
};
#endif // defined(GGML_USE_VMM)

std::unique_ptr<ggml_cuda_pool> ggml_backend_cuda_context::new_pool_for_device(int                  device,
                                                                               [[maybe_unused]] int stream_no) {
#if defined(GGML_USE_VMM)
    if (ggml_cuda_info().devices[device].vmm) {
        return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_vmm(device));
    }
#endif // defined(GGML_USE_VMM)
    return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_leg(device));
}

// destroying a cuBLAS handle while a graph is being captured in a different thread can result in a CUDA error
// this lock is used to ensure that no cuBLAS handle is destroyed while a graph is being captured

static std::mutex ggml_cuda_lock;
static std::condition_variable ggml_cuda_lock_cv;
static std::atomic<int> ggml_cuda_lock_counter;

#if defined(GGML_CUDA_STRICT_IO) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
struct ggml_cuda_strict_io_initializer {
    ggml_cuda_strict_io_initializer() {
        const char * force_ptx = getenv("CUDA_FORCE_PTX_JIT");
        const char * force_jit = getenv("CUDA_FORCE_JIT");
        if ((force_ptx && atoi(force_ptx) != 0) || (force_jit && atoi(force_jit) != 0)) {
            GGML_ABORT("R4.4.6 strict CUDA: inherited CUDA_FORCE_*_JIT conflicts with resident mode");
        }
#if defined(_WIN32)
        _putenv_s("CUDA_MODULE_LOADING", "EAGER");
        _putenv_s("CUDA_MODULE_DATA_LOADING", "EAGER");
        _putenv_s("CUDA_DISABLE_PTX_JIT", "1");
        _putenv_s("CUDA_DISABLE_JIT", "1");
        _putenv_s("CUDA_CACHE_DISABLE", "1");
#else
        if (setenv("CUDA_MODULE_LOADING", "EAGER", 1) != 0 ||
            setenv("CUDA_MODULE_DATA_LOADING", "EAGER", 1) != 0 ||
            setenv("CUDA_DISABLE_PTX_JIT", "1", 1) != 0 ||
            setenv("CUDA_DISABLE_JIT", "1", 1) != 0 ||
            setenv("CUDA_CACHE_DISABLE", "1", 1) != 0) {
            GGML_ABORT("R4.4.6 strict CUDA: failed to establish eager/no-JIT environment");
        }
#endif
    }
};
// Dynamic-library initialization runs before callers can enter exported CUDA backend APIs.
static ggml_cuda_strict_io_initializer g_ggml_cuda_strict_io_initializer;
#endif

#if defined(GGML_CUDA_RESIDENT_GRAPHS)
static std::atomic<bool> g_ggml_cuda_graphs_frozen{false};
static std::atomic<uint64_t> g_ggml_cuda_graph_exec_created{0};
static std::atomic<uint64_t> g_ggml_cuda_graph_capture_started{0};
bool ggml_cuda_graphs_frozen() {
    return g_ggml_cuda_graphs_frozen.load(std::memory_order_acquire);
}

// Proc-address ABI: synchronize CUDA, report real post-warmup free VRAM, then freeze
// graph creation. Existing graph execs remain alive and reusable indefinitely.
static bool ggml_backend_cuda_resident_graphs_freeze(size_t * free_bytes, size_t * total_bytes) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    size_t min_free = SIZE_MAX;
    size_t total = 0;
    for (int id = 0; id < info.physical_device_count; ++id) {
        CUDA_CHECK(cudaSetDevice(id));
        CUDA_CHECK(cudaDeviceSynchronize());
        size_t f = 0, t = 0;
        CUDA_CHECK(cudaMemGetInfo(&f, &t));
        min_free = std::min(min_free, f);
        total = std::max(total, t);
    }
    if (min_free == SIZE_MAX) min_free = 0;
    const uint64_t graph_exec_created =
        g_ggml_cuda_graph_exec_created.load(std::memory_order_acquire);
    const uint64_t graph_capture_started =
        g_ggml_cuda_graph_capture_started.load(std::memory_order_acquire);

    // R4.5.2: zero GraphExecs is valid when warmup never actually entered
    // CUDA stream capture. Segmented MoE graphs may deliberately remain on
    // direct execution because their shapes did not repeat before READY.
    //
    // However, if capture really started, at least one GraphExec must have
    // been instantiated before READY. Otherwise fail closed.
    if (graph_exec_created == 0 && graph_capture_started != 0) {
        GGML_ABORT("R4.5.2 strict CUDA: capture started during warmup but no CUDA GraphExec was instantiated");
    }

    g_ggml_cuda_graphs_frozen.store(true, std::memory_order_release);
    if (free_bytes)  *free_bytes  = min_free;
    if (total_bytes) *total_bytes = total;

    GGML_LOG_INFO(
        "R4.5.2 resident CUDA graphs FROZEN: capture_started=%llu graph_exec_created=%llu "
        "post-warmup free=%.2f MiB total=%.2f MiB; future misses use direct execution\n",
        (unsigned long long) graph_capture_started,
        (unsigned long long) graph_exec_created,
        (double) min_free/(1ULL<<20),
        (double) total/(1ULL<<20));
    return true;
}
#endif

ggml_backend_cuda_context::~ggml_backend_cuda_context() {
    std::unique_lock<std::mutex> lock(ggml_cuda_lock);
    ggml_cuda_lock_cv.wait(lock, []{ return ggml_cuda_lock_counter.load(std::memory_order_relaxed) == 0; });

    if (copy_event != nullptr) {
        CUDA_CHECK(cudaEventDestroy(copy_event));
    }
    for (int i = 0; i < GGML_CUDA_MAX_DEVICES; ++i) {
        for (int j = 0; j < GGML_CUDA_MAX_STREAMS; ++j) {
            if (streams[i][j] != nullptr) {
                CUDA_CHECK(cudaStreamDestroy(streams[i][j]));
            }
        }
        if (cublas_handles[i] != nullptr) {
            CUBLAS_CHECK(cublasDestroy(cublas_handles[i]));
        }
    }
}


// cuda buffer

struct ggml_backend_cuda_buffer_context {
    int device;
    void * dev_ptr = nullptr;
    std::string name;

    ggml_backend_cuda_buffer_context(int device, void * dev_ptr) :
        device(device), dev_ptr(dev_ptr),
        name(GGML_CUDA_NAME + std::to_string(device)) {
    }

    ~ggml_backend_cuda_buffer_context() {
        CUDA_CHECK(cudaFree(dev_ptr));
    }
};

static void ggml_backend_cuda_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    delete ctx;
}

static bool ggml_backend_buffer_is_cuda(ggml_backend_buffer_t buffer) {
    return buffer->iface.free_buffer == ggml_backend_cuda_buffer_free_buffer;
}

static void * ggml_backend_cuda_buffer_get_base(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    return ctx->dev_ptr;
}

static enum ggml_status ggml_backend_cuda_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    if (tensor->view_src != NULL) {
        assert(tensor->view_src->buffer->buft == buffer->buft);
        return GGML_STATUS_SUCCESS;
    }

    if (ggml_is_quantized(tensor->type) && tensor->view_src == nullptr && ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        // initialize padding to 0 to avoid possible NaN values
        const size_t original_size = ggml_nbytes(tensor);
        const size_t padded_size = ggml_backend_buft_get_alloc_size(buffer->buft, tensor);

        if (padded_size > original_size) {
            ggml_cuda_set_device(ctx->device);
            CUDA_CHECK(cudaMemset((char *)tensor->data + original_size, 0, padded_size - original_size));
        }
    }
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cuda_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemsetAsync((char *) tensor->data + offset, value, size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor_2d(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpy2DAsync(
        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor_2d(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static bool ggml_backend_cuda_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    if (ggml_backend_buffer_is_cuda(src->buffer)) {
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src->buffer->context;
        ggml_backend_cuda_buffer_context * dst_ctx = (ggml_backend_cuda_buffer_context *)dst->buffer->context;
        // compare the backing physical devices: distinct virtual devices may share one physical GPU,
        // in which case a same-device copy (not a peer copy) is required
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(src), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_physical, src->data, src_physical, ggml_nbytes(src), cudaStreamPerThread));
#endif
        }
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        return true;
    }
    return false;

    GGML_UNUSED(buffer);
}

static void ggml_backend_cuda_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemsetAsync(ctx->dev_ptr, value, buffer->size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static const ggml_backend_buffer_i ggml_backend_cuda_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_cuda_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_cuda_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_cuda_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_cuda_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cuda_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cuda_buffer_get_tensor,
    /* .set_tensor_2d   = */ ggml_backend_cuda_buffer_set_tensor_2d,
    /* .get_tensor_2d   = */ ggml_backend_cuda_buffer_get_tensor_2d,
    /* .cpy_tensor      = */ ggml_backend_cuda_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cuda_buffer_clear,
    /* .reset           = */ NULL,
};

// cuda buffer type
struct ggml_backend_cuda_buffer_type_context {
    int device;
    std::string name;
};

static const char * ggml_backend_cuda_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_buffer_type_context * ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    return ctx->name.c_str();
}

static bool ggml_backend_buft_is_cuda(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_buffer_type_get_name;
}

static ggml_backend_buffer_t ggml_backend_cuda_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    ggml_cuda_set_device(buft_ctx->device);

    void * dev_ptr;
    cudaError_t err = ggml_cuda_device_malloc(&dev_ptr, size, buft_ctx->device);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_ERROR("%s: allocating %.2f MiB on device %d: cudaMalloc failed: %s\n", __func__, size / 1024.0 / 1024.0, buft_ctx->device, cudaGetErrorString(err));
        return nullptr;
    }

    ggml_backend_cuda_buffer_context * ctx = new ggml_backend_cuda_buffer_context(buft_ctx->device, dev_ptr);

    return ggml_backend_buffer_init(buft, ggml_backend_cuda_buffer_interface, ctx, size);
}

static size_t ggml_backend_cuda_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return 128;

    GGML_UNUSED(buft);
}

static size_t ggml_backend_cuda_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *) buft->context;

    size_t size = tensor->op == GGML_OP_FLASH_ATTN_EXT
        ? ggml_cuda_flash_attn_ext_get_alloc_size(buft_ctx->device, tensor)
        : ggml_nbytes(tensor);
    int64_t ne0 = tensor->ne[0];

    if (ggml_is_quantized(tensor->type)) {
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            GGML_ASSERT(tensor->nb[0] == ggml_element_size(tensor));
            size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }
    }

    return size;
}

static const ggml_backend_buffer_type_i ggml_backend_cuda_buffer_type_interface = {
    /* .get_name         = */ ggml_backend_cuda_buffer_type_get_name,
    /* .alloc_buffer     = */ ggml_backend_cuda_buffer_type_alloc_buffer,
    /* .get_alignment    = */ ggml_backend_cuda_buffer_type_get_alignment,
    /* .get_max_size     = */ NULL, // defaults to SIZE_MAX
    /* .get_alloc_size   = */ ggml_backend_cuda_buffer_type_get_alloc_size,
    /* .is_host          = */ NULL,
};

ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type(int device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    if (device >= ggml_backend_cuda_get_device_count()) {
        return nullptr;
    }

    static ggml_backend_buffer_type ggml_backend_cuda_buffer_types[GGML_CUDA_MAX_DEVICES];

    static bool ggml_backend_cuda_buffer_type_initialized = false;

    if (!ggml_backend_cuda_buffer_type_initialized) {
        for (int i = 0; i < ggml_backend_cuda_get_device_count(); i++) {
            ggml_backend_cuda_buffer_types[i] = {
                /* .iface    = */ ggml_backend_cuda_buffer_type_interface,
                /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), i),
                /* .context  = */ new ggml_backend_cuda_buffer_type_context{i, GGML_CUDA_NAME + std::to_string(i)},
            };
        }
        ggml_backend_cuda_buffer_type_initialized = true;
    }

    return &ggml_backend_cuda_buffer_types[device];
}

// Communication context for multi-GPU AllReduce during tensor parallelism.
//
// Created once per meta backend instance.  Resources for the selected mode
// (NCCL communicators or the internal AllReduce pipeline) are initialised
// eagerly during comm_init so any init failure surfaces at startup rather
// than mid-run.
struct ggml_backend_cuda_comm_context {
    using try_allreduce_fn = bool(*)(ggml_backend_cuda_comm_context *, struct ggml_tensor **);

    std::vector<ggml_backend_t> backends;
    std::vector<int>            dev_ids;

    // Set by the init chain (comm_init_{nccl, internal, none}) to one of
    // try_allreduce_{nccl, internal, butterfly}.  nccl needs `comms`,
    // internal needs `ar_pipeline`, butterfly needs nothing.  Per-call
    // failures return false; the meta backend's generic implementation then
    // handles that call.
    try_allreduce_fn            try_allreduce = nullptr;

    ggml_cuda_ar_pipeline *     ar_pipeline = nullptr;

#ifdef GGML_USE_NCCL
    std::vector<ncclComm_t>     comms;
#endif // GGML_USE_NCCL

    ~ggml_backend_cuda_comm_context() {
#ifdef GGML_USE_NCCL
        for (ncclComm_t comm : comms) {
            NCCL_CHECK(ncclCommDestroy(comm));
        }
#endif // GGML_USE_NCCL
        ggml_cuda_ar_pipeline_free(ar_pipeline);
    }
};

#ifdef GGML_USE_NCCL
// AllReduce via NCCL. Reduces as FP32 for small tensors and BF16 for large
// tensors (bandwidth-bound), then converts back to FP32.
static bool ggml_backend_cuda_comm_allreduce_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    const int64_t ne = ggml_nelements(tensors[0]);
    // FIXME the input of llm_graph_context::build_in_out_ids can produce a tensor with 0 elements if n_outputs == 0
    // This then causes a crash in this function
    if (ne == 0) {
        return true;
    }

    const size_t n_backends = comm_ctx->backends.size();

    for (size_t i = 0; i < n_backends; ++i) {
        GGML_ASSERT(tensors[i] != nullptr);
        GGML_ASSERT(ggml_nelements(tensors[i]) == ne);
        GGML_ASSERT(ggml_is_contiguously_allocated(tensors[i]));
    }

    // For small tensors, simply reduce them as FP32.
    // The following heuristic for how "small" a tensor should be is based on RTX 4090s connected via 16x PCIe 4.0.
    if ((n_backends <= 2 && ne < 32768) || (n_backends == 3 && ne < 131072) || (n_backends >= 4 && ne < 262144)) {
        for (size_t i = 0; i < n_backends; ++i) {
            if ((tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
                ggml_cuda_set_device(cuda_ctx->device);
                CUDA_CHECK(cudaMemsetAsync(tensors[i]->data, 0, ggml_nbytes(tensors[i]), cuda_ctx->stream()));
            }
        }
        NCCL_CHECK(ncclGroupStart());
        for (size_t i = 0; i < n_backends; ++i) {
            ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
            NCCL_CHECK(ncclAllReduce(tensors[i]->data, tensors[i]->data, ne, ncclFloat, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
        }
        NCCL_CHECK(ncclGroupEnd());
        return true;
    }

    // For large tensors it's faster to compress them to BF16 for the reduction:
    to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);
    to_fp32_cuda_t to_fp32 = ggml_get_to_fp32_cuda(GGML_TYPE_BF16);

    ggml_cuda_pool_alloc<nv_bfloat16> tmp[GGML_CUDA_MAX_DEVICES];
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        tmp[i].pool = &cuda_ctx->pool();
        tmp[i].alloc(ne);

        ggml_cuda_set_device(cuda_ctx->device);
        if (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) {
            to_bf16(tensors[i]->data, tmp[i].get(), ne, cuda_ctx->stream());
        } else {
            CUDA_CHECK(cudaMemsetAsync(tmp[i].get(), 0, ne * sizeof(nv_bfloat16), cuda_ctx->stream()));
        }
        CUDA_CHECK(cudaGetLastError());
    }

    NCCL_CHECK(ncclGroupStart());
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        NCCL_CHECK(ncclAllReduce(tmp[i].get(), tmp[i].get(), ne, ncclBfloat16, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
    }
    NCCL_CHECK(ncclGroupEnd());

    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;

        ggml_cuda_set_device(cuda_ctx->device);
        to_fp32(tmp[i].get(), (float *) tensors[i]->data, ne, cuda_ctx->stream());
        CUDA_CHECK(cudaGetLastError());
    }

    return true;
}
#endif // GGML_USE_NCCL

// Run the internal AR pipeline.  Returns false on unsupported / failed input
// -- the caller decides whether to abort (env-forced) or fall back silently.
static bool ggml_backend_cuda_comm_allreduce_internal(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    GGML_ASSERT(comm_ctx->ar_pipeline != nullptr);

    const size_t n_backends = comm_ctx->backends.size();
    GGML_ASSERT(n_backends == 2);
    GGML_ASSERT(tensors[0] != nullptr);

    const int64_t   ne   = ggml_nelements(tensors[0]);
    const ggml_type type = tensors[0]->type;

    if (type != GGML_TYPE_F32 && type != GGML_TYPE_F16 && type != GGML_TYPE_BF16) {
        GGML_LOG_DEBUG("%s: internal unsupported: type=%d\n", __func__, (int) type);
        return false;
    }

    if (ne == 0) {
        return true;
    }

    for (size_t i = 0; i < n_backends; ++i) {
        if (tensors[i] == nullptr) {
            GGML_LOG_ERROR("%s: internal failed: tensor[%zu] is null\n", __func__, i);
            return false;
        }
        if (ggml_nelements(tensors[i]) != ne || tensors[i]->type != type) {
            GGML_LOG_ERROR("%s: internal failed: tensor[%zu] ne=%" PRId64 " type=%d expected ne=%" PRId64 " type=%d\n",
                           __func__, i, ggml_nelements(tensors[i]), (int) tensors[i]->type, ne, (int) type);
            return false;
        }
        if (!ggml_is_contiguously_allocated(tensors[i])) {
            GGML_LOG_DEBUG("%s: internal unsupported: tensor[%zu] is not contiguously allocated: ne=%" PRId64 " nbytes=%zu packed=%zu type=%d\n",
                           __func__, i, ne, ggml_nbytes(tensors[i]),
                           (size_t) ne * ggml_type_size(type) / ggml_blck_size(type), (int) type);
            return false;
        }
        if (((uintptr_t) tensors[i]->data & 0xF) != 0) {
            GGML_LOG_DEBUG("%s: internal unsupported: tensor[%zu] data pointer is not 16-byte aligned: %p type=%d ne=%" PRId64 "\n",
                           __func__, i, tensors[i]->data, (int) type, ne);
            return false;
        }
        GGML_ASSERT((ggml_nbytes(tensors[i]) & 0xF) == 0);
    }

    return ggml_cuda_ar_allreduce(comm_ctx->ar_pipeline, comm_ctx->backends.data(), tensors);
}

// ---------------------------------------------------------------------------
// Per-call dispatch -- three variants, one per backend.  Each is set as
// comm_ctx->try_allreduce by the matching init step.  Per-call failure
// returns false; the meta backend's generic implementation handles that call.
// ---------------------------------------------------------------------------

#ifdef GGML_USE_NCCL
static bool ggml_backend_cuda_comm_try_allreduce_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    return ggml_backend_cuda_comm_allreduce_nccl(comm_ctx, tensors);
}
#endif // GGML_USE_NCCL

static bool ggml_backend_cuda_comm_try_allreduce_internal(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    return ggml_backend_cuda_comm_allreduce_internal(comm_ctx, tensors);
}

static bool ggml_backend_cuda_comm_try_allreduce_butterfly(
        ggml_backend_cuda_comm_context *, struct ggml_tensor **) {
    return false;
}

static void ggml_backend_cuda_comm_free(void * comm_ctx_v) {
    if (comm_ctx_v == nullptr) {
        return;
    }
    delete static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
}

// ---------------------------------------------------------------------------
// Init -- chained nccl -> internal -> none.  Each step tries to bring up its
// resource; on failure it warns and recurses into the next step.
// ---------------------------------------------------------------------------
static void ggml_backend_cuda_comm_init_none(ggml_backend_cuda_comm_context * ret) {
    ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_butterfly;
}

static void ggml_backend_cuda_comm_init_internal(ggml_backend_cuda_comm_context * ret) {
    ret->ar_pipeline = ggml_cuda_ar_pipeline_init(ret->dev_ids.data(), ret->dev_ids.size());
    if (ret->ar_pipeline) {
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_internal;
        return;
    }

    // Clear sticky CUDA error from the failed init.
    (void) cudaGetLastError();
    GGML_LOG_WARN("internal AllReduce init failed (n_devices != 2?); "
                  "falling back to meta-backend butterfly\n");
    ggml_backend_cuda_comm_init_none(ret);
}

static void ggml_backend_cuda_comm_init_nccl(ggml_backend_cuda_comm_context * ret) {
#ifdef GGML_USE_NCCL
    // Disabling NCCL path when CUDA virtual devices are in use since NCCL requires one distinct physical GPU per rank.
    const ggml_cuda_device_info & info = ggml_cuda_info();
    if (info.device_count > info.physical_device_count) {
        GGML_LOG_WARN("NCCL disabled: virtual devices in use; "
                      "falling back to internal AllReduce\n");
        ggml_backend_cuda_comm_init_internal(ret);
        return;
    }

    const size_t n = ret->dev_ids.size();
    ret->comms.resize(n);
    ncclResult_t rc = ncclCommInitAll(ret->comms.data(), (int) n, ret->dev_ids.data());
    if (rc == ncclSuccess) {
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_nccl;
        return;
    }

    ret->comms.clear();
    GGML_LOG_WARN("NCCL init failed (%s); falling back to internal AllReduce\n",
                  ncclGetErrorString(rc));
#else // GGML_USE_NCCL
#ifndef GGML_USE_HIP
    GGML_LOG_WARN("NCCL not compiled in; falling back to internal AllReduce.  "
                  "Recompile with -DGGML_CUDA_NCCL=ON for best multi-GPU performance.\n");
#endif // !GGML_USE_HIP
#endif // GGML_USE_NCCL

    ggml_backend_cuda_comm_init_internal(ret);
}

// Top-level init.  Picks one of the three init paths based on
// GGML_CUDA_ALLREDUCE (or the platform default) and lets the chain handle
// any fallback.  Unrecognised env values warn and fall through to the
// platform default.
static void * ggml_backend_cuda_comm_init(ggml_backend_t * backends, size_t n_backends) {
    for (size_t i = 0; i < n_backends; i++) {
        if (!ggml_backend_is_cuda(backends[i])) {
            return nullptr;
        }
    }

    auto * ret = new ggml_backend_cuda_comm_context;
    ret->backends.assign(backends, backends + n_backends);
    ret->dev_ids.reserve(n_backends);
    for (size_t i = 0; i < n_backends; i++) {
        ret->dev_ids.push_back(static_cast<ggml_backend_cuda_context *>(backends[i]->context)->device);
    }

    const char * env = getenv("GGML_CUDA_ALLREDUCE");
    if (!env) {
        // Platform default: Linux uses NCCL, otherwise (generally Windows) internal
#if defined(__linux__)
        ggml_backend_cuda_comm_init_nccl(ret);
#else
        ggml_backend_cuda_comm_init_internal(ret);
#endif // defined(__linux__)
    } else {
        std::string env_str(env);
        if (env_str == "nccl") {
            ggml_backend_cuda_comm_init_nccl(ret);
        } else if (env_str == "internal") {
            ggml_backend_cuda_comm_init_internal(ret);
        } else if (env_str == "none") {
            ggml_backend_cuda_comm_init_none(ret);
        } else {
            GGML_LOG_WARN("unknown GGML_CUDA_ALLREDUCE value: %s\n", env);
            ggml_backend_cuda_comm_init_none(ret);
        }
    }

    return ret;
}

// Top-level dispatch -- calls the function pointer chosen by comm_init.
// Returns false to let the meta-backend's butterfly run.
static bool ggml_backend_cuda_comm_allreduce_tensor(void * comm_ctx_v, struct ggml_tensor ** tensors) {
    if (comm_ctx_v == nullptr) {
        return false;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    return comm_ctx->try_allreduce(comm_ctx, tensors);
}

// host buffer type

static const char * ggml_backend_cuda_host_buffer_type_name(ggml_backend_buffer_type_t buft) {
    return GGML_CUDA_NAME "_Host";

    GGML_UNUSED(buft);
}

static bool ggml_backend_buft_is_cuda_host(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
}

static void ggml_backend_cuda_host_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    CUDA_CHECK(cudaFreeHost(buffer->context));
}

static void * ggml_cuda_host_malloc(size_t size) {
    if (getenv("GGML_CUDA_NO_PINNED") != nullptr) {
        return nullptr;
    }

    void * ptr = nullptr;
    cudaError_t err = cudaMallocHost((void **) &ptr, size);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_DEBUG("%s: failed to allocate %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return nullptr;
    }

    return ptr;
}

static ggml_backend_buffer_t ggml_backend_cuda_host_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    void * ptr = ggml_cuda_host_malloc(size);

    if (ptr == nullptr) {
        // fallback to cpu buffer
        return ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
    }

    ggml_backend_buffer_t buffer = ggml_backend_cpu_buffer_from_ptr(ptr, size);
    buffer->buft = buft;
    buffer->iface.free_buffer = ggml_backend_cuda_host_buffer_free_buffer;

    return buffer;
}

ggml_backend_buffer_type_t ggml_backend_cuda_host_buffer_type() {
    static struct ggml_backend_buffer_type ggml_backend_cuda_buffer_type_host = {
        /* .iface    = */ {
            /* .get_name         = */ ggml_backend_cuda_host_buffer_type_name,
            /* .alloc_buffer     = */ ggml_backend_cuda_host_buffer_type_alloc_buffer,
            /* .get_alignment    = */ ggml_backend_cpu_buffer_type()->iface.get_alignment,
            /* .get_max_size     = */ NULL, // defaults to SIZE_MAX
            /* .get_alloc_size   = */ ggml_backend_cpu_buffer_type()->iface.get_alloc_size,
            /* .is_host          = */ ggml_backend_cpu_buffer_type()->iface.is_host,
        },
        /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), 0),
        /* .context  = */ nullptr,
    };

    return &ggml_backend_cuda_buffer_type_host;
}

//static bool ggml_backend_buffer_is_cuda_host(ggml_backend_buffer_t buffer) {
//    return buffer->buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
//}

/// kernels

typedef void (*ggml_cuda_op_mul_mat_t)(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);

static __global__ void k_compute_batched_ptrs(
        const void * src0_as_f16, const void * src1_as_f16, char * dst,
        const void ** ptrs_src, void ** ptrs_dst,
        int64_t ne12, int64_t ne13,
        int64_t ne23,
        size_t  nb02, size_t  nb03,
        size_t  nb12, size_t  nb13,
        size_t  nbd2, size_t  nbd3,
        int64_t r2,   int64_t r3) {
    const int64_t i13 = blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t i12 = blockIdx.y * blockDim.y + threadIdx.y;

    if (i13 >= ne13 || i12 >= ne12) {
        return;
    }

    const int64_t i03 = i13 / r3;
    const int64_t i02 = i12 / r2;

    ptrs_src[0*ne23 + i12 + i13*ne12] = (const char *) src0_as_f16 + i02*nb02 + i03*nb03;
    ptrs_src[1*ne23 + i12 + i13*ne12] = (const char *) src1_as_f16 + i12*nb12 + i13*nb13;
    ptrs_dst[0*ne23 + i12 + i13*ne12] = (      char *)         dst + i12*nbd2 + i13*nbd3;
}

// Type traits for mapping ggml types to CUDA/cuBLAS types
template<ggml_type T>
struct batched_mul_mat_traits;

template<>
struct batched_mul_mat_traits<GGML_TYPE_F32> {
    using cuda_type = float;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_32F;
    static inline const ggml_type ggml_type_val = GGML_TYPE_F32;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp32_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp32_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_BF16> {
    using cuda_type = nv_bfloat16;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_16BF;
    static inline const ggml_type ggml_type_val = GGML_TYPE_BF16;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_bf16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_bf16_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_F16> {
    using cuda_type = half;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_16F;
    static inline const cudaDataType_t data_type = CUDA_R_16F;
    static inline const ggml_type ggml_type_val = GGML_TYPE_F16;
    static inline const half alpha = 1.0;
    static inline const half beta = 0.0;
    static inline const void* get_alpha() { static const half val = alpha; return &val; }
    static inline const void* get_beta() { static const half val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp16_nc_cuda(src_type); }
};

template<ggml_type compute_type>
static void ggml_cuda_mul_mat_cublas_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    using traits = batched_mul_mat_traits<compute_type>;
    using cuda_t = typename traits::cuda_type;

    GGML_ASSERT(ggml_is_contiguous(dst));

    // Byte offsets and tensor dimensions are currently used in an inconsistent way for dst.
    // As long as dst is contiguous this does not matter though.

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t ne_dst = ggml_nelements(dst);
    cudaStream_t main_stream = ctx.stream();
    CUBLAS_CHECK(cublasSetStream(ctx.cublas_handle(), main_stream));

    const size_t src0_ts = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == src0_ts);
    int64_t s01 = nb01 / src0_ts;
    int64_t s02 = nb02 / src0_ts;
    int64_t s03 = nb03 / src0_ts;

    const size_t src1_ts = ggml_type_size(src1->type);
    GGML_ASSERT(nb10 == src1_ts);
    int64_t s11 = nb11 / src1_ts;
    int64_t s12 = nb12 / src1_ts;
    int64_t s13 = nb13 / src1_ts;

    float * dst_ddf = (float *) dst->data;

    const cuda_t * src0_ptr = nullptr;
    const cuda_t * src1_ptr = nullptr;

    ggml_cuda_pool_alloc<cuda_t> src0_alloc(ctx.pool());
    ggml_cuda_pool_alloc<cuda_t> src1_alloc(ctx.pool());

    bool is_src0_cont_2 = ggml_is_contiguous_2(src0);
    bool is_src1_cont_2 = ggml_is_contiguous_2(src1);

    if (src0->type == compute_type) {
        src0_ptr = (const cuda_t *) src0->data;
    } else {
        src0_alloc.alloc(ggml_nelements(src0));

        if (ggml_is_contiguously_allocated(src0)) {
            const auto convert_func = traits::convert(src0->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src0->data, src0_alloc.get(), ggml_nelements(src0), main_stream);
            const size_t src0_bs = ggml_blck_size(src0->type);
            s01 *= src0_bs;
            s02 *= src0_bs;
            s03 *= src0_bs;
        } else {
            const auto convert_func = traits::convert_nc(src0->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src0->data, src0_alloc.get(), ne00, ne01, ne02, ne03, s01, s02, s03, main_stream);
            s01 = ne00;
            s02 = ne01*s01;
            s03 = ne02*s02;
            is_src0_cont_2 = true;
        }
        src0_ptr = src0_alloc.get();
    }

    if (src1->type == compute_type) {
        src1_ptr = (const cuda_t *) src1->data;
    } else {
        src1_alloc.alloc(ggml_nelements(src1));

        if (ggml_is_contiguously_allocated(src1)) {
            const auto convert_func = traits::convert(src1->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src1->data, src1_alloc.get(), ggml_nelements(src1), main_stream);
            const size_t src1_bs = ggml_blck_size(src1->type);
            s11 *= src1_bs;
            s12 *= src1_bs;
            s13 *= src1_bs;
        } else {
            const auto convert_func = traits::convert_nc(src1->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src1->data, src1_alloc.get(), ne10, ne11, ne12, ne13, s11, s12, s13, main_stream);
            s11 = ne10;
            s12 = ne11*s11;
            s13 = ne12*s12;
            is_src1_cont_2 = true;
        }
        src1_ptr = src1_alloc.get();
    }

    ggml_cuda_pool_alloc<cuda_t> dst_temp(ctx.pool());
    char * dst_ptr;
    size_t nbd2 = dst->nb[2];
    size_t nbd3 = dst->nb[3];

    cublasComputeType_t cu_compute_type = traits::compute_type;
    cudaDataType_t cu_data_type = traits::data_type;
    cudaDataType_t cu_data_type_a = traits::data_type;
    cudaDataType_t cu_data_type_b = traits::data_type;
    const void * alpha = traits::get_alpha();
    const void * beta = traits::get_beta();

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    bool prefer_f32_output = false;
    if (compute_type == GGML_TYPE_F16) {
        prefer_f32_output = cc == GGML_CUDA_CC_VOLTA || GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_CDNA(cc);
    } else if (compute_type == GGML_TYPE_BF16) {
        prefer_f32_output = !GGML_CUDA_CC_IS_RDNA3(cc) && !GGML_CUDA_CC_IS_CDNA(cc);
    }

    if (prefer_f32_output) {
        dst_ptr = (char *) dst_ddf;
        cu_compute_type = batched_mul_mat_traits<GGML_TYPE_F32>::compute_type;
        cu_data_type = batched_mul_mat_traits<GGML_TYPE_F32>::data_type;
        alpha = batched_mul_mat_traits<GGML_TYPE_F32>::get_alpha();
        beta = batched_mul_mat_traits<GGML_TYPE_F32>::get_beta();
    } else {
        if constexpr (compute_type == GGML_TYPE_F32) {
            dst_ptr = (char *) dst_ddf;  // Direct F32 output
        } else {
            dst_ptr = (char *) dst_temp.alloc(ne_dst);
            nbd2 /= sizeof(float) / sizeof(cuda_t);
            nbd3 /= sizeof(float) / sizeof(cuda_t);
        }
    }

    GGML_ASSERT(ne12 % ne02 == 0);
    GGML_ASSERT(ne13 % ne03 == 0);

    // broadcast factors
    const int64_t r2 = ne12/ne02;
    const int64_t r3 = ne13/ne03;

    // Theoretically cublasGemmStridedBatchedEx would always work, even for a single matrix.
    // However, for some old NVIDIA and AMD GPUs the strided/Ex GEMM is much slower,
    //     probably because the internal kernel selection logic is suboptimal.
    if (compute_type == GGML_TYPE_F32 && ne12 == 1 && ne13 == 1) {
        CUBLAS_CHECK(
            cublasSgemm(ctx.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    (const float *) alpha, (const float *) src0_ptr, s01,
                                           (const float *) src1_ptr, s11,
                    (const float *) beta,  (float       *)  dst_ptr, ne0));
    } else if (ne12 == 1 && ne13 == 1) {
        CUBLAS_CHECK(
            cublasGemmEx(ctx.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    alpha, src0_ptr, cu_data_type_a, s01,
                           src1_ptr, cu_data_type_b, s11,
                    beta,   dst_ptr, cu_data_type,   ne0,
                    cu_compute_type,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else if (r2 == 1 && r3 == 1 && is_src0_cont_2 && is_src1_cont_2) {
        // with a [0, 2, 1, 3] perm. and ne02==1 the matrix strides need to be determined from dim 3:
        const int64_t sma = ne02 == 1 ? s03 : s02;
        const int64_t smb = ne12 == 1 ? s13 : s12;

        // there is no broadcast and src0, src1 are contiguous across dims 2, 3
        // use cublasGemmStridedBatchedEx
        CUBLAS_CHECK(
        cublasGemmStridedBatchedEx(ctx.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, src0_ptr, cu_data_type_a, s01, sma,     // strideA
                       src1_ptr, cu_data_type_b, s11, smb,     // strideB
                beta,   dst_ptr, cu_data_type,   ne0, ne1*ne0, // strideC
                ne12*ne13,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else {
        // use cublasGemmBatchedEx
        const int64_t ne23 = ne12*ne13;

        ggml_cuda_pool_alloc<const void *> ptrs_src(ctx.pool(), 2*ne23);
        ggml_cuda_pool_alloc<      void *> ptrs_dst(ctx.pool(), 1*ne23);

        const size_t src_type_size = sizeof(cuda_t);

        const int threads_x = 16;
        const int threads_y = 16;
        const dim3 block_dims(threads_x, threads_y);

        const dim3 grid_dims(
            (ne13 + threads_x - 1) / threads_x,
            (ne12 + threads_y - 1) / threads_y
        );
        k_compute_batched_ptrs<<<grid_dims, block_dims, 0, main_stream>>>(
                src0_ptr, src1_ptr, dst_ptr,
                ptrs_src.get(), ptrs_dst.get(),
                ne12, ne13,
                ne23,
                s02*src_type_size, s03*src_type_size,
                s12*src_type_size, s13*src_type_size,
                nbd2, nbd3,
                r2, r3);

        CUDA_CHECK(cudaGetLastError());

        CUBLAS_CHECK(
        cublasGemmBatchedEx(ctx.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, (const void **) (ptrs_src.get() + 0*ne23), cu_data_type_a, s01,
                       (const void **) (ptrs_src.get() + 1*ne23), cu_data_type_b, s11,
                beta,  (      void **) (ptrs_dst.get() + 0*ne23), cu_data_type,   ne0,
                ne23,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    // Convert output back to F32 if needed
    if (cu_data_type != CUDA_R_32F) {
        const to_fp32_cuda_t to_fp32_cuda = ggml_get_to_fp32_cuda(traits::ggml_type_val);
        to_fp32_cuda(dst_temp.get(), dst_ddf, ne_dst, main_stream);
    }
}

static void ggml_cuda_mul_mat_cublas(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_type compute_type = src0->type;
    if (compute_type == GGML_TYPE_F8_E4M3 || compute_type == GGML_TYPE_F8_E5M2) {
        // Native FP8 storage falls back through BF16 on hardware/shape paths not
        // accepted by DeepGEMM. This keeps correctness without pretending F8 is
        // one of ggml's integer quantized formats.
        compute_type = ggml_cuda_info().devices[ctx.device].cc >= GGML_CUDA_CC_AMPERE ? GGML_TYPE_BF16 : GGML_TYPE_F16;
    } else if (ggml_is_quantized(compute_type)) {
        compute_type = fast_fp16_hardware_available(ggml_cuda_info().devices[ctx.device].cc) ? GGML_TYPE_F16 : GGML_TYPE_F32;
    } else if (compute_type == GGML_TYPE_F16 && !fast_fp16_hardware_available(ggml_cuda_info().devices[ctx.device].cc)) {
        compute_type = GGML_TYPE_F32;
    }
    if (dst->op_params[0] == GGML_PREC_F32) {
        compute_type = GGML_TYPE_F32;
    }

    const char * env_c = getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE");
    if (env_c != nullptr) {
        std::string env_cpp = env_c;
        for (char & c : env_cpp) {
            c = std::tolower(c);
        }
        if (env_cpp == "f32" || env_cpp == "fp32") {
            compute_type = GGML_TYPE_F32;
        } else if (env_cpp == "f16" || env_cpp == "fp16") {
            compute_type = GGML_TYPE_F16;
        } else if (env_cpp == "bf16") {
            compute_type = GGML_TYPE_BF16;
        } else if (env_cpp != "auto") {
            GGML_LOG_WARN("%s: unknown value for GGML_CUDA_CUBLAS_COMPUTE_TYPE: %s", __func__, env_cpp.c_str());
        }
    }

    switch (compute_type) {
        case GGML_TYPE_F32:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>(ctx, src0, src1, dst);
            break;
        case GGML_TYPE_BF16:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_BF16>(ctx, src0, src1, dst);
            break;
        case GGML_TYPE_F16:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F16>(ctx, src0, src1, dst);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

static bool ggml_cuda_should_fuse_mul_mat(const ggml_tensor * ffn_up,
                                          const ggml_tensor * ffn_gate,
                                          const ggml_tensor * glu,
                                          const ggml_tensor * ffn_up_bias = nullptr,
                                          const ggml_tensor * ffn_gate_bias = nullptr,
                                          const ggml_tensor * ffn_up_scale = nullptr,
                                          const ggml_tensor * ffn_gate_scale = nullptr) {
    const bool has_bias = ffn_up_bias != nullptr || ffn_gate_bias != nullptr;
    const bool has_scale = ffn_up_scale != nullptr || ffn_gate_scale != nullptr;

    if (has_bias && (!ffn_up_bias || !ffn_gate_bias)) {
        return false;
    }
    if (has_scale && (!ffn_up_scale || !ffn_gate_scale)) {
        return false;
    }

    const bool is_mul_mat     = ffn_up->op == GGML_OP_MUL_MAT     && ffn_gate->op == GGML_OP_MUL_MAT     && glu->op == GGML_OP_GLU;
    const bool is_mul_mat_id  = ffn_up->op == GGML_OP_MUL_MAT_ID  && ffn_gate->op == GGML_OP_MUL_MAT_ID  && glu->op == GGML_OP_GLU;

    GGML_ASSERT(ffn_up && ffn_gate && glu);

    if (!is_mul_mat && !is_mul_mat_id) {
        return false;
    }

    // GCN-repacked weights cannot go through the fused gate/up kernels
    // because the repacked layout is incompatible with the fused kernel's
    // memory access pattern. Fall back to separate MUL_MAT + GLU.
    if (ffn_up->src[0]->buffer && ggml_backend_buft_is_cuda_repack(ffn_up->src[0]->buffer->buft)) {
        return false;
    }
    if (ffn_gate->src[0]->buffer && ggml_backend_buft_is_cuda_repack(ffn_gate->src[0]->buffer->buft)) {
        return false;
    }

    const ggml_op expected_bias_op = is_mul_mat ? GGML_OP_ADD : GGML_OP_ADD_ID;
    const ggml_tensor * ffn_up_bias_src   = has_scale ? ffn_up_scale   : ffn_up;
    const ggml_tensor * ffn_gate_bias_src = has_scale ? ffn_gate_scale : ffn_gate;
    const ggml_tensor * ffn_up_out        = has_bias ? ffn_up_bias     : ffn_up_bias_src;
    const ggml_tensor * ffn_gate_out      = has_bias ? ffn_gate_bias   : ffn_gate_bias_src;

    if (glu->src[0] != ffn_gate_out || glu->src[1] != ffn_up_out) {
        return false;
    }

    if (has_scale) {
        if (ffn_up_scale->op != GGML_OP_MUL || ffn_gate_scale->op != GGML_OP_MUL) {
            return false;
        }
        const bool up_has_mm   = ffn_up_scale->src[0] == ffn_up || ffn_up_scale->src[1] == ffn_up;
        const bool gate_has_mm = ffn_gate_scale->src[0] == ffn_gate || ffn_gate_scale->src[1] == ffn_gate;
        if (!up_has_mm || !gate_has_mm) {
            return false;
        }
    }

    if (has_bias) {
        if (ffn_up_bias->op != expected_bias_op || ffn_gate_bias->op != expected_bias_op) {
            return false;
        }

        if (expected_bias_op == GGML_OP_ADD) {
            const bool up_has_mul   = ffn_up_bias->src[0] == ffn_up_bias_src || ffn_up_bias->src[1] == ffn_up_bias_src;
            const bool gate_has_mul = ffn_gate_bias->src[0] == ffn_gate_bias_src || ffn_gate_bias->src[1] == ffn_gate_bias_src;
            if (!up_has_mul || !gate_has_mul) {
                return false;
            }
        } else { // GGML_OP_ADD_ID
            if (ffn_up_bias->src[0] != ffn_up_bias_src || ffn_gate_bias->src[0] != ffn_gate_bias_src) {
                return false;
            }
            if (ffn_up_bias->src[2] != ffn_up->src[2] || ffn_gate_bias->src[2] != ffn_gate->src[2]) {
                return false;
            }
        }
    }

    if (ffn_up->src[0]->type != ffn_gate->src[0]->type || !ggml_are_same_shape(ffn_up->src[0], ffn_gate->src[0]) ||
        !ggml_are_same_stride(ffn_up->src[0], ffn_gate->src[0])) {
        return false;
    }

    if (ffn_up->src[1] != ffn_gate->src[1]) {
        return false;
    }

    if (is_mul_mat_id && ffn_up->src[2] != ffn_gate->src[2]) {
        return false;
    }

    static constexpr std::array<ggml_glu_op, 3> valid_glu_ops = { GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_SWIGLU_OAI };

    if (std::find(valid_glu_ops.begin(), valid_glu_ops.end(), ggml_get_glu_op(glu)) == valid_glu_ops.end()) {
        return false;
    }

    if (const bool swapped = ggml_get_op_params_i32(glu, 1); swapped) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_mul_mat_vec_f(const ggml_tensor * tensor) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool is_mul_mat_id = tensor->op == GGML_OP_MUL_MAT_ID;

    // GCN-repacked weights use their own kernel path; they cannot go through
    // the fused mul_mat_vec_f kernels.
    if (src0->buffer && ggml_backend_buft_is_cuda_repack(src0->buffer->buft)) {
        return false;
    }

    bool use_mul_mat_vec_f =
        (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) &&
        src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32;

    const int cc      = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    use_mul_mat_vec_f = use_mul_mat_vec_f && ggml_cuda_should_use_mmvf(src0->type, cc, src0->ne, src0->nb, is_mul_mat_id ? src1->ne[2] : src1->ne[1]);

    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] != 1) {
        return false;
    }


    return use_mul_mat_vec_f;
}

static bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor) {
    if (!tensor || !tensor->src[0] || !tensor->src[1]) return false;
    if (const char * e = std::getenv("GGML_CUDA_MMVQ_FUSION"); e && *e && std::atoi(e) == 0) return false;
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (cc < GGML_CUDA_CC_HOPPER || cc >= GGML_CUDA_CC_BLACKWELL) return false;
    const ggml_type wt = tensor->src[0]->type;
    // These families passed the H200 calibration correctness suite at M=1.
    if (wt != GGML_TYPE_IQ2_S && wt != GGML_TYPE_IQ3_S && wt != GGML_TYPE_Q2_K) return false;
    if (tensor->src[1]->type != GGML_TYPE_F32 || tensor->type != GGML_TYPE_F32) return false;
    if (tensor->op == GGML_OP_MUL_MAT && tensor->ne[1] != 1) return false;
    if (tensor->op == GGML_OP_MUL_MAT_ID && tensor->ne[2] != 1) return false;
    return true;
}

static bool ggml_cuda_deepgemm_generic_dense_enabled() {
    const char * e = std::getenv("GGML_CUDA_DEEPGEMM_GENERIC_DENSE");
    return e && *e && std::atoi(e) != 0;
}

static void ggml_cuda_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    // GCN-repacked weights have a non-canonical layout; they take their
    // own matvec / dequant+GEMM path (see repack-gcn.cu).
    if (src0->buffer != nullptr && ggml_backend_buft_is_cuda_repack(src0->buffer->buft)) {
        ggml_cuda_mul_mat_repacked(ctx, src0, src1, dst);
        return;
    }

    GGML_TENSOR_BINARY_OP_LOCALS

    const int32_t hint = ggml_get_op_params_i32(dst, 1);
    if (hint == GGML_HINT_SRC0_IS_HADAMARD && ggml_cuda_op_fwht(ctx, src1, dst)) {
        return;
    }

    // Hopper DeepGEMM path. It is deliberately attempted before the generic
    // F32-activation/cuBLAS fallback; the plugin owns any activation cast/FP8
    // scaling and returns false for unsupported shapes. Decode-size matvecs are
    // filtered in the bridge and remain on ggml's low-latency kernels.
    if (ggml_cuda_deepgemm_generic_dense_enabled() && ggml_cuda_deepgemm_dense(ctx, src0, src1, dst)) {
        static std::atomic<uint64_t> generic_dg_calls{0};
        const uint64_t call = generic_dg_calls.fetch_add(1, std::memory_order_relaxed) + 1;
        if (call <= 64) {
            GGML_LOG_INFO("DeepGEMM generic dense intercept active: call=%" PRIu64
                          " weight=%s wt=%s W=[%lld,%lld,%lld,%lld]"
                          " act=%s A=[%lld,%lld,%lld,%lld]"
                          " dst=%s D=[%lld,%lld,%lld,%lld]\n",
                    call,
                    src0->name, ggml_type_name(src0->type),
                    (long long) src0->ne[0], (long long) src0->ne[1],
                    (long long) src0->ne[2], (long long) src0->ne[3],
                    src1->name,
                    (long long) src1->ne[0], (long long) src1->ne[1],
                    (long long) src1->ne[2], (long long) src1->ne[3],
                    dst->name,
                    (long long) dst->ne[0], (long long) dst->ne[1],
                    (long long) dst->ne[2], (long long) dst->ne[3]);
        }
        return;
    }

    // If src0 is a temporary compute buffer it may have some padding that needs to be cleared for mul_mat_vec_q or mul_mat_q.
    // But if src0 is also a view of another tensor then this cannot be done safely because it may overwrite valid tensor data.
    // Therefore, in such cases use cuBLAS.
    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE
        && ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) && src0->view_src;
    if (bad_padding_clear || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
        return;
    }

    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;

    if (ggml_cuda_should_use_mmvf(src0->type, cc, src0->ne, src0->nb, ne11)) {
        // The custom F16 vector kernel can be used over batched cuBLAS GEMM.
        // But this is only faster for GPUs without tensor cores or with a thin src0 matrix (particularly KQV in attention)
        ggml_cuda_mul_mat_vec_f(ctx, src0, src1, nullptr, dst);
        return;
    }
    if (ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, ne11, /*mul_mat_id =*/ false)) {
        ggml_cuda_mul_mat_f(ctx, src0, src1, nullptr, dst);
        return;
    }
    // FP8 storage is not supported by the integer MMVQ kernels.  Keep the
    // GLM-5.2 correctness guard for FP8, but do not globally disable MMVQ:
    // IQ3/Q2/Q4/Q6 decode depends on this low-M path.
    const bool src0_is_fp8_mmvq =
        src0->type == GGML_TYPE_F8_E4M3 ||
        src0->type == GGML_TYPE_F8_E5M2;
    if (!src0_is_fp8_mmvq && ggml_cuda_should_use_mmvq(src0->type, cc, ne11)) {
        ggml_cuda_mul_mat_vec_q(ctx, src0, src1, nullptr, dst);
        return;
    }
    if (ggml_cuda_should_use_mmq(src0->type, cc, ne11, /*n_experts =*/ 0)) {
        ggml_cuda_mul_mat_q(ctx, src0, src1, nullptr, dst);
        return;
    }
    ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
}

static int64_t ggml_cuda_moe_deepgemm_prefill_min_tokens() {
    static const int64_t value = [] {
        const char * env = getenv("GGML_CUDA_DEEPGEMM_MOE_PREFILL_MIN_TOKENS");
        if (!env || !*env) {
            return int64_t(32);
        }
        char * end = nullptr;
        const long long parsed = strtoll(env, &end, 10);
        return end && *end == '\0' ? std::max<int64_t>(1, parsed) : int64_t(32);
    }();
    return value;
}

// Large-M MoE prefill is a fundamentally different regime from decode.
// IQ3 decode wants MMVQ/MMQ to minimize bytes/token; prompt batches should be
// allowed to reach the sorted grouped path so DeepGEMM can repack/promote the
// expert tensor and amortize it across many rows.  Crucially, only bypass the
// ordinary quantized fast paths when a validated DeepGEMM device is actually
// available.  A missing/unloadable plugin therefore preserves the old path.
static thread_local bool g_cuda_moe_cold_internal = false;

static float r24_bf16_host_to_float(uint16_t v) {
    const uint32_t u = ((uint32_t) v) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static bool ggml_cuda_moe_deepgemm_prefill_candidate(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1) {
    static std::atomic<unsigned> diag_mask{0};
    auto diag_once = [&](unsigned bit, const char * why) {
        const char * e = std::getenv("GGML_CUDA_DEEPGEMM_LOG_REJECTS");
        if (!e || !*e || std::atoi(e) == 0) return;
        const unsigned old = diag_mask.fetch_or(bit, std::memory_order_relaxed);
        if (!(old & bit)) GGML_LOG_INFO("DeepGEMM MoE prefill ineligible: %s\n", why);
    };
    // R23: explicit prefill DG is the single authority for both resident/hot
    // and cold H200 grouped execution. The global --cuda-gemm-backend selector
    // must not silently turn MoE prefill DG on.
    const char * prefill_env = std::getenv("LLAMA_H200_HOT_PREFILL_DEEPGEMM");
    if (!prefill_env || !*prefill_env) {
        prefill_env = std::getenv("LLAMA_H200_PREFILL_DEEPGEMM");
    }
    if (!prefill_env || !*prefill_env || std::atoi(prefill_env) == 0) {
        diag_once(1u << 6, "H200 hot MoE prefill DeepGEMM is disabled");
        return false;
    }
    if (g_cuda_moe_cold_internal) { diag_once(1u << 0, "inside GPU-cold internal quant GEMM"); return false; }
    if (!src0 || !src1) { diag_once(1u << 1, "null src tensor"); return false; }
    if (src1->ne[2] < ggml_cuda_moe_deepgemm_prefill_min_tokens()) {
        diag_once(1u << 2, "token dimension below prefill threshold");
        return false;
    }

    const bool supported_storage =
        ggml_is_quantized(src0->type) ||
        src0->type == GGML_TYPE_F8_E4M3 ||
        src0->type == GGML_TYPE_F8_E5M2 ||
        src0->type == GGML_TYPE_BF16;
    if (!supported_storage) { diag_once(1u << 3, "unsupported expert storage type"); return false; }
    if (!ggml_cuda_deepgemm_compiled()) { diag_once(1u << 4, "DeepGEMM bridge not compiled"); return false; }
    if (!ggml_cuda_deepgemm_available_explicit(ctx.device)) {
        diag_once(1u << 5, ggml_cuda_deepgemm_status());
        return false;
    }
    return true;
}

static __global__ void ggml_cuda_invert_compact_map(const int32_t * compact_to_dst, int32_t * dst_to_compact, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst_to_compact[compact_to_dst[i]] = (int32_t) i;
}

// Generation-1 profile knob: only LOWER the architecture/type-specific MMVQ
// ceiling so autotuning cannot request an unsupported kernel shape. Unset is
// byte-for-byte equivalent to the native threshold.
static int ggml_cuda_gen1_mmvq_max_batch(enum ggml_type type, int cc) {
    const int native_max = get_mmvq_mmid_max_batch(type, cc);
    const char * e = std::getenv("GGML_CUDA_GEN1_MMVQ_MAX_M");
    if (!e || !*e) return native_max;
    const int requested = std::max(0, std::atoi(e));
    return std::min(native_max, requested);
}

static void ggml_cuda_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    const uint32_t mmid_flags = ggml_mul_mat_id_get_flags(dst);
    const bool ids_may_repeat =
        (mmid_flags & GGML_MUL_MAT_ID_FLAG_IDS_MAY_REPEAT) != 0;
    const bool last_expert_zero_sentinel =
        (mmid_flags & GGML_MUL_MAT_ID_FLAG_LAST_EXPERT_ZERO_SENTINEL) != 0;

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    // GCN-repacked MoE expert weights use their own MUL_MAT_ID path.
    if (src0->buffer != nullptr && ggml_backend_buft_is_cuda_repack(src0->buffer->buft)) {
        ggml_cuda_mul_mat_id_repacked(ctx, src0, src1, ids, dst);
        return;
    }

    GGML_TENSOR_BINARY_OP_LOCALS

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const bool dg_prefill_candidate = ggml_cuda_moe_deepgemm_prefill_candidate(ctx, src0, src1);

    if (dg_prefill_candidate) {
        static std::atomic<bool> announced{false};
        bool expected = false;
        if (announced.compare_exchange_strong(expected, true)) {
            GGML_LOG_INFO("DeepGEMM MoE prefill routing active: >= %lld tokens bypass MMVQ/MMQ to grouped dispatch\n",
                    (long long) ggml_cuda_moe_deepgemm_prefill_min_tokens());
        }
    }

    // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
    // Decode/tiny-M keeps the native quantized fast path.  Large-M prefill
    // deliberately falls through to the grouped sorter/DeepGEMM attempt.
    // R4.5.0 correctness guard: CUDA MMVQ/MMQ/MMF MUL_MAT_ID fast paths do
    // not currently preserve repeated expert-id semantics.  Tiered sentinel
    // layouts intentionally repeat the final zero expert, so send flagged ops
    // through the sorter path.  The new generic staged-cold path below avoids
    // this cost entirely by compacting to one expert id per route.
    if (!dg_prefill_candidate && !ids_may_repeat && !last_expert_zero_sentinel &&
            src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32) {
        static_assert(MMVQ_MAX_BATCH_SIZE == MMVF_MAX_BATCH_SIZE);
        if (ne2 <= MMVQ_MAX_BATCH_SIZE) {
            // FP8 is represented as quantized storage in ggml, but it is not
            // supported by the integer MMVQ kernels in mmvq.cu.
            const bool src0_is_fp8_mmvq =
                src0->type == GGML_TYPE_F8_E4M3 ||
                src0->type == GGML_TYPE_F8_E5M2;

            if (ggml_is_quantized(src0->type) && !src0_is_fp8_mmvq) {
                const int mmvq_mmid_max = ggml_cuda_gen1_mmvq_max_batch(src0->type, cc);
                if (ne2 <= mmvq_mmid_max) {
                    ggml_cuda_mul_mat_vec_q(ctx, src0, src1, ids, dst);
                    return;
                }
            } else if (!src0_is_fp8_mmvq) {
                if (GGML_CUDA_CC_IS_AMD(cc)) {
                    ggml_cuda_mul_mat_vec_f(ctx, src0, src1, ids, dst);
                    return;
                }
            }
        }

	const bool src0_is_fp8 =
		    src0->type == GGML_TYPE_F8_E4M3 ||
		        src0->type == GGML_TYPE_F8_E5M2;

	if (!src0_is_fp8 &&
			    ggml_cuda_should_use_mmq(src0->type, cc, ne12, /*n_experts=*/ne02)) {
		    ggml_cuda_mul_mat_q(ctx, src0, src1, ids, dst);
		        return;
	}

	if (!src0_is_fp8 &&
			    ggml_cuda_should_use_mmf(src0->type, cc, WARP_SIZE, src0->ne, src0->nb,
				                                 src1->ne[2], /*mul_mat_id=*/true)) {
		    ggml_cuda_mul_mat_f(ctx, src0, src1, ids, dst);
		        return;
	}
    }

    // note: this path should not be reached when recording CUDA graphs, because it requires stream synchronization
    // TODO: add asserts to verify this. should work with CUDA, HIP, etc.
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const bool src0_is_fp8 = src0->type == GGML_TYPE_F8_E4M3 || src0->type == GGML_TYPE_F8_E5M2;
    const ggml_type type_src1_sorted = src0_is_fp8 ? (cc >= GGML_CUDA_CC_AMPERE ? GGML_TYPE_BF16 : GGML_TYPE_F16) :
        ((src0->type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc)) || ggml_is_quantized(src0->type) ? GGML_TYPE_F32 : src0->type);
    // DeepGEMM's Hopper grouped kernels produce BF16.  Keep the sorted
    // intermediate in BF16 for FP8 weights so the grouped path is reachable;
    // get_rows_cuda converts the final scatter back to dst F32.  Non-FP8
    // fallback behavior remains unchanged.
    const ggml_type type_dst_sorted  = src0_is_fp8 ? GGML_TYPE_BF16 : GGML_TYPE_F32;
    const size_t ts_src1_sorted = ggml_type_size(type_src1_sorted);
    const size_t ts_dst_sorted  = ggml_type_size(type_dst_sorted);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;

    std::vector<int32_t> tokens_per_expert(ne02);

    // Three tiny maps are enough to keep prefill routing on-device:
    // compact->src, dst->compact, and a temporary compact->dst map.
    ggml_cuda_pool_alloc<int32_t> ids_buf_dev(ctx.pool(), 3*ne_get_rows);
    int32_t * ids_to_sorted       = ids_buf_dev.ptr + 0*ne_get_rows;
    int32_t * ids_from_sorted     = ids_buf_dev.ptr + 1*ne_get_rows;
    int32_t * ids_compact_to_dst  = ids_buf_dev.ptr + 2*ne_get_rows;
    // Tiny device prefix-bounds buffer.  The successful DeepGEMM path consumes
    // it directly; only a rejected dispatch copies it to host for fallback.
    ggml_cuda_pool_alloc<int32_t> expert_bounds(ctx.pool(), ne02 + 1);

    ggml_cuda_pool_alloc<char> src1_sorted(ctx.pool(), ne12*n_expert_used*ne10*ts_src1_sorted);
    ggml_cuda_pool_alloc<char>  dst_sorted(ctx.pool(), ne2 *n_expert_used* ne0*ts_dst_sorted);

    const char * r27_zero_env = std::getenv("LLAMA_H200_DG_ZERO_SORTED_OUTPUT");
    const bool r27_zero_sorted = r27_zero_env && *r27_zero_env && std::atoi(r27_zero_env) != 0;
    if (r27_zero_sorted) {
        const size_t r27_bytes = (size_t) ne2 * (size_t) n_expert_used * (size_t) ne0 * ts_dst_sorted;
        CUDA_CHECK(cudaMemsetAsync(dst_sorted.ptr, 0, r27_bytes, stream));
        static std::atomic<uint64_t> r27_zero_calls{0};
        const uint64_t zc = r27_zero_calls.fetch_add(1, std::memory_order_relaxed) + 1;
        if (zc <= 32) {
            std::fprintf(stderr,
                    "R27_ZERO_SORTED_OUTPUT call=%llu weight=%s bytes=%zu rows=%lld n=%lld\n",
                    (unsigned long long) zc, src0->name, r27_bytes,
                    (long long) ne_get_rows, (long long) ne0);
            std::fflush(stderr);
        }
    }

    if (dg_prefill_candidate) {
        GGML_ASSERT(ids->nb[0] == sizeof(int32_t));
        const int si1  = ids->nb[1] / sizeof(int32_t);
        const int sis1 = nb12 / nb11;
        ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data,
                ids_to_sorted, ids_compact_to_dst, expert_bounds.ptr,
                (int) ne02, (int) ne12, (int) n_expert_used, (int) ne11,
                si1, sis1, false, stream, ids_may_repeat);
        CUDA_CHECK(cudaGetLastError());

        const int blocks = (int) ((ne_get_rows + 255) / 256);
        ggml_cuda_invert_compact_map<<<blocks, 256, 0, stream>>>(
                ids_compact_to_dst, ids_from_sorted, ne_get_rows);
        CUDA_CHECK(cudaGetLastError());
    } else {
        // Portable fallback for non-DeepGEMM shapes keeps the established CPU
        // sorter.  Decode/tiny-M normally returned through MMVQ/MMQ above.
        std::vector<int32_t> ids_to_sorted_host;
        ids_to_sorted_host.reserve(2*ne_get_rows);
        std::vector<int32_t> ids_from_sorted_host(ne_get_rows);
        std::vector<char> ids_host(ggml_nbytes(ids));
        CUDA_CHECK(cudaMemcpyAsync(ids_host.data(), ids->data, ggml_nbytes(ids), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        for (int64_t i02 = 0; i02 < ne02; ++i02) {
            for (int64_t i12 = 0; i12 < ne12; ++i12) {
                for (int64_t iex = 0; iex < n_expert_used; ++iex) {
                    const int32_t expert_to_use = *(const int32_t *)(ids_host.data() + i12*ids->nb[1] + iex*ids->nb[0]);
                    assert(expert_to_use >= 0 && expert_to_use < ne02);
                    if (expert_to_use == i02) {
                        ids_from_sorted_host[i12*n_expert_used + iex] = ids_to_sorted_host.size();
                        ids_to_sorted_host.push_back(i12*ne11 + iex % ne11);
                        tokens_per_expert[(size_t)i02]++;
                    }
                }
            }
        }
        GGML_ASSERT(ids_to_sorted_host.size() == size_t(ne_get_rows));
        CUDA_CHECK(cudaMemcpyAsync(ids_to_sorted, ids_to_sorted_host.data(), ne_get_rows*sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(ids_from_sorted, ids_from_sorted_host.data(), ne_get_rows*sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    }

    get_rows_cuda(src1->data, src1->type, ids_to_sorted, src1_sorted.ptr, type_src1_sorted,
        ne10, nb11, nb12, nb13,
        ne_get_rows, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
        ne10*ts_src1_sorted, ne_get_rows*ne10*ts_src1_sorted, ne_get_rows*ne10*ts_src1_sorted, stream);
    CUDA_CHECK(cudaGetLastError());

    // R24: capture the complete output of the first successful grouped DG
    // operation, force native fallback for the same sorted input/weights, then
    // compare every element before final scatter.
    static std::atomic<bool> r24_compare_claimed{false};
    bool r24_compare_this = false;
    size_t r24_compare_bytes = 0;
    std::vector<char> r24_dg_output;
    std::vector<int32_t> r27_bounds_host;

    // DeepGEMM grouped MoE can consume the already-sorted token matrix in one
    // call. This removes per-expert launch overhead while retaining the exact
    // ggml routing/scatter semantics. On rejection we execute the original loop.
    // Some compact expert banks reserve the final group as an all-zero
    // sentinel. Repeated cold routes can make that group much larger than the
    // ordinary per-expert M bound, so never feed it to grouped DeepGEMM; its
    // mathematically correct result is already zero.
    const int64_t dg_groups =
            (dg_prefill_candidate && last_expert_zero_sentinel && ne02 > 1) ? ne02 - 1 : ne02;

    if (dg_prefill_candidate && last_expert_zero_sentinel) {
        const size_t dg_out_bytes =
                (size_t) ne_get_rows * (size_t) ne0 * ts_dst_sorted;
        CUDA_CHECK(cudaMemsetAsync(dst_sorted.ptr, 0, dg_out_bytes, stream));

        static std::atomic<uint64_t> r28_sentinel_calls{0};
        const uint64_t sc = r28_sentinel_calls.fetch_add(1, std::memory_order_relaxed) + 1;
        if (sc <= 64) {
            std::fprintf(stderr,
                    "R28_TIERED_SENTINEL_EXCLUDED call=%llu weight=%s all_groups=%lld dg_groups=%lld sentinel=%lld m_total=%lld max_m_hint=%lld\n",
                    (unsigned long long) sc, src0->name,
                    (long long) ne02, (long long) dg_groups,
                    (long long) (ne02 - 1), (long long) ne_get_rows,
                    (long long) ne12);
            std::fflush(stderr);
        }
    }

    bool dg_grouped_done = ggml_cuda_deepgemm_grouped_sorted_explicit(
        ctx, src0, src1_sorted.ptr, type_src1_sorted, dst_sorted.ptr, type_dst_sorted,
        dg_prefill_candidate ? nullptr : tokens_per_expert.data(),
        dg_prefill_candidate ? expert_bounds.ptr : nullptr,
        dg_prefill_candidate ? (int32_t) ne12 : 0,
        dg_groups, ne_get_rows, ne0, ne10, stream);

    if (dg_grouped_done) {
        const char * cmp = std::getenv("LLAMA_H200_DG_COMPARE_FIRST");
        bool expected_cmp = false;
        if (cmp && *cmp && std::atoi(cmp) != 0 &&
                r24_compare_claimed.compare_exchange_strong(expected_cmp, true, std::memory_order_relaxed)) {
            r24_compare_this = true;
            r24_compare_bytes = (size_t) ne_get_rows * (size_t) ne0 * ts_dst_sorted;
            r24_dg_output.resize(r24_compare_bytes);
            CUDA_CHECK(cudaMemcpyAsync(r24_dg_output.data(), dst_sorted.ptr, r24_compare_bytes,
                    cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::fprintf(stderr,
                    "R24_COMPARE_CAPTURE weight=%s wt=%s dst_type=%s experts=%lld rows=%lld n=%lld k=%lld bytes=%zu\n",
                    src0->name, ggml_type_name(src0->type), ggml_type_name(type_dst_sorted),
                    (long long)ne02, (long long)ne_get_rows, (long long)ne0, (long long)ne10,
                    r24_compare_bytes);
            std::fflush(stderr);
            dg_grouped_done = false;
        }

        const char * shadow = std::getenv("LLAMA_H200_DG_SHADOW_NO_COMMIT");
        if (shadow && *shadow && std::atoi(shadow) != 0) {
            static std::atomic<uint64_t> shadow_calls{0};
            const uint64_t sc = shadow_calls.fetch_add(1, std::memory_order_relaxed) + 1;
            if (sc <= 64) {
                GGML_LOG_INFO("R23_HOT_DG_SHADOW_NO_COMMIT call=%" PRIu64
                              " experts=%lld rows=%lld n=%lld k=%lld\n",
                        sc, (long long)ne02, (long long)ne_get_rows,
                        (long long)ne0, (long long)ne10);
            }
            dg_grouped_done = false;
        }
    }

    if (dg_prefill_candidate && !dg_grouped_done) {
        // DeepGEMM rejected the shape/runtime.  Only now pay the tiny host
        // control-plane sync needed by the established per-expert fallback.
        std::vector<int32_t> bounds_host((size_t) ne02 + 1);
        CUDA_CHECK(cudaMemcpyAsync(bounds_host.data(), expert_bounds.ptr,
                ((size_t) ne02 + 1)*sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (r24_compare_this) {
            r27_bounds_host = bounds_host;
        }
        for (int64_t i = 0; i < ne02; ++i) {
            const int32_t lo = bounds_host[(size_t)i];
            const int32_t hi = bounds_host[(size_t)i + 1];
            GGML_ASSERT(hi >= lo);
            tokens_per_expert[(size_t)i] = hi - lo;
        }
        GGML_ASSERT(bounds_host.back() == ne_get_rows);
    }

    char * src1_data_cur = (char *) src1_sorted.ptr;
    char *  dst_data_cur = (char *)  dst_sorted.ptr;
    if (!dg_grouped_done) for (int64_t i02 = 0; i02 < ne02; ++i02) {
        if (tokens_per_expert[i02] == 0) {
            continue;
        }

        ggml_tensor src0_slice = *src0;
        src0_slice.ne[2]    = 1;
        src0_slice.nb[3]    = src0_slice.nb[2];
        src0_slice.op       = GGML_OP_VIEW;
        src0_slice.view_src = dst->src[0]; // non-const pointer to src0
        src0_slice.data     = (char *) src0->data + i02*nb02;

        ggml_tensor src1_slice;
        memset(&src1_slice, 0, sizeof(src1_slice));
        src1_slice.buffer = src1->buffer;
        src1_slice.type   = type_src1_sorted;
        src1_slice.ne[0]  = ne10;
        src1_slice.ne[1]  = tokens_per_expert[i02];
        src1_slice.ne[2]  = 1;
        src1_slice.ne[3]  = 1;
        src1_slice.nb[0]  = ts_src1_sorted;
        src1_slice.nb[1]  = src1_slice.ne[0] * src1_slice.nb[0];
        src1_slice.nb[2]  = src1_slice.ne[1] * src1_slice.nb[1];
        src1_slice.nb[3]  = src1_slice.ne[2] * src1_slice.nb[2];
        src1_slice.data   = src1_data_cur;

        ggml_tensor dst_slice;
        memset(&dst_slice, 0, sizeof(dst_slice));
        dst_slice.buffer = dst->buffer;
        dst_slice.type   = type_dst_sorted;
        dst_slice.ne[0]  = ne0;
        dst_slice.ne[1]  = tokens_per_expert[i02];
        dst_slice.ne[2]  = 1;
        dst_slice.ne[3]  = 1;
        dst_slice.nb[0]  = ts_dst_sorted;
        dst_slice.nb[1]  = dst_slice.ne[0] * dst_slice.nb[0];
        dst_slice.nb[2]  = dst_slice.ne[1] * dst_slice.nb[1];
        dst_slice.nb[3]  = dst_slice.ne[2] * dst_slice.nb[2];
        dst_slice.data   = dst_data_cur;

        ggml_cuda_mul_mat(ctx, &src0_slice, &src1_slice, &dst_slice);
        CUDA_CHECK(cudaGetLastError());

        src1_data_cur += src1_slice.nb[2];
        dst_data_cur  +=  dst_slice.nb[2];
    }

    if (r24_compare_this) {
        std::vector<char> native_output(r24_compare_bytes);
        CUDA_CHECK(cudaMemcpyAsync(native_output.data(), dst_sorted.ptr, r24_compare_bytes,
                cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        // R26: third oracle for the exact same sorted input and expert routing.
        // Dequantize the whole expert bank to persistent BF16, then run the
        // existing ordinary per-expert CUDA/cuBLAS path. This cleanly separates:
        //   native IQ2 kernel
        //   promoted-BF16 + cuBLAS
        //   promoted-BF16 + grouped DeepGEMM
        std::vector<float> r26_bf16_cublas_output;
        bool r26_bf16_cublas_ok = false;
        const char * r26_ref_env = std::getenv("LLAMA_H200_DG_COMPARE_BF16_CUBLAS");
        if (r26_ref_env && *r26_ref_env && std::atoi(r26_ref_env) != 0 &&
                type_dst_sorted == GGML_TYPE_F32) {
            ggml_cuda_deepgemm_promoted_weight r26_pw{};
            const int64_t runtime_m = std::max<int64_t>(1, (ne_get_rows + ne02 - 1) / ne02);
            if (ggml_cuda_deepgemm_promote_weight(ctx, src0, runtime_m, &r26_pw) &&
                    r26_pw.type == GGML_TYPE_BF16 &&
                    r26_pw.data && r26_pw.k == ne10 && r26_pw.n == ne0 &&
                    r26_pw.groups == ne02) {
                ggml_cuda_pool_alloc<float> r26_ref_dev(ctx.pool(), (size_t) ne_get_rows * (size_t) ne0);

                char * r26_src_cur = (char *) src1_sorted.ptr;
                float * r26_dst_cur = r26_ref_dev.ptr;

                for (int64_t i02 = 0; i02 < ne02; ++i02) {
                    const int64_t rows = tokens_per_expert[(size_t) i02];
                    if (rows == 0) continue;

                    ggml_tensor w_slice = *src0;
                    w_slice.type = GGML_TYPE_BF16;
                    w_slice.ne[0] = ne10;
                    w_slice.ne[1] = ne0;
                    w_slice.ne[2] = 1;
                    w_slice.ne[3] = 1;
                    w_slice.nb[0] = sizeof(uint16_t);
                    w_slice.nb[1] = (size_t) ne10 * sizeof(uint16_t);
                    w_slice.nb[2] = (size_t) ne0 * w_slice.nb[1];
                    w_slice.nb[3] = w_slice.nb[2];
                    w_slice.data = (char *) r26_pw.data + (size_t) i02 * (size_t) ne0 * (size_t) ne10 * sizeof(uint16_t);
                    w_slice.op = GGML_OP_VIEW;
                    w_slice.view_src = dst->src[0];

                    ggml_tensor a_slice{};
                    a_slice.buffer = src1->buffer;
                    a_slice.type = type_src1_sorted;
                    a_slice.ne[0] = ne10;
                    a_slice.ne[1] = rows;
                    a_slice.ne[2] = 1;
                    a_slice.ne[3] = 1;
                    a_slice.nb[0] = ts_src1_sorted;
                    a_slice.nb[1] = (size_t) ne10 * ts_src1_sorted;
                    a_slice.nb[2] = (size_t) rows * a_slice.nb[1];
                    a_slice.nb[3] = a_slice.nb[2];
                    a_slice.data = r26_src_cur;

                    ggml_tensor d_slice{};
                    d_slice.buffer = dst->buffer;
                    d_slice.type = GGML_TYPE_F32;
                    d_slice.ne[0] = ne0;
                    d_slice.ne[1] = rows;
                    d_slice.ne[2] = 1;
                    d_slice.ne[3] = 1;
                    d_slice.nb[0] = sizeof(float);
                    d_slice.nb[1] = (size_t) ne0 * sizeof(float);
                    d_slice.nb[2] = (size_t) rows * d_slice.nb[1];
                    d_slice.nb[3] = d_slice.nb[2];
                    d_slice.data = r26_dst_cur;

                    ggml_cuda_mul_mat(ctx, &w_slice, &a_slice, &d_slice);
                    CUDA_CHECK(cudaGetLastError());

                    r26_src_cur += a_slice.nb[2];
                    r26_dst_cur += (size_t) rows * (size_t) ne0;
                }

                r26_bf16_cublas_output.resize((size_t) ne_get_rows * (size_t) ne0);
                CUDA_CHECK(cudaMemcpyAsync(r26_bf16_cublas_output.data(), r26_ref_dev.ptr,
                        r26_bf16_cublas_output.size() * sizeof(float),
                        cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                r26_bf16_cublas_ok = true;
                std::fprintf(stderr,
                        "R26_BF16_CUBLAS_REFERENCE weight=%s rows=%lld n=%lld k=%lld groups=%lld status=ok\\n",
                        src0->name, (long long) ne_get_rows, (long long) ne0,
                        (long long) ne10, (long long) ne02);
                std::fflush(stderr);
            } else {
                std::fprintf(stderr,
                        "R26_BF16_CUBLAS_REFERENCE weight=%s status=promotion_failed type=%s k=%lld n=%lld groups=%lld\\n",
                        src0->name, ggml_type_name(r26_pw.type),
                        (long long) r26_pw.k, (long long) r26_pw.n, (long long) r26_pw.groups);
                std::fflush(stderr);
            }
        }

        const size_t elems = (size_t) ne_get_rows * (size_t) ne0;
        size_t first_bad = (size_t) -1;
        size_t bad = 0;
        double max_abs = 0.0;
        double max_rel = 0.0;
        double first_dg = 0.0;
        double first_native = 0.0;
        double sum_abs = 0.0;
        double sum_sq = 0.0;
        double sum_native_sq = 0.0;
        double max_native_abs = 0.0;
        double max_dg_abs = 0.0;
        size_t gt_1e4 = 0;
        size_t gt_1e3 = 0;
        size_t gt_1e2 = 0;

        if (type_dst_sorted == GGML_TYPE_BF16) {
            const uint16_t * a = (const uint16_t *) r24_dg_output.data();
            const uint16_t * b = (const uint16_t *) native_output.data();
            for (size_t i = 0; i < elems; ++i) {
                const double da = (double) r24_bf16_host_to_float(a[i]);
                const double db = (double) r24_bf16_host_to_float(b[i]);
                const double ae = std::fabs(da - db);
                const double re = ae / std::max(1e-6, std::fabs(db));
                sum_abs += ae;
                sum_sq += ae * ae;
                sum_native_sq += db * db;
                max_native_abs = std::max(max_native_abs, std::fabs(db));
                max_dg_abs = std::max(max_dg_abs, std::fabs(da));
                if (ae > 1e-4) ++gt_1e4;
                if (ae > 1e-3) ++gt_1e3;
                if (ae > 1e-2) ++gt_1e2;
                if (ae > max_abs) max_abs = ae;
                if (re > max_rel) max_rel = re;
                if (a[i] != b[i]) {
                    if (first_bad == (size_t)-1) {
                        first_bad=i; first_dg=da; first_native=db;
                    }
                    ++bad;
                }
            }
        } else if (type_dst_sorted == GGML_TYPE_F32) {
            const float * a = (const float *) r24_dg_output.data();
            const float * b = (const float *) native_output.data();
            for (size_t i = 0; i < elems; ++i) {
                const double da = (double) a[i];
                const double db = (double) b[i];
                const double ae = std::fabs(da - db);
                const double re = ae / std::max(1e-6, std::fabs(db));
                sum_abs += ae;
                sum_sq += ae * ae;
                sum_native_sq += db * db;
                max_native_abs = std::max(max_native_abs, std::fabs(db));
                max_dg_abs = std::max(max_dg_abs, std::fabs(da));
                if (ae > 1e-4) ++gt_1e4;
                if (ae > 1e-3) ++gt_1e3;
                if (ae > 1e-2) ++gt_1e2;
                if (ae > max_abs) max_abs = ae;
                if (re > max_rel) max_rel = re;
                if (ae > 1e-6) {
                    if (first_bad == (size_t)-1) {
                        first_bad=i; first_dg=da; first_native=db;
                    }
                    ++bad;
                }
            }
        }

        const double mae = elems ? sum_abs / (double) elems : 0.0;
        const double rmse = elems ? std::sqrt(sum_sq / (double) elems) : 0.0;
        const double native_rms = elems ? std::sqrt(sum_native_sq / (double) elems) : 0.0;
        const double nrmse = native_rms > 0.0 ? rmse / native_rms : 0.0;
        std::fprintf(stderr,
                "R24_FIRST_DIVERGENCE weight=%s dst_type=%s elems=%zu differing=%zu first=%lld first_dg=%.9g first_native=%.9g max_abs=%.9g max_rel=%.9g\\n",
                src0->name, ggml_type_name(type_dst_sorted), elems, bad,
                first_bad == (size_t)-1 ? -1LL : (long long) first_bad,
                first_dg, first_native, max_abs, max_rel);
        std::fprintf(stderr,
                "R25_COMPARE_STATS weight=%s elems=%zu mae=%.9g rmse=%.9g native_rms=%.9g nrmse=%.9g max_native_abs=%.9g max_dg_abs=%.9g gt1e-4=%zu gt1e-3=%zu gt1e-2=%zu\\n",
                src0->name, elems, mae, rmse, native_rms, nrmse,
                max_native_abs, max_dg_abs, gt_1e4, gt_1e3, gt_1e2);

        if (type_dst_sorted == GGML_TYPE_F32 && r26_bf16_cublas_ok) {
            const float * dg = (const float *) r24_dg_output.data();
            const float * native = (const float *) native_output.data();
            const float * bf16c = r26_bf16_cublas_output.data();

            auto pair_stats = [&](const char * label, const float * x, const float * y) {
                double se = 0.0, sae = 0.0, sy = 0.0, mx = 0.0;
                size_t gt1e4 = 0, gt1e3 = 0, gt1e2 = 0;
                for (size_t i = 0; i < elems; ++i) {
                    const double e = (double)x[i] - (double)y[i];
                    const double ae = std::fabs(e);
                    se += e*e;
                    sae += ae;
                    sy += (double)y[i]*(double)y[i];
                    mx = std::max(mx, ae);
                    if (ae > 1e-4) ++gt1e4;
                    if (ae > 1e-3) ++gt1e3;
                    if (ae > 1e-2) ++gt1e2;
                }
                const double rmse2 = elems ? std::sqrt(se/(double)elems) : 0.0;
                const double yrms = elems ? std::sqrt(sy/(double)elems) : 0.0;
                std::fprintf(stderr,
                        "R26_PAIR label=%s mae=%.9g rmse=%.9g ref_rms=%.9g nrmse=%.9g max_abs=%.9g gt1e-4=%zu gt1e-3=%zu gt1e-2=%zu\\n",
                        label, elems ? sae/(double)elems : 0.0, rmse2, yrms,
                        yrms > 0.0 ? rmse2/yrms : 0.0, mx, gt1e4, gt1e3, gt1e2);
            };

            pair_stats("BF16_CUBLAS_vs_NATIVE", bf16c, native);
            pair_stats("DG_vs_BF16_CUBLAS", dg, bf16c);
            pair_stats("DG_vs_NATIVE", dg, native);

            struct expert_err {
                int expert;
                int rows;
                double rmse;
                double nrmse;
                double max_abs;
            };
            std::vector<expert_err> experts;
            experts.reserve((size_t) ne02);
            size_t row0 = 0;
            for (int64_t e = 0; e < ne02; ++e) {
                const int rows = tokens_per_expert[(size_t)e];
                if (rows <= 0) continue;
                double se = 0.0, sy = 0.0, mx = 0.0;
                const size_t begin = row0 * (size_t) ne0;
                const size_t count = (size_t) rows * (size_t) ne0;
                for (size_t j = 0; j < count; ++j) {
                    const double err = (double)dg[begin+j] - (double)bf16c[begin+j];
                    se += err*err;
                    sy += (double)bf16c[begin+j]*(double)bf16c[begin+j];
                    mx = std::max(mx, std::fabs(err));
                }
                const double er = count ? std::sqrt(se/(double)count) : 0.0;
                const double yr = count ? std::sqrt(sy/(double)count) : 0.0;
                experts.push_back({(int)e, rows, er, yr > 0.0 ? er/yr : 0.0, mx});
                row0 += (size_t) rows;
            }
            std::sort(experts.begin(), experts.end(),
                    [](const expert_err & a, const expert_err & b) { return a.nrmse > b.nrmse; });
            for (size_t rank = 0; rank < std::min<size_t>(12, experts.size()); ++rank) {
                const auto & ee = experts[rank];
                std::fprintf(stderr,
                        "R26_EXPERT rank=%zu expert=%d rows=%d dg_vs_bf16_nrmse=%.9g rmse=%.9g max_abs=%.9g\\n",
                        rank, ee.expert, ee.rows, ee.nrmse, ee.rmse, ee.max_abs);
            }

            if (r27_bounds_host.size() == (size_t) ne02 + 1) {
                int64_t sum_counts = 0;
                int zero_groups = 0;
                int64_t min_count = INT64_MAX;
                int64_t max_count = 0;
                for (int64_t e = 0; e < ne02; ++e) {
                    const int64_t c = (int64_t)r27_bounds_host[(size_t)e+1] -
                                      (int64_t)r27_bounds_host[(size_t)e];
                    sum_counts += c;
                    if (c == 0) ++zero_groups;
                    if (c > 0) min_count = std::min(min_count, c);
                    max_count = std::max(max_count, c);
                }
                if (min_count == INT64_MAX) min_count = 0;
                std::fprintf(stderr,
                        "R27_BOUNDS weight=%s groups=%lld m_total=%lld first=%d last=%d sum_counts=%lld zero_groups=%d min_count=%lld max_count=%lld\\n",
                        src0->name, (long long)ne02, (long long)ne_get_rows,
                        r27_bounds_host.front(), r27_bounds_host.back(),
                        (long long)sum_counts, zero_groups,
                        (long long)min_count, (long long)max_count);

                struct row_err {
                    int row;
                    int expert;
                    double rmse;
                    double nrmse;
                    double max_abs;
                };
                std::vector<row_err> rows;
                rows.reserve((size_t)ne_get_rows);

                int ecur = 0;
                double covered_se = 0.0, covered_ref = 0.0;
                size_t covered_n = 0;
                double uncovered_se = 0.0, uncovered_ref = 0.0;
                size_t uncovered_n = 0;

                for (int64_t row = 0; row < ne_get_rows; ++row) {
                    while (ecur < (int)ne02 &&
                           row >= r27_bounds_host[(size_t)ecur + 1]) {
                        ++ecur;
                    }
                    int owner = -1;
                    if (ecur < (int)ne02 &&
                        row >= r27_bounds_host[(size_t)ecur] &&
                        row <  r27_bounds_host[(size_t)ecur + 1]) {
                        owner = ecur;
                    }

                    double se = 0.0, sr = 0.0, mx = 0.0;
                    const size_t begin = (size_t)row * (size_t)ne0;
                    for (int64_t col = 0; col < ne0; ++col) {
                        const double err = (double)dg[begin + (size_t)col] -
                                           (double)bf16c[begin + (size_t)col];
                        const double ref = (double)bf16c[begin + (size_t)col];
                        se += err*err;
                        sr += ref*ref;
                        mx = std::max(mx, std::fabs(err));
                    }
                    const double rr = std::sqrt(se/(double)ne0);
                    const double yr = std::sqrt(sr/(double)ne0);
                    rows.push_back({(int)row, owner, rr, yr > 0.0 ? rr/yr : 0.0, mx});
                    if (owner >= 0) {
                        covered_se += se; covered_ref += sr; covered_n += (size_t)ne0;
                    } else {
                        uncovered_se += se; uncovered_ref += sr; uncovered_n += (size_t)ne0;
                    }
                }

                auto nrmse_parts = [](double se, double sr, size_t n) {
                    if (!n || sr <= 0.0) return 0.0;
                    return std::sqrt(se/(double)n) / std::sqrt(sr/(double)n);
                };
                std::fprintf(stderr,
                        "R27_PARTITION covered_elems=%zu covered_nrmse=%.9g uncovered_elems=%zu uncovered_nrmse=%.9g\\n",
                        covered_n, nrmse_parts(covered_se, covered_ref, covered_n),
                        uncovered_n, nrmse_parts(uncovered_se, uncovered_ref, uncovered_n));

                std::sort(rows.begin(), rows.end(),
                        [](const row_err & a, const row_err & b) {
                            return a.rmse > b.rmse;
                        });
                for (size_t rank = 0; rank < std::min<size_t>(24, rows.size()); ++rank) {
                    const auto & re = rows[rank];
                    std::fprintf(stderr,
                            "R27_ROW rank=%zu row=%d expert=%d rmse=%.9g nrmse=%.9g max_abs=%.9g\\n",
                            rank, re.row, re.expert, re.rmse, re.nrmse, re.max_abs);
                }
            }
        }

        std::fflush(stderr);
    }

    get_rows_cuda(dst_sorted.ptr, type_dst_sorted, ids_from_sorted, dst->data, dst->type,
        ne0, ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted,
        ne_get_rows, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
        nb1, nb2, nb3, stream);
}


// -----------------------------------------------------------------------------
// H200 GPU-cold fused MoE
// -----------------------------------------------------------------------------
// Host-backed compressed expert weights cannot be demand-copied without a
// host control point.  CUDA first deduplicates cold expert IDs and route counts;
// only that O(n_expert) compact mailbox crosses D2H. Selected compressed experts
// are copied through a reusable two-bank pinned tile while the existing CUDA
// quantized MUL_MAT_ID kernels execute gate/up/down. CPU does zero expert GEMM
// work, full route matrices never leave CUDA, and no full expert bank migrates.

namespace {
struct cuda_cold_workspace {
    void * h_stage[2] = {nullptr, nullptr};
    size_t h_stage_bytes = 0; // capacity of each bank
    // Compact host control mailbox: at most n_expert IDs + per-expert route
    // counts. Full [token,top-k] route IDs never leave the GPU.
    int32_t * h_unique = nullptr;
    int32_t * h_counts = nullptr;
    int32_t * h_unique_count = nullptr;
    size_t expert_cap = 0;
    size_t route_cap = 0;

    void * d_gate[2] = {nullptr, nullptr};
    void * d_up[2] = {nullptr, nullptr};
    void * d_down[2] = {nullptr, nullptr};
    size_t d_gate_bytes = 0, d_up_bytes = 0, d_down_bytes = 0; // per-bank capacities
    int32_t * d_ids[2] = {nullptr, nullptr};
    int32_t * d_hot_ids = nullptr;
    int32_t * h_bounds[2] = {nullptr, nullptr};
    int32_t * d_bounds[2] = {nullptr, nullptr};
    int32_t * d_cursor[2] = {nullptr, nullptr};
    int32_t * d_compact_routes[2] = {nullptr, nullptr};
    size_t tile_meta_cap = 0;
    int32_t * d_seen = nullptr;
    int32_t * d_unique = nullptr;
    int32_t * d_unique_count = nullptr;
    int32_t * d_counts = nullptr;
    int32_t * d_cold_mask = nullptr;
    int32_t * d_local_lut = nullptr;
    cudaStream_t copy_stream = nullptr;
    cudaEvent_t copy_ready[2] = {nullptr, nullptr};
    cudaEvent_t compute_done[2] = {nullptr, nullptr};
    bool bank_live[2] = {false, false};

    float * d_sorted_x = nullptr;
    float * d_gate_out = nullptr;
    float * d_up_out = nullptr;
    float * d_act = nullptr;
    float * d_down_out = nullptr;
    size_t input_cap = 0;
    size_t interm_cap = 0;
    size_t down_cap = 0;
};

struct cuda_cold_entry {
    ggml_cuda_expert_cold_desc_v1 d{};
    int64_t handle = 0;
};

struct cuda_h200_entry {
    ggml_cuda_h200_moe_desc_v2 d{};
    int64_t cold_handle = 0; // reuse the validated host-staging primitive
};

// Cold MoE scratch is a device execution resource, not model-layer state.
// Keeping one ~1.2 GiB double-buffered workspace per registered layer caused
// H200 startup to consume the 24 GiB runtime reserve after ~20 MoE layers.
// A single CUDA device executes these layer ops in stream order, so keep one
// reusable workspace per device and serialize only host-side enqueue/setup.
struct cuda_cold_device_workspace {
    std::mutex mu;
    cuda_cold_workspace w;
    cudaEvent_t workspace_done = nullptr;
    bool workspace_live = false;
};

static std::mutex g_cuda_cold_mu;
static std::unordered_map<int64_t, std::unique_ptr<cuda_cold_entry>> g_cuda_cold_entries;
static std::unordered_map<int32_t, std::unique_ptr<cuda_h200_entry>> g_cuda_h200_entries;
static std::unordered_map<int, std::unique_ptr<cuda_cold_device_workspace>> g_cuda_cold_device_ws;
static std::atomic<int64_t> g_cuda_cold_next{1};
static std::atomic<uint64_t> g_cuda_cold_calls{0};
static std::atomic<uint64_t> g_cuda_cold_experts{0};
static std::atomic<uint64_t> g_cuda_cold_h2d_bytes{0};
static std::atomic<uint64_t> g_cuda_cold_mailbox_bytes{0};
static std::atomic<uint64_t> g_cuda_mapped_experts{0};
static std::atomic<uint64_t> g_cuda_mapped_routes{0};

static bool cuda_cold_stats_enabled() {
    static const bool enabled = [] {
        const char * e = std::getenv("LLAMA_EXPERT_GPU_COLD_STATS");
        return e && *e && std::atoi(e) != 0;
    }();
    return enabled;
}

static void cuda_cold_free_ws(cuda_cold_workspace & w) {
    for (int b = 0; b < 2; ++b) {
        if (w.h_stage[b]) cudaFreeHost(w.h_stage[b]);
        if (w.d_gate[b]) cudaFree(w.d_gate[b]);
        if (w.d_up[b]) cudaFree(w.d_up[b]);
        if (w.d_down[b]) cudaFree(w.d_down[b]);
        if (w.d_ids[b]) cudaFree(w.d_ids[b]);
        if (w.h_bounds[b]) cudaFreeHost(w.h_bounds[b]);
        if (w.d_bounds[b]) cudaFree(w.d_bounds[b]);
        if (w.d_cursor[b]) cudaFree(w.d_cursor[b]);
        if (w.d_compact_routes[b]) cudaFree(w.d_compact_routes[b]);
        if (w.copy_ready[b]) cudaEventDestroy(w.copy_ready[b]);
        if (w.compute_done[b]) cudaEventDestroy(w.compute_done[b]);
    }
    if (w.d_hot_ids) cudaFree(w.d_hot_ids);
    if (w.h_unique) cudaFreeHost(w.h_unique);
    if (w.h_counts) cudaFreeHost(w.h_counts);
    if (w.h_unique_count) cudaFreeHost(w.h_unique_count);
    if (w.d_seen) cudaFree(w.d_seen);
    if (w.d_unique) cudaFree(w.d_unique);
    if (w.d_unique_count) cudaFree(w.d_unique_count);
    if (w.d_counts) cudaFree(w.d_counts);
    if (w.d_cold_mask) cudaFree(w.d_cold_mask);
    if (w.d_local_lut) cudaFree(w.d_local_lut);
    if (w.copy_stream) cudaStreamDestroy(w.copy_stream);
    if (w.d_sorted_x) cudaFree(w.d_sorted_x);
    if (w.d_gate_out) cudaFree(w.d_gate_out);
    if (w.d_up_out) cudaFree(w.d_up_out);
    if (w.d_act) cudaFree(w.d_act);
    if (w.d_down_out) cudaFree(w.d_down_out);
    w = {};
}

static long cuda_cold_env_i(const char * key, long def) {
    const char * p = std::getenv(key);
    if (!p || !*p) return def;
    char * e = nullptr;
    long v = std::strtol(p, &e, 10);
    return e && *e == 0 ? v : def;
}

// R4.5.0: the generic staged GPU-cold engine only needs native CUDA quant
// kernels plus an async H2D staging stream.  The previous capability gate
// accidentally restricted this generic path to Hopper, making an SM86 RTX
// 3080 permanently fall back to CPU-cold execution.  Keep H200-only mapped /
// DeepGEMM features behind their separate Hopper predicate below.
static bool cuda_cold_generic_available(int cuda_device) {
    const auto & info = ggml_cuda_info();
    if (cuda_device < 0 || cuda_device >= info.device_count) return false;
    const int cc = info.devices[cuda_device].cc;
    return GGML_CUDA_CC_IS_NVIDIA(cc) &&
           cc >= GGML_CUDA_CC_AMPERE && cc < GGML_CUDA_CC_BLACKWELL &&
           ampere_mma_available(cc);
}

static bool cuda_cold_hopper_available(int cuda_device) {
    const auto & info = ggml_cuda_info();
    if (cuda_device < 0 || cuda_device >= info.device_count) return false;
    const int cc = info.devices[cuda_device].cc;
    return GGML_CUDA_CC_IS_NVIDIA(cc) &&
           cc >= GGML_CUDA_CC_HOPPER && cc < GGML_CUDA_CC_BLACKWELL;
}

extern "C" int ggml_cuda_expert_cold_available_v1(int cuda_device) {
    if (cuda_cold_env_i("LLAMA_EXPERT_GPU_COLD", 1) == 0) return 0;
    return cuda_cold_generic_available(cuda_device) ? 1 : 0;
}

extern "C" int64_t ggml_cuda_expert_cold_register_v1(const ggml_cuda_expert_cold_desc_v1 * d) {
    if (!d || d->abi_version != GGML_CUDA_EXPERT_COLD_ABI_VERSION || !d->gate || !d->up || !d->down) return 0;
    if (!ggml_cuda_expert_cold_available_v1(d->cuda_device)) return 0;
    if (d->gate == d->up) return 0; // H200 GLM path is separate gate/up SwiGLU.
    if (d->gate->ne[2] != d->up->ne[2] || d->gate->ne[2] != d->down->ne[2]) return 0;
    if (d->gate->ne[0] != d->up->ne[0] || d->gate->ne[1] != d->up->ne[1]) return 0;
    if (d->down->ne[0] != d->gate->ne[1]) return 0;
    if (!ggml_is_contiguous(d->gate) || !ggml_is_contiguous(d->up) || !ggml_is_contiguous(d->down)) return 0;

    auto e = std::make_unique<cuda_cold_entry>();
    e->d = *d;
    e->handle = g_cuda_cold_next.fetch_add(1);
    const int64_t handle = e->handle;
    std::lock_guard<std::mutex> lock(g_cuda_cold_mu);
    g_cuda_cold_entries.emplace(handle, std::move(e));
    const int cc = ggml_cuda_info().devices[d->cuda_device].cc;
    GGML_LOG_INFO("R4.5.0 CUDA staged-cold registered handle=%lld device=%d cc=%d experts=%lld gate=%s up=%s down=%s\n",
            (long long) handle, d->cuda_device, cc, (long long) d->gate->ne[2],
            ggml_type_name(d->gate->type), ggml_type_name(d->up->type), ggml_type_name(d->down->type));
    return handle;
}


extern "C" int ggml_cuda_h200_moe_available_v2(int cuda_device) {
    if (cuda_cold_env_i("LLAMA_H200_ENGINE", 0) == 0) return 0;
    // R4.5.0: widening the generic staged-cold path to Ampere must never widen
    // H200 mapped-UVA / DeepGEMM registration.  Those remain Hopper-only.
    return cuda_cold_hopper_available(cuda_device) ? 1 : 0;
}

extern "C" int ggml_cuda_h200_moe_register_v2(const ggml_cuda_h200_moe_desc_v2 * d) {
    if (!d || d->abi_version != GGML_CUDA_H200_MOE_ABI_VERSION || d->layer_id < 0) return 0;
    if (!ggml_cuda_h200_moe_available_v2(d->cuda_device)) return 0;
    if (!d->gate || !d->up || !d->down || !d->lut_host) return 0;
    if (d->gate->ne[2] != d->up->ne[2] || d->gate->ne[2] != d->down->ne[2]) return 0;
    if (!(d->flags & GGML_CUDA_H200_MOE_F_SWIGLU)) return 0;

    ggml_cuda_expert_cold_desc_v1 cold{};
    cold.abi_version = GGML_CUDA_EXPERT_COLD_ABI_VERSION;
    cold.cuda_device = d->cuda_device;
    cold.gate = d->gate; cold.up = d->up; cold.down = d->down;
    cold.ptrs_gate_host = d->ptrs_gate_host;
    cold.ptrs_up_host = d->ptrs_up_host;
    cold.ptrs_down_host = d->ptrs_down_host;
    cold.cold_mask_host = d->cold_mask_host;
    cold.counts_host = d->counts_host;
    const int64_t cold_handle = ggml_cuda_expert_cold_register_v1(&cold);
    if (cold_handle <= 0) return 0;

    auto e = std::make_unique<cuda_h200_entry>();
    e->d = *d;
    e->cold_handle = cold_handle;
    {
        std::lock_guard<std::mutex> lock(g_cuda_cold_mu);
        g_cuda_h200_entries[d->layer_id] = std::move(e);
    }
    GGML_LOG_INFO("H200 routed runtime registered layer=%d device=%d experts=%lld hot_slots=%d prefill_tile=%d min_m=%d\n",
            d->layer_id, d->cuda_device, (long long)d->gate->ne[2], d->n_hot_slots,
            d->prefill_tile_experts, d->prefill_dg_min_m);
    return 1;
}

static cuda_h200_entry * cuda_h200_lookup(int32_t layer_id) {
    std::lock_guard<std::mutex> lock(g_cuda_cold_mu);
    auto it = g_cuda_h200_entries.find(layer_id);
    return it == g_cuda_h200_entries.end() ? nullptr : it->second.get();
}

static cuda_cold_entry * cuda_cold_lookup(int64_t handle) {
    std::lock_guard<std::mutex> lock(g_cuda_cold_mu);
    auto it = g_cuda_cold_entries.find(handle);
    return it == g_cuda_cold_entries.end() ? nullptr : it->second.get();
}

static cuda_cold_device_workspace & cuda_cold_workspace_for_device(int device) {
    std::lock_guard<std::mutex> lock(g_cuda_cold_mu);
    auto & p = g_cuda_cold_device_ws[device];
    if (!p) p = std::make_unique<cuda_cold_device_workspace>();
    return *p;
}

static bool cuda_cold_ensure(cuda_cold_entry & e, cuda_cold_device_workspace & dw, int tile_cap, size_t routes, size_t input_elems, size_t interm, size_t down_elems) {
    auto & w = dw.w;
    const size_t gb = e.d.gate->nb[2];
    const size_t ub = e.d.up->nb[2];
    const size_t db = e.d.down->nb[2];
    const size_t stage_need = (size_t) tile_cap * (gb + ub + db);
    const size_t n_expert = (size_t)e.d.gate->ne[2];
    const size_t gate_need = (size_t)(tile_cap + 1) * gb;
    const size_t up_need = (size_t)(tile_cap + 1) * ub;
    const size_t down_need = (size_t)(tile_cap + 1) * db;
    const bool grows = stage_need > w.h_stage_bytes || n_expert > w.expert_cap ||
            (size_t)tile_cap + 1 > w.tile_meta_cap || routes > w.route_cap ||
            gate_need > w.d_gate_bytes || up_need > w.d_up_bytes || down_need > w.d_down_bytes ||
            input_elems > w.input_cap || interm > w.interm_cap || down_elems > w.down_cap;
    // A shared workspace may need to grow when a later layer uses a larger quant
    // (GLM layer 8 is the notable case). Only that rare resize synchronizes;
    // steady-state layer-to-layer reuse remains fully asynchronous.
    if (grows && dw.workspace_live) {
        CUDA_CHECK(cudaEventSynchronize(dw.workspace_done));
        dw.workspace_live = false;
    }
    if (!w.copy_stream) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&w.copy_stream, cudaStreamNonBlocking));
        for (int b = 0; b < 2; ++b) {
            CUDA_CHECK(cudaEventCreateWithFlags(&w.copy_ready[b], cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&w.compute_done[b], cudaEventDisableTiming));
        }
    }
    if (stage_need > w.h_stage_bytes) {
        for (int b = 0; b < 2; ++b) {
            if (w.h_stage[b]) CUDA_CHECK(cudaFreeHost(w.h_stage[b]));
            CUDA_CHECK(cudaHostAlloc(&w.h_stage[b], stage_need, cudaHostAllocPortable));
        }
        w.h_stage_bytes = stage_need;
    }
    if (n_expert > w.expert_cap) {
        if (w.h_unique) CUDA_CHECK(cudaFreeHost(w.h_unique));
        if (w.h_counts) CUDA_CHECK(cudaFreeHost(w.h_counts));
        if (w.h_unique_count) CUDA_CHECK(cudaFreeHost(w.h_unique_count));
        if (w.d_seen) CUDA_CHECK(cudaFree(w.d_seen));
        if (w.d_unique) CUDA_CHECK(cudaFree(w.d_unique));
        if (w.d_unique_count) CUDA_CHECK(cudaFree(w.d_unique_count));
        if (w.d_counts) CUDA_CHECK(cudaFree(w.d_counts));
        if (w.d_cold_mask) CUDA_CHECK(cudaFree(w.d_cold_mask));
        if (w.d_local_lut) CUDA_CHECK(cudaFree(w.d_local_lut));
        CUDA_CHECK(cudaHostAlloc((void **) &w.h_unique, n_expert*sizeof(int32_t), cudaHostAllocPortable));
        CUDA_CHECK(cudaHostAlloc((void **) &w.h_counts, n_expert*sizeof(int32_t), cudaHostAllocPortable));
        CUDA_CHECK(cudaHostAlloc((void **) &w.h_unique_count, sizeof(int32_t), cudaHostAllocPortable));
        CUDA_CHECK(cudaMalloc((void **) &w.d_seen, n_expert*sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc((void **) &w.d_unique, n_expert*sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc((void **) &w.d_unique_count, sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc((void **) &w.d_counts, n_expert*sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc((void **) &w.d_cold_mask, n_expert*sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc((void **) &w.d_local_lut, n_expert*sizeof(int32_t)));
        w.expert_cap = n_expert;
    }
    if ((size_t)tile_cap + 1 > w.tile_meta_cap) {
        for (int b = 0; b < 2; ++b) {
            if (w.h_bounds[b]) CUDA_CHECK(cudaFreeHost(w.h_bounds[b]));
            if (w.d_bounds[b]) CUDA_CHECK(cudaFree(w.d_bounds[b]));
            if (w.d_cursor[b]) CUDA_CHECK(cudaFree(w.d_cursor[b]));
            CUDA_CHECK(cudaHostAlloc((void **) &w.h_bounds[b], ((size_t)tile_cap + 1)*sizeof(int32_t), cudaHostAllocPortable));
            CUDA_CHECK(cudaMalloc((void **) &w.d_bounds[b], ((size_t)tile_cap + 1)*sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc((void **) &w.d_cursor[b], (size_t)tile_cap*sizeof(int32_t)));
        }
        w.tile_meta_cap = (size_t)tile_cap + 1;
    }
    if (routes > w.route_cap) {
        for (int b = 0; b < 2; ++b) {
            if (w.d_ids[b]) CUDA_CHECK(cudaFree(w.d_ids[b]));
            if (w.d_compact_routes[b]) CUDA_CHECK(cudaFree(w.d_compact_routes[b]));
            CUDA_CHECK(cudaMalloc((void **) &w.d_ids[b], routes*sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc((void **) &w.d_compact_routes[b], routes*sizeof(int32_t)));
        }
        if (w.d_hot_ids) CUDA_CHECK(cudaFree(w.d_hot_ids));
        CUDA_CHECK(cudaMalloc((void **) &w.d_hot_ids, routes*sizeof(int32_t)));
        w.route_cap = routes;
    }
    auto grow_pair = [](void * (&p)[2], size_t & cap, size_t need) {
        if (need <= cap) return;
        for (int b = 0; b < 2; ++b) {
            if (p[b]) CUDA_CHECK(cudaFree(p[b]));
            CUDA_CHECK(cudaMalloc(&p[b], need));
        }
        cap = need;
    };
    grow_pair(w.d_gate, w.d_gate_bytes, gate_need);
    grow_pair(w.d_up, w.d_up_bytes, up_need);
    grow_pair(w.d_down, w.d_down_bytes, down_need);
    if (input_elems > w.input_cap) {
        if (w.d_sorted_x) CUDA_CHECK(cudaFree(w.d_sorted_x));
        CUDA_CHECK(cudaMalloc((void **) &w.d_sorted_x, input_elems*sizeof(float)));
        w.input_cap = input_elems;
    }
    if (interm > w.interm_cap) {
        if (w.d_gate_out) CUDA_CHECK(cudaFree(w.d_gate_out));
        if (w.d_up_out) CUDA_CHECK(cudaFree(w.d_up_out));
        if (w.d_act) CUDA_CHECK(cudaFree(w.d_act));
        CUDA_CHECK(cudaMalloc((void **) &w.d_gate_out, interm*sizeof(float)));
        CUDA_CHECK(cudaMalloc((void **) &w.d_up_out, interm*sizeof(float)));
        CUDA_CHECK(cudaMalloc((void **) &w.d_act, interm*sizeof(float)));
        w.interm_cap = interm;
    }
    if (down_elems > w.down_cap) {
        if (w.d_down_out) CUDA_CHECK(cudaFree(w.d_down_out));
        CUDA_CHECK(cudaMalloc((void **) &w.d_down_out, down_elems*sizeof(float)));
        w.down_cap = down_elems;
    }
    if (grows) {
        const size_t weight_bytes = 2*(w.d_gate_bytes + w.d_up_bytes + w.d_down_bytes);
        const size_t activation_bytes = (w.input_cap + 3*w.interm_cap + w.down_cap)*sizeof(float);
        GGML_LOG_INFO("R4.5.0 CUDA staged-cold shared workspace: device=%d tile=%d weights=%.2f MiB activations=%.2f MiB pinned=%.2f MiB\n",
                e.d.cuda_device, tile_cap, weight_bytes/1048576.0, activation_bytes/1048576.0, 2*w.h_stage_bytes/1048576.0);
    }
    return true;
}

static __global__ void cuda_cold_compact_routes(
        const int32_t * __restrict__ ids,
        int64_t ids_stride,
        int n_used,
        int n_tokens,
        int n_expert,
        const int32_t * __restrict__ cold_mask,
        int32_t * __restrict__ seen,
        int32_t * __restrict__ unique,
        int32_t * __restrict__ unique_count,
        int32_t * __restrict__ counts) {
    const int r = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int routes = n_used * n_tokens;
    if (r >= routes) return;
    const int tok = r / n_used;
    const int used = r - tok * n_used;
    const int ex = ids[(int64_t)tok * ids_stride + used];
    if (ex < 0 || ex >= n_expert) return;
    atomicAdd(counts + ex, 1);
    if ((!cold_mask || cold_mask[ex]) && atomicCAS(seen + ex, 0, 1) == 0) {
        const int slot = atomicAdd(unique_count, 1);
        unique[slot] = ex;
    }
}

static __global__ void cuda_cold_fill_local_lut(
        int n_expert,
        int sentinel,
        int32_t * __restrict__ lut) {
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n_expert) lut[i] = sentinel;
}

static __global__ void cuda_cold_set_local_lut(
        const int32_t * __restrict__ unique,
        int unique_base,
        int nt,
        int32_t * __restrict__ lut) {
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < nt) lut[unique[unique_base + i]] = i;
}

static __global__ void cuda_cold_remap_routes(
        const int32_t * __restrict__ ids,
        int64_t ids_stride,
        int n_used,
        int n_tokens,
        const int32_t * __restrict__ lut,
        int32_t * __restrict__ out) {
    const int r = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int routes = n_used * n_tokens;
    if (r >= routes) return;
    const int tok = r / n_used;
    const int used = r - tok * n_used;
    out[r] = lut[ids[(int64_t)tok * ids_stride + used]];
}

static __global__ void cuda_cold_compact_tile_routes(
        const int32_t * __restrict__ ids,
        int64_t ids_stride,
        int n_used,
        int n_tokens,
        const int32_t * __restrict__ lut,
        int nt,
        int32_t * __restrict__ cursor,
        int32_t * __restrict__ compact_routes) {
    const int r = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int routes = n_used * n_tokens;
    if (r >= routes) return;
    const int tok = r / n_used;
    const int used = r - tok * n_used;
    const int local = lut[ids[(int64_t)tok * ids_stride + used]];
    if (local < 0 || local >= nt) return;
    const int pos = atomicAdd(cursor + local, 1);
    compact_routes[pos] = r;
}

// R4.5.0 generic staged-cold execution uses one compact route as one
// MUL_MAT_ID "token" (n_expert_used=1).  Prefix bounds already group compact
// rows by local expert, so ids can be generated entirely on device without a
// sentinel or repeated ids within an ids row.
static __global__ void cuda_cold_fill_compact_ids(
        const int32_t * __restrict__ bounds,
        int nt,
        int32_t * __restrict__ compact_ids) {
    const int g = (int) blockIdx.x;
    if (g >= nt) return;
    const int lo = bounds[g];
    const int hi = bounds[g + 1];
    for (int row = lo + (int)threadIdx.x; row < hi; row += (int)blockDim.x) {
        compact_ids[row] = g;
    }
}

static __global__ void cuda_cold_gather_route_rows(
        const float * __restrict__ x,
        int64_t token_stride,
        const int32_t * __restrict__ compact_routes,
        int n_used,
        int n_rows,
        int n_embd,
        float * __restrict__ sorted) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)n_rows * n_embd;
    if (i >= total) return;
    const int row = (int)(i / n_embd);
    const int col = (int)(i - (int64_t)row*n_embd);
    const int route = compact_routes[row];
    const int tok = route / n_used;
    sorted[i] = x[(int64_t)tok * token_stride + col];
}

static __global__ void cuda_cold_scatter_route_rows(
        const float * __restrict__ sorted,
        const int32_t * __restrict__ compact_routes,
        int n_rows,
        int n_out,
        float * __restrict__ dst) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)n_rows * n_out;
    if (i >= total) return;
    const int row = (int)(i / n_out);
    const int col = (int)(i - (int64_t)row*n_out);
    const int route = compact_routes[row];
    dst[(int64_t)route*n_out + col] = sorted[i];
}

static __global__ void cuda_cold_gather_route_output_rows(
        const float * __restrict__ route_shaped,
        const int32_t * __restrict__ compact_routes,
        int n_rows,
        int n_out,
        float * __restrict__ compact) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)n_rows * n_out;
    if (i >= total) return;
    const int row = (int)(i / n_out);
    const int col = (int)(i - (int64_t)row*n_out);
    const int route = compact_routes[row];
    compact[i] = route_shaped[(int64_t)route*n_out + col];
}

static __global__ void cuda_cold_swiglu(const float * g, const float * u, float * y, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float x = g[i];
        y[i] = (x / (1.0f + __expf(-x))) * u[i];
    }
}
static __global__ void cuda_cold_accum(float * dst, const float * src, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

static ggml_tensor cuda_cold_weight_view(const ggml_tensor * src, void * data, ggml_backend_buffer_t buffer, int groups) {
    ggml_tensor t = *src;
    t.data = data;

    // The staged/mapped bytes are externally owned CUDA/UVA storage.  Do not
    // claim that they are suballocations of dst's COMPUTE buffer: MMQ checks
    // COMPUTE-buffer padding and may otherwise memset beyond this allocation.
    // Retaining the source weight buffer is safe here because execution is
    // already inside the CUDA backend and kernels consume t.data directly.
    t.buffer = src->buffer ? src->buffer : buffer;

    t.ne[2] = groups;
    t.ne[3] = 1;
    t.nb[3] = t.nb[2] * groups;
    t.op = GGML_OP_NONE;
    t.view_src = nullptr;
    for (auto & p : t.src) p = nullptr;

    // Keep a stable diagnostic/oracle name for staged H200 weights. Routing
    // semantics are carried explicitly on the MUL_MAT_ID node; backend
    // correctness no longer depends on this suffix.
    static constexpr char tiered_name[] = "h200.stage.hot";
    static_assert(sizeof(tiered_name) <= sizeof(t.name), "temporary tensor name too long");
    memset(t.name, 0, sizeof(t.name));
    memcpy(t.name, tiered_name, sizeof(tiered_name));
    return t;
}

static ggml_tensor cuda_cold_f32_tensor(void * data, ggml_backend_buffer_t buffer,
        int64_t ne0, int64_t ne1, int64_t ne2) {
    ggml_tensor t{};
    t.type = GGML_TYPE_F32;
    t.buffer = buffer;
    t.data = data;
    t.ne[0]=ne0; t.ne[1]=ne1; t.ne[2]=ne2; t.ne[3]=1;
    t.nb[0]=sizeof(float); t.nb[1]=ne0*sizeof(float); t.nb[2]=ne1*t.nb[1]; t.nb[3]=ne2*t.nb[2];
    return t;
}

static ggml_tensor cuda_cold_ids_tensor(int32_t * data, ggml_backend_buffer_t buffer,
        int64_t n_used, int64_t n_tokens) {
    ggml_tensor t{};
    t.type = GGML_TYPE_I32;
    t.buffer = buffer;
    t.data = data;
    t.ne[0]=n_used; t.ne[1]=n_tokens; t.ne[2]=1; t.ne[3]=1;
    t.nb[0]=sizeof(int32_t); t.nb[1]=n_used*sizeof(int32_t); t.nb[2]=n_tokens*t.nb[1]; t.nb[3]=t.nb[2];
    return t;
}

static void cuda_mark_repeat_sentinel_mmid(ggml_tensor * t) {
    ggml_mul_mat_id_set_flags(
        t,
        GGML_MUL_MAT_ID_FLAG_IDS_MAY_REPEAT |
        GGML_MUL_MAT_ID_FLAG_LAST_EXPERT_ZERO_SENTINEL);
}
}

static void ggml_cuda_moe_cold_gpu_impl(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const cuda_h200_entry * h200) {
    int64_t handle = 0;
    memcpy(&handle, dst->op_params, sizeof(handle));
    cuda_cold_entry * ep = cuda_cold_lookup(handle);
    if (!ep) GGML_ABORT("GPU-cold MoE handle is not registered");
    cuda_cold_entry & e = *ep;
    if (ctx.device != e.d.cuda_device) GGML_ABORT("GPU-cold MoE device mismatch");

    cuda_cold_device_workspace & dw = cuda_cold_workspace_for_device(ctx.device);
    std::lock_guard<std::mutex> lock(dw.mu);
    cuda_cold_workspace & w = dw.w;
    const ggml_tensor * x = dst->src[0];
    const ggml_tensor * ids = dst->src[1];
    GGML_ASSERT(x && ids && x->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32);
    GGML_ASSERT(ids->nb[0] == sizeof(int32_t));

    const int64_t n_used = ids->ne[0];
    const int64_t n_tokens = ids->ne[1];
    const int64_t n_expert = e.d.gate->ne[2];
    const int64_t n_ff = e.d.gate->ne[1];
    const int64_t n_out = e.d.down->ne[1];
    const size_t routes = (size_t)n_used * n_tokens;
    const size_t input_elems = (size_t)x->ne[0] * routes;
    const size_t interm = (size_t)n_ff * routes;
    const size_t down_elems = (size_t)n_out * routes;
    const int tile_cap = (int) std::max<long>(1, std::min<long>(64, cuda_cold_env_i("LLAMA_EXPERT_GPU_COLD_TILE", n_tokens > 16 ? 32 : 8)));

    cuda_cold_ensure(e, dw, tile_cap, routes, input_elems, interm, down_elems);
    cudaStream_t stream = ctx.stream();
    if (!dw.workspace_done) CUDA_CHECK(cudaEventCreateWithFlags(&dw.workspace_done, cudaEventDisableTiming));
    if (dw.workspace_live) CUDA_CHECK(cudaStreamWaitEvent(stream, dw.workspace_done, 0));

    // Device-side route compaction.  Host control sees only the deduplicated
    // cold miss list required to locate host-backed compressed weights plus a
    // 256-entry count vector used by the adaptive residency policy.  The full
    // [token,top-k] route matrix never leaves CUDA.
    CUDA_CHECK(cudaMemsetAsync(w.d_seen, 0, (size_t)n_expert*sizeof(int32_t), stream));
    CUDA_CHECK(cudaMemsetAsync(w.d_counts, 0, (size_t)n_expert*sizeof(int32_t), stream));
    CUDA_CHECK(cudaMemsetAsync(w.d_unique_count, 0, sizeof(int32_t), stream));
    if (e.d.cold_mask_host) {
        CUDA_CHECK(cudaMemcpyAsync(w.d_cold_mask, e.d.cold_mask_host,
                (size_t)n_expert*sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    } else {
        CUDA_CHECK(cudaMemsetAsync(w.d_cold_mask, 1, (size_t)n_expert*sizeof(int32_t), stream));
    }
    const int blocks_r = (int)((routes + 255) / 256);
    cuda_cold_compact_routes<<<blocks_r,256,0,stream>>>(
            (const int32_t *)ids->data, (int64_t)(ids->nb[1]/sizeof(int32_t)),
            (int)n_used, (int)n_tokens, (int)n_expert, w.d_cold_mask,
            w.d_seen, w.d_unique, w.d_unique_count, w.d_counts);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyAsync(w.h_unique_count, w.d_unique_count, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(w.h_unique, w.d_unique, (size_t)n_expert*sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(w.h_counts, w.d_counts, (size_t)n_expert*sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    g_cuda_cold_mailbox_bytes.fetch_add(sizeof(int32_t) * (2ull*(size_t)n_expert + 1ull), std::memory_order_relaxed);

    int n_cold = *w.h_unique_count;
    if (n_cold < 0 || n_cold > n_expert) GGML_ABORT("GPU-cold MoE compact count invalid");
    if (e.d.counts_host) {
        int32_t total = 0;
        for (int ex = 0; ex < n_expert; ++ex) {
            e.d.counts_host[ex] += w.h_counts[ex];
            total += w.h_counts[ex];
        }
        e.d.counts_host[n_expert] += total;
    }

    CUDA_CHECK(cudaMemsetAsync(dst->data, 0, ggml_nbytes(dst), stream));
    if (n_cold == 0) return;

    // Decode-only mapped-medium fast path.  A pooled expert is pinned and UVA
    // mapped, so Hopper can execute the native compressed kernel directly from
    // host memory without first consuming an HBM staging slot.  This is only
    // profitable for very small M; prompt/prefill always stages to HBM and uses
    // the masked-DG planner.  The threshold is intentionally runtime-tunable.
    if (h200 && n_tokens <= std::max<int32_t>(1, h200->d.decode_native_max_tokens) &&
            (h200->d.flags & GGML_CUDA_H200_MOE_F_ALLOW_MAPPED) &&
            h200->d.mapped_gate_device && h200->d.mapped_up_device && h200->d.mapped_down_device) {
        const int mapped_max_m = (int)std::max<long>(1, cuda_cold_env_i("LLAMA_H200_MAPPED_DIRECT_MAX_M", 1));
        int keep = 0;
        for (int j = 0; j < n_cold; ++j) {
            const int ex = w.h_unique[j];
            const int c = w.h_counts[ex];
            const uint64_t mg = h200->d.mapped_gate_device[ex];
            const uint64_t mu = h200->d.mapped_up_device[ex];
            const uint64_t md = h200->d.mapped_down_device[ex];
            if (!mg || !mu || !md || c <= 0 || c > mapped_max_m) {
                w.h_unique[keep++] = ex;
                continue;
            }

            const int blocks_e = (int)((n_expert + 255) / 256);
            cuda_cold_fill_local_lut<<<blocks_e,256,0,stream>>>((int)n_expert, 1, w.d_local_lut);
            CUDA_CHECK(cudaGetLastError());
            // d_unique still contains the original compact list at this point.
            cuda_cold_set_local_lut<<<1,1,0,stream>>>(w.d_unique, j, 1, w.d_local_lut);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemsetAsync(w.d_cursor[0], 0, sizeof(int32_t), stream));
            const int blocks_r_map = (int)((routes + 255) / 256);
            cuda_cold_compact_tile_routes<<<blocks_r_map,256,0,stream>>>(
                    (const int32_t *)ids->data, (int64_t)(ids->nb[1]/sizeof(int32_t)),
                    (int)n_used, (int)n_tokens, w.d_local_lut, 1, w.d_cursor[0], w.d_compact_routes[0]);
            CUDA_CHECK(cudaGetLastError());

            const int64_t gather_elems = (int64_t)c * x->ne[0];
            cuda_cold_gather_route_rows<<<(unsigned)((gather_elems + 255)/256),256,0,stream>>>(
                    (const float *)x->data, (int64_t)(x->nb[2]/sizeof(float)),
                    w.d_compact_routes[0], (int)n_used, c, (int)x->ne[0], w.d_sorted_x);
            CUDA_CHECK(cudaGetLastError());

            ggml_tensor wg = cuda_cold_weight_view(e.d.gate, (void *)(uintptr_t)mg, dst->buffer, 1);
            ggml_tensor wu = cuda_cold_weight_view(e.d.up,   (void *)(uintptr_t)mu, dst->buffer, 1);
            ggml_tensor wd = cuda_cold_weight_view(e.d.down, (void *)(uintptr_t)md, dst->buffer, 1);
            ggml_tensor xin = cuda_cold_f32_tensor(w.d_sorted_x, dst->buffer, x->ne[0], c, 1);
            ggml_tensor go  = cuda_cold_f32_tensor(w.d_gate_out, dst->buffer, n_ff, c, 1);
            ggml_tensor uo  = cuda_cold_f32_tensor(w.d_up_out,   dst->buffer, n_ff, c, 1);
            go.op = GGML_OP_MUL_MAT; go.src[0] = &wg; go.src[1] = &xin;
            uo.op = GGML_OP_MUL_MAT; uo.src[0] = &wu; uo.src[1] = &xin;
            ggml_cuda_mul_mat(ctx, &wg, &xin, &go);
            ggml_cuda_mul_mat(ctx, &wu, &xin, &uo);
            const size_t active_interm = (size_t)c * (size_t)n_ff;
            cuda_cold_swiglu<<<(unsigned)((active_interm + 255)/256),256,0,stream>>>(
                    w.d_gate_out, w.d_up_out, w.d_act, active_interm);
            CUDA_CHECK(cudaGetLastError());
            ggml_tensor act = cuda_cold_f32_tensor(w.d_act, dst->buffer, n_ff, c, 1);
            ggml_tensor dout = cuda_cold_f32_tensor(w.d_down_out, dst->buffer, n_out, c, 1);
            dout.op = GGML_OP_MUL_MAT; dout.src[0] = &wd; dout.src[1] = &act;
            ggml_cuda_mul_mat(ctx, &wd, &act, &dout);
            const int64_t scatter_elems = (int64_t)c * n_out;
            cuda_cold_scatter_route_rows<<<(unsigned)((scatter_elems + 255)/256),256,0,stream>>>(
                    w.d_down_out, w.d_compact_routes[0], c, (int)n_out, (float *)dst->data);
            CUDA_CHECK(cudaGetLastError());
            g_cuda_mapped_experts.fetch_add(1, std::memory_order_relaxed);
            g_cuda_mapped_routes.fetch_add((uint64_t)c, std::memory_order_relaxed);
        }
        n_cold = keep;
        *w.h_unique_count = keep;
        if (n_cold == 0) {
            CUDA_CHECK(cudaEventRecord(dw.workspace_done, stream));
            dw.workspace_live = true;
            return;
        }
        // Re-publish the reduced miss list to the copy stream.  Every later
        // tile operation on that stream is ordered after this upload.
        CUDA_CHECK(cudaMemcpyAsync(w.d_unique, w.h_unique, (size_t)n_cold*sizeof(int32_t),
                cudaMemcpyHostToDevice, w.copy_stream));
    }

    const size_t gb = e.d.gate->nb[2], ub = e.d.up->nb[2], db = e.d.down->nb[2];

    const size_t ntiles = ((size_t)n_cold + (size_t)tile_cap - 1)/(size_t)tile_cap;
    struct cold_tile_info { int nt = 0; int n_routes = 0; int max_m = 0; };
    auto prepare_tile = [&](size_t ti) -> cold_tile_info {
        const int bank = (int)(ti & 1u);
        const size_t base = ti*(size_t)tile_cap;
        const int nt = (int)std::min<size_t>((size_t)tile_cap, (size_t)n_cold - base);
        if (w.bank_live[bank]) {
            // The workspace is shared across layers. Pinned source memory can
            // be rewritten after the previous H2D consumed it, while device
            // weight/meta storage waits for the previous layer/tile compute.
            CUDA_CHECK(cudaEventSynchronize(w.copy_ready[bank]));
            CUDA_CHECK(cudaStreamWaitEvent(w.copy_stream, w.compute_done[bank], 0));
        }
        char * h_gate = (char *)w.h_stage[bank];
        char * h_up = h_gate + (size_t)tile_cap*gb;
        char * h_down = h_up + (size_t)tile_cap*ub;
        int running = 0;
        int max_m = 0;
        for (int j = 0; j < nt; ++j) {
            const int ex = w.h_unique[base + (size_t)j];
            const char * sg = (e.d.ptrs_gate_host && e.d.ptrs_gate_host[ex]) ?
                (const char *)(uintptr_t)e.d.ptrs_gate_host[ex] : (const char *)e.d.gate->data + (size_t)ex*gb;
            const char * su = (e.d.ptrs_up_host && e.d.ptrs_up_host[ex]) ?
                (const char *)(uintptr_t)e.d.ptrs_up_host[ex] : (const char *)e.d.up->data + (size_t)ex*ub;
            const char * sd = (e.d.ptrs_down_host && e.d.ptrs_down_host[ex]) ?
                (const char *)(uintptr_t)e.d.ptrs_down_host[ex] : (const char *)e.d.down->data + (size_t)ex*db;
            memcpy(h_gate + (size_t)j*gb, sg, gb);
            memcpy(h_up + (size_t)j*ub, su, ub);
            memcpy(h_down + (size_t)j*db, sd, db);
            w.h_bounds[bank][j] = running;
            const int c = w.h_counts[ex];
            running += c;
            max_m = std::max(max_m, c);
        }
        w.h_bounds[bank][nt] = running;

        CUDA_CHECK(cudaMemcpyAsync(w.d_gate[bank], h_gate, (size_t)nt*gb, cudaMemcpyHostToDevice, w.copy_stream));
        CUDA_CHECK(cudaMemcpyAsync(w.d_up[bank], h_up, (size_t)nt*ub, cudaMemcpyHostToDevice, w.copy_stream));
        CUDA_CHECK(cudaMemcpyAsync(w.d_down[bank], h_down, (size_t)nt*db, cudaMemcpyHostToDevice, w.copy_stream));
        g_cuda_cold_h2d_bytes.fetch_add((uint64_t)nt * (uint64_t)(gb + ub + db), std::memory_order_relaxed);
        // One zero sentinel group is retained for native-MMVQ fallback. Masked
        // DeepGEMM uses only the first nt groups and therefore never executes it.
        CUDA_CHECK(cudaMemsetAsync((char *)w.d_gate[bank] + (size_t)nt*gb, 0, gb, w.copy_stream));
        CUDA_CHECK(cudaMemsetAsync((char *)w.d_up[bank] + (size_t)nt*ub, 0, ub, w.copy_stream));
        CUDA_CHECK(cudaMemsetAsync((char *)w.d_down[bank] + (size_t)nt*db, 0, db, w.copy_stream));

        const int blocks_e = (int)((n_expert + 255) / 256);
        cuda_cold_fill_local_lut<<<blocks_e,256,0,w.copy_stream>>>((int)n_expert, nt, w.d_local_lut);
        CUDA_CHECK(cudaGetLastError());
        const int blocks_t = (nt + 255) / 256;
        cuda_cold_set_local_lut<<<blocks_t,256,0,w.copy_stream>>>(w.d_unique, (int)base, nt, w.d_local_lut);
        CUDA_CHECK(cudaGetLastError());

        // H200's established native fallback still consumes a full
        // route-shaped sentinel-ID matrix.  Generic Ampere/Ada/Hopper staged
        // cold instead uses compact one-id-per-route execution below, avoiding
        // repeated sentinel IDs and their CUDA MMID correctness hazard.
        if (h200) {
            cuda_cold_remap_routes<<<blocks_r,256,0,w.copy_stream>>>(
                    (const int32_t *)ids->data, (int64_t)(ids->nb[1]/sizeof(int32_t)),
                    (int)n_used, (int)n_tokens, w.d_local_lut, w.d_ids[bank]);
            CUDA_CHECK(cudaGetLastError());
        }

        // Prefill DeepGEMM and generic staged-cold execution consume only
        // routes for this cold tile. The host already knows the per-expert
        // counts from the compact O(n_expert)
        // mailbox, so prefix bounds need no additional device synchronization.
        CUDA_CHECK(cudaMemcpyAsync(w.d_bounds[bank], w.h_bounds[bank],
                ((size_t)nt + 1)*sizeof(int32_t), cudaMemcpyHostToDevice, w.copy_stream));
        if (nt > 0) {
            CUDA_CHECK(cudaMemcpyAsync(w.d_cursor[bank], w.h_bounds[bank],
                    (size_t)nt*sizeof(int32_t), cudaMemcpyHostToDevice, w.copy_stream));
            cuda_cold_compact_tile_routes<<<blocks_r,256,0,w.copy_stream>>>(
                    (const int32_t *)ids->data, (int64_t)(ids->nb[1]/sizeof(int32_t)),
                    (int)n_used, (int)n_tokens, w.d_local_lut, nt,
                    w.d_cursor[bank], w.d_compact_routes[bank]);
            CUDA_CHECK(cudaGetLastError());
            if (!h200) {
                cuda_cold_fill_compact_ids<<<nt,128,0,w.copy_stream>>>(
                        w.d_bounds[bank], nt, w.d_ids[bank]);
                CUDA_CHECK(cudaGetLastError());
            }
        }
        CUDA_CHECK(cudaEventRecord(w.copy_ready[bank], w.copy_stream));
        return {nt, running, max_m};
    };

    cold_tile_info cur_tile = prepare_tile(0);
    for (size_t ti = 0; ti < ntiles; ++ti) {
        const int bank = (int)(ti & 1u);
        CUDA_CHECK(cudaStreamWaitEvent(stream, w.copy_ready[bank], 0));

        bool dg_done = false;
        bool r29_compare_tile = false;
        std::vector<float> r29_dg_down_host;
        std::vector<int32_t> r29_routes_host;

        bool r32_stage_compare = false;
        std::vector<float> r32_dg_input_host;
        std::vector<float> r32_dg_gate_host;
        std::vector<float> r32_dg_up_host;
        std::vector<float> r32_dg_act_host;
        std::vector<int32_t> r32_native_ids_host;
        std::vector<char> r32_original_ids_host;
        std::vector<char> r32_x_host;
        std::vector<int32_t> r32_bounds_host;
        std::vector<int32_t> r32_unique_host;

        const char * r29_cold_env = std::getenv("LLAMA_H200_COLD_PREFILL_DEEPGEMM");
        const bool explicit_prefill_dg =
                r29_cold_env && *r29_cold_env ?
                    std::atoi(r29_cold_env) != 0 :
                    cuda_cold_env_i("LLAMA_H200_PREFILL_DEEPGEMM", 0) != 0;
        const char * r31_first_env = std::getenv("LLAMA_H200_COLD_DG_FIRST_TILE_ONLY");
        const bool r31_first_tile_only =
                r31_first_env && *r31_first_env && std::atoi(r31_first_env) != 0;
        const char * r31c_one_env = std::getenv("LLAMA_H200_COLD_DG_ONE_SHOT");
        const bool r31c_one_shot =
                r31c_one_env && *r31c_one_env && std::atoi(r31c_one_env) != 0;

        // Claim only after ordinary masked-DG eligibility is satisfied.
        // R31d showed the prior ordering let the 2-token startup warmup
        // consume the one-shot before the >= prefill-threshold check.
        const bool r31e_base_eligible = explicit_prefill_dg &&
                (!r31_first_tile_only || ti == 0) &&
                n_tokens >= ggml_cuda_moe_deepgemm_prefill_min_tokens() &&
                cur_tile.n_routes > 0 && ggml_cuda_deepgemm_compiled() &&
                ggml_cuda_deepgemm_available_explicit(ctx.device);

        bool r31c_one_shot_allowed = r31e_base_eligible;
        if (r31c_one_shot) {
            static std::atomic<bool> r31c_claimed{false};
            if (!r31e_base_eligible || ti != 0) {
                r31c_one_shot_allowed = false;
            } else {
                bool expected = false;
                r31c_one_shot_allowed = r31c_claimed.compare_exchange_strong(
                        expected, true, std::memory_order_relaxed);
                if (r31c_one_shot_allowed) {
                    GGML_LOG_INFO("R31E_COLD_ONE_SHOT_CLAIM tokens=%lld tile_experts=%d routes=%d max_m=%d threshold=%lld\n",
                            (long long) n_tokens, cur_tile.nt, cur_tile.n_routes, cur_tile.max_m,
                            (long long) ggml_cuda_moe_deepgemm_prefill_min_tokens());
                }
            }
        }

        const bool try_masked_dg = r31c_one_shot_allowed;
        if (try_masked_dg) {
            static std::atomic<uint64_t> cold_attempts{0};
            const uint64_t ca = cold_attempts.fetch_add(1, std::memory_order_relaxed) + 1;
            if (ca <= 128) {
                GGML_LOG_INFO("R23_COLD_DG_ATTEMPT call=%" PRIu64
                              " tokens=%lld tile_experts=%d routes=%d max_m=%d\n",
                        ca, (long long)n_tokens, cur_tile.nt, cur_tile.n_routes, cur_tile.max_m);
            }
            const int64_t x_token_stride = (int64_t)(x->nb[2] / sizeof(float));
            const int64_t gather_elems = (int64_t)cur_tile.n_routes * x->ne[0];
            cuda_cold_gather_route_rows<<<(unsigned)((gather_elems + 255)/256),256,0,stream>>>(
                    (const float *)x->data, x_token_stride, w.d_compact_routes[bank],
                    (int)n_used, cur_tile.n_routes, (int)x->ne[0], w.d_sorted_x);
            CUDA_CHECK(cudaGetLastError());

            ggml_tensor wg_dg = cuda_cold_weight_view(e.d.gate, w.d_gate[bank], dst->buffer, cur_tile.nt);
            ggml_tensor wu_dg = cuda_cold_weight_view(e.d.up, w.d_up[bank], dst->buffer, cur_tile.nt);
            ggml_tensor wd_dg = cuda_cold_weight_view(e.d.down, w.d_down[bank], dst->buffer, cur_tile.nt);
            const int32_t * bounds = w.d_bounds[bank];
            const int64_t mrows = cur_tile.n_routes;
            const bool gate_ok = ggml_cuda_deepgemm_grouped_sorted_explicit(
                    ctx, &wg_dg, w.d_sorted_x, GGML_TYPE_F32, w.d_gate_out, GGML_TYPE_F32,
                    nullptr, bounds, cur_tile.max_m, cur_tile.nt, mrows, n_ff, x->ne[0], stream);
            const bool up_ok = gate_ok && ggml_cuda_deepgemm_grouped_sorted_explicit(
                    ctx, &wu_dg, w.d_sorted_x, GGML_TYPE_F32, w.d_up_out, GGML_TYPE_F32,
                    nullptr, bounds, cur_tile.max_m, cur_tile.nt, mrows, n_ff, x->ne[0], stream);
            if (ca <= 128) {
                GGML_LOG_INFO("R23_COLD_DG_STAGE call=%" PRIu64 " gate_ok=%d up_ok=%d\n",
                        ca, (int)gate_ok, (int)up_ok);
            }
            if (up_ok) {
                const size_t active_interm = (size_t)n_ff * (size_t)cur_tile.n_routes;
                cuda_cold_swiglu<<<(unsigned)((active_interm + 255)/256),256,0,stream>>>(
                        w.d_gate_out, w.d_up_out, w.d_act, active_interm);
                CUDA_CHECK(cudaGetLastError());
                const bool down_ok = ggml_cuda_deepgemm_grouped_sorted_explicit(
                        ctx, &wd_dg, w.d_act, GGML_TYPE_F32, w.d_down_out, GGML_TYPE_F32,
                        nullptr, bounds, cur_tile.max_m, cur_tile.nt, mrows, n_out, n_ff, stream);
                if (ca <= 128) {
                    GGML_LOG_INFO("R23_COLD_DG_DOWN call=%" PRIu64 " down_ok=%d\n",
                            ca, (int)down_ok);
                }
                if (down_ok) {
                    const char * cold_shadow = std::getenv("LLAMA_H200_COLD_DG_SHADOW_NO_COMMIT");
                    const char * global_shadow = std::getenv("LLAMA_H200_DG_SHADOW_NO_COMMIT");
                    const bool no_commit =
                            cold_shadow && *cold_shadow ?
                                std::atoi(cold_shadow) != 0 :
                                (global_shadow && *global_shadow && std::atoi(global_shadow) != 0);

                    const char * compare_env = std::getenv("LLAMA_H200_COLD_COMPARE_FIRST");
                    static std::atomic<bool> r29_compare_claimed{false};
                    bool expected_compare = false;
                    if (no_commit && compare_env && *compare_env && std::atoi(compare_env) != 0 &&
                            r29_compare_claimed.compare_exchange_strong(
                                expected_compare, true, std::memory_order_relaxed)) {
                        const size_t nvals = (size_t)cur_tile.n_routes * (size_t)n_out;
                        r29_dg_down_host.resize(nvals);
                        r29_routes_host.resize((size_t)cur_tile.n_routes);
                        CUDA_CHECK(cudaMemcpyAsync(r29_dg_down_host.data(), w.d_down_out,
                                nvals*sizeof(float), cudaMemcpyDeviceToHost, stream));
                        CUDA_CHECK(cudaMemcpyAsync(r29_routes_host.data(), w.d_compact_routes[bank],
                                (size_t)cur_tile.n_routes*sizeof(int32_t),
                                cudaMemcpyDeviceToHost, stream));

                        const char * r32_env = std::getenv("LLAMA_H200_COLD_STAGE_COMPARE");
                        if (r32_env && *r32_env && std::atoi(r32_env) != 0) {
                            r32_stage_compare = true;
                            const size_t input_vals = (size_t)cur_tile.n_routes * (size_t)x->ne[0];
                            const size_t interm_vals = (size_t)cur_tile.n_routes * (size_t)n_ff;
                            r32_dg_input_host.resize(input_vals);
                            r32_dg_gate_host.resize(interm_vals);
                            r32_dg_up_host.resize(interm_vals);
                            r32_dg_act_host.resize(interm_vals);

                            CUDA_CHECK(cudaMemcpyAsync(r32_dg_input_host.data(), w.d_sorted_x,
                                    input_vals*sizeof(float), cudaMemcpyDeviceToHost, stream));
                            CUDA_CHECK(cudaMemcpyAsync(r32_dg_gate_host.data(), w.d_gate_out,
                                    interm_vals*sizeof(float), cudaMemcpyDeviceToHost, stream));
                            CUDA_CHECK(cudaMemcpyAsync(r32_dg_up_host.data(), w.d_up_out,
                                    interm_vals*sizeof(float), cudaMemcpyDeviceToHost, stream));
                            CUDA_CHECK(cudaMemcpyAsync(r32_dg_act_host.data(), w.d_act,
                                    interm_vals*sizeof(float), cudaMemcpyDeviceToHost, stream));

                            r32_native_ids_host.resize(routes);
                            CUDA_CHECK(cudaMemcpyAsync(r32_native_ids_host.data(), w.d_ids[bank],
                                    routes*sizeof(int32_t), cudaMemcpyDeviceToHost, stream));

                            const size_t ids_span =
                                    (size_t)(n_tokens - 1)*ids->nb[1] +
                                    (size_t)(n_used - 1)*ids->nb[0] + sizeof(int32_t);
                            r32_original_ids_host.resize(ids_span);
                            CUDA_CHECK(cudaMemcpyAsync(r32_original_ids_host.data(), ids->data,
                                    ids_span, cudaMemcpyDeviceToHost, stream));

                            const size_t x_span =
                                    (size_t)(x->ne[3] - 1)*x->nb[3] +
                                    (size_t)(x->ne[2] - 1)*x->nb[2] +
                                    (size_t)(x->ne[1] - 1)*x->nb[1] +
                                    (size_t)(x->ne[0] - 1)*x->nb[0] + sizeof(float);
                            r32_x_host.resize(x_span);
                            CUDA_CHECK(cudaMemcpyAsync(r32_x_host.data(), x->data,
                                    x_span, cudaMemcpyDeviceToHost, stream));

                            r32_bounds_host.assign(w.h_bounds[bank],
                                    w.h_bounds[bank] + cur_tile.nt + 1);
                            r32_unique_host.resize((size_t)cur_tile.nt);
                            const size_t tile_base = ti*(size_t)tile_cap;
                            for (int g = 0; g < cur_tile.nt; ++g) {
                                r32_unique_host[(size_t)g] = w.h_unique[tile_base + (size_t)g];
                            }
                        }

                        CUDA_CHECK(cudaStreamSynchronize(stream));
                        r29_compare_tile = true;
                        std::fprintf(stderr,
                                "R29_COLD_COMPARE_CAPTURE tile_experts=%d routes=%d max_m=%d n_out=%lld\n",
                                cur_tile.nt, cur_tile.n_routes, cur_tile.max_m, (long long)n_out);
                        if (r32_stage_compare) {
                            std::fprintf(stderr,
                                    "R32_LAYOUT x_ne=[%lld,%lld,%lld,%lld] x_nb=[%zu,%zu,%zu,%zu] x_contig=%d ids_ne=[%lld,%lld] ids_nb=[%zu,%zu] routes=%zu\n",
                                    (long long)x->ne[0], (long long)x->ne[1],
                                    (long long)x->ne[2], (long long)x->ne[3],
                                    x->nb[0], x->nb[1], x->nb[2], x->nb[3],
                                    (int)ggml_is_contiguous(x),
                                    (long long)ids->ne[0], (long long)ids->ne[1],
                                    ids->nb[0], ids->nb[1], routes);
                        }
                        std::fflush(stderr);
                    }
                    if (no_commit) {
                        if (ca <= 128) {
                            GGML_LOG_INFO("R23_COLD_DG_SHADOW_NO_COMMIT call=%" PRIu64
                                          " routes=%d n_out=%lld\n",
                                    ca, cur_tile.n_routes, (long long)n_out);
                        }
                    } else {
                        const int64_t scatter_elems = (int64_t)cur_tile.n_routes * n_out;
                        cuda_cold_scatter_route_rows<<<(unsigned)((scatter_elems + 255)/256),256,0,stream>>>(
                                w.d_down_out, w.d_compact_routes[bank], cur_tile.n_routes,
                                (int)n_out, (float *)dst->data);
                        CUDA_CHECK(cudaGetLastError());
                    }
                    static std::atomic<bool> h200_masked_dg_announced{false};
                    bool expected_masked = false;
                    if (h200_masked_dg_announced.compare_exchange_strong(
                            expected_masked, true, std::memory_order_relaxed)) {
                        GGML_LOG_INFO("H200 explicit masked DeepGEMM prefill active: "
                                      "tile_experts=%d routes=%d max_m=%d\n",
                                cur_tile.nt, cur_tile.n_routes, cur_tile.max_m);
                    }
                    if (!no_commit) {
                        dg_done = true;
                    }
                }
            }
        }

        if (!dg_done && !h200) {
            // R4.5.0 generic CUDA staged-cold path.  Compact cold routes are
            // already grouped by local expert. Treat every compact route as a
            // one-slot MUL_MAT_ID token: this preserves exact routing while
            // eliminating the zero sentinel, repeated ids, full route-shaped
            // temporary GEMMs, and the known repeated-ID CUDA hazard.
            g_cuda_moe_cold_internal = true;
            const int64_t compact_rows = cur_tile.n_routes;
            const int64_t gather_elems = compact_rows * x->ne[0];
            cuda_cold_gather_route_rows<<<(unsigned)((gather_elems + 255)/256),256,0,stream>>>(
                    (const float *)x->data, (int64_t)(x->nb[2]/sizeof(float)),
                    w.d_compact_routes[bank], (int)n_used, (int)compact_rows,
                    (int)x->ne[0], w.d_sorted_x);
            CUDA_CHECK(cudaGetLastError());

            ggml_tensor wg = cuda_cold_weight_view(e.d.gate, w.d_gate[bank], dst->buffer, cur_tile.nt);
            ggml_tensor wu = cuda_cold_weight_view(e.d.up,   w.d_up[bank],   dst->buffer, cur_tile.nt);
            ggml_tensor wd = cuda_cold_weight_view(e.d.down, w.d_down[bank], dst->buffer, cur_tile.nt);
            ggml_tensor lid = cuda_cold_ids_tensor(w.d_ids[bank], dst->buffer, 1, compact_rows);
            ggml_tensor xin = cuda_cold_f32_tensor(w.d_sorted_x, dst->buffer, x->ne[0], 1, compact_rows);
            ggml_tensor go = cuda_cold_f32_tensor(w.d_gate_out, dst->buffer, n_ff, 1, compact_rows);
            ggml_tensor uo = cuda_cold_f32_tensor(w.d_up_out,   dst->buffer, n_ff, 1, compact_rows);
            go.op=GGML_OP_MUL_MAT_ID; go.src[0]=&wg; go.src[1]=&xin; go.src[2]=&lid;
            uo.op=GGML_OP_MUL_MAT_ID; uo.src[0]=&wu; uo.src[1]=&xin; uo.src[2]=&lid;
            ggml_cuda_mul_mat_id(ctx, &go);
            ggml_cuda_mul_mat_id(ctx, &uo);

            const size_t active_interm = (size_t)compact_rows * (size_t)n_ff;
            cuda_cold_swiglu<<<(unsigned)((active_interm + 255)/256),256,0,stream>>>(
                    w.d_gate_out, w.d_up_out, w.d_act, active_interm);
            CUDA_CHECK(cudaGetLastError());
            ggml_tensor act = cuda_cold_f32_tensor(w.d_act, dst->buffer, n_ff, 1, compact_rows);
            ggml_tensor dout = cuda_cold_f32_tensor(w.d_down_out, dst->buffer, n_out, 1, compact_rows);
            dout.op=GGML_OP_MUL_MAT_ID; dout.src[0]=&wd; dout.src[1]=&act; dout.src[2]=&lid;
            ggml_cuda_mul_mat_id(ctx, &dout);

            const int64_t scatter_elems = compact_rows * n_out;
            cuda_cold_scatter_route_rows<<<(unsigned)((scatter_elems + 255)/256),256,0,stream>>>(
                    w.d_down_out, w.d_compact_routes[bank], (int)compact_rows,
                    (int)n_out, (float *)dst->data);
            CUDA_CHECK(cudaGetLastError());
            g_cuda_moe_cold_internal = false;
            dg_done = true;
        }

        if (!dg_done) {
            // H200 decode and any rejected H200 prefill shape retain the
            // established exact native quant execution. One sentinel zero
            // group masks routes that are not in this cold tile.
            g_cuda_moe_cold_internal = true;
            ggml_tensor wg = cuda_cold_weight_view(e.d.gate, w.d_gate[bank], dst->buffer, cur_tile.nt+1);
            ggml_tensor wu = cuda_cold_weight_view(e.d.up, w.d_up[bank], dst->buffer, cur_tile.nt+1);
            ggml_tensor wd = cuda_cold_weight_view(e.d.down, w.d_down[bank], dst->buffer, cur_tile.nt+1);
            ggml_tensor lid = cuda_cold_ids_tensor(w.d_ids[bank], dst->buffer, n_used, n_tokens);
            ggml_tensor go = cuda_cold_f32_tensor(w.d_gate_out, dst->buffer, n_ff, n_used, n_tokens);
            ggml_tensor uo = cuda_cold_f32_tensor(w.d_up_out, dst->buffer, n_ff, n_used, n_tokens);
            go.op=GGML_OP_MUL_MAT_ID; go.src[0]=&wg; go.src[1]=(ggml_tensor *)x; go.src[2]=&lid;
            uo.op=GGML_OP_MUL_MAT_ID; uo.src[0]=&wu; uo.src[1]=(ggml_tensor *)x; uo.src[2]=&lid;
            cuda_mark_repeat_sentinel_mmid(&go);
            cuda_mark_repeat_sentinel_mmid(&uo);
            ggml_cuda_mul_mat_id(ctx, &go);
            ggml_cuda_mul_mat_id(ctx, &uo);

            if (r32_stage_compare) {
                ggml_tensor r33_wg = cuda_cold_weight_view(
                        e.d.gate, w.d_gate[bank], dst->buffer, cur_tile.nt);
                ggml_cuda_deepgemm_promoted_weight r33_pw{};
                std::vector<float> r33_bf16_cublas_host;
                bool r33_bf16_ok = false;

                if (ggml_cuda_deepgemm_promote_weight_transient_bf16_oracle(
                            ctx, &r33_wg, &r33_pw) &&
                        r33_pw.type == GGML_TYPE_BF16 &&
                        r33_pw.data &&
                        r33_pw.k == x->ne[0] &&
                        r33_pw.n == n_ff &&
                        r33_pw.groups == cur_tile.nt) {
                    const size_t compact_vals =
                            (size_t)cur_tile.n_routes*(size_t)n_ff;
                    ggml_cuda_pool_alloc<float> r33_ref_dev(ctx.pool(), compact_vals);

                    const int64_t K=x->ne[0];
                    const int64_t N=n_ff;
                    for (int g=0; g<cur_tile.nt; ++g) {
                        const int rows =
                                r32_bounds_host[(size_t)g+1] -
                                r32_bounds_host[(size_t)g];
                        if (rows <= 0) continue;
                        const int row0=r32_bounds_host[(size_t)g];

                        ggml_tensor w_slice{};
                        w_slice.type=GGML_TYPE_BF16;
                        w_slice.buffer=dst->buffer;
                        w_slice.data=(char *)r33_pw.data +
                                (size_t)g*(size_t)N*(size_t)K*sizeof(uint16_t);
                        w_slice.ne[0]=K; w_slice.ne[1]=N;
                        w_slice.ne[2]=1; w_slice.ne[3]=1;
                        w_slice.nb[0]=sizeof(uint16_t);
                        w_slice.nb[1]=(size_t)K*sizeof(uint16_t);
                        w_slice.nb[2]=(size_t)N*w_slice.nb[1];
                        w_slice.nb[3]=w_slice.nb[2];

                        ggml_tensor a_slice{};
                        a_slice.type=GGML_TYPE_F32;
                        a_slice.buffer=dst->buffer;
                        a_slice.data=w.d_sorted_x +
                                (size_t)row0*(size_t)K;
                        a_slice.ne[0]=K; a_slice.ne[1]=rows;
                        a_slice.ne[2]=1; a_slice.ne[3]=1;
                        a_slice.nb[0]=sizeof(float);
                        a_slice.nb[1]=(size_t)K*sizeof(float);
                        a_slice.nb[2]=(size_t)rows*a_slice.nb[1];
                        a_slice.nb[3]=a_slice.nb[2];

                        ggml_tensor d_slice{};
                        d_slice.type=GGML_TYPE_F32;
                        d_slice.buffer=dst->buffer;
                        d_slice.data=r33_ref_dev.ptr +
                                (size_t)row0*(size_t)N;
                        d_slice.ne[0]=N; d_slice.ne[1]=rows;
                        d_slice.ne[2]=1; d_slice.ne[3]=1;
                        d_slice.nb[0]=sizeof(float);
                        d_slice.nb[1]=(size_t)N*sizeof(float);
                        d_slice.nb[2]=(size_t)rows*d_slice.nb[1];
                        d_slice.nb[3]=d_slice.nb[2];

                        ggml_cuda_mul_mat(ctx,&w_slice,&a_slice,&d_slice);
                        CUDA_CHECK(cudaGetLastError());
                    }

                    r33_bf16_cublas_host.resize(compact_vals);
                    CUDA_CHECK(cudaMemcpyAsync(
                            r33_bf16_cublas_host.data(),r33_ref_dev.ptr,
                            compact_vals*sizeof(float),
                            cudaMemcpyDeviceToHost,stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    r33_bf16_ok=true;
                }

                auto r33_pair = [&](const char * label,
                        const float * a,const float * b,size_t vals) {
                    double se=0.0,sr=0.0,sae=0.0,mx=0.0;
                    size_t g1=0,g2=0,g3=0;
                    long long first=-1;
                    for(size_t i=0;i<vals;++i){
                        const double e=(double)a[i]-(double)b[i];
                        const double ae=std::fabs(e);
                        se+=e*e; sr+=(double)b[i]*(double)b[i]; sae+=ae;
                        mx=std::max(mx,ae);
                        if(ae>1e-4)++g1;
                        if(ae>1e-3)++g2;
                        if(ae>1e-2)++g3;
                        if(first<0 && ae>1e-6) first=(long long)i;
                    }
                    const double rmse=vals?std::sqrt(se/(double)vals):0.0;
                    const double rr=vals?std::sqrt(sr/(double)vals):0.0;
                    std::fprintf(stderr,
                            "R33_COLD_GATE_THREEWAY pair=%s elems=%zu mae=%.9g rmse=%.9g ref_rms=%.9g nrmse=%.9g max_abs=%.9g gt1e-4=%zu gt1e-3=%zu gt1e-2=%zu first=%lld\n",
                            label,vals,vals?sae/(double)vals:0.0,rmse,rr,
                            rr>0.0?rmse/rr:0.0,mx,g1,g2,g3,first);
                };

                const size_t gate_vals =
                        (size_t)cur_tile.n_routes*(size_t)n_ff;
                ggml_cuda_pool_alloc<float> r33_native_dev(ctx.pool(),gate_vals);
                cuda_cold_gather_route_output_rows<<<
                        (unsigned)((gate_vals+255)/256),256,0,stream>>>(
                        w.d_gate_out,w.d_compact_routes[bank],
                        cur_tile.n_routes,(int)n_ff,r33_native_dev.ptr);
                CUDA_CHECK(cudaGetLastError());
                std::vector<float> r33_native_host(gate_vals);
                CUDA_CHECK(cudaMemcpyAsync(
                        r33_native_host.data(),r33_native_dev.ptr,
                        gate_vals*sizeof(float),cudaMemcpyDeviceToHost,stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));

                if (r33_bf16_ok) {
                    r33_pair("BF16_CUBLAS_vs_NATIVE",
                            r33_bf16_cublas_host.data(),
                            r33_native_host.data(),gate_vals);
                    r33_pair("GROUPED_DG_vs_BF16_CUBLAS",
                            r32_dg_gate_host.data(),
                            r33_bf16_cublas_host.data(),gate_vals);
                    r33_pair("GROUPED_DG_vs_NATIVE",
                            r32_dg_gate_host.data(),
                            r33_native_host.data(),gate_vals);

                    for(int g=0;g<cur_tile.nt;++g){
                        const int lo=r32_bounds_host[(size_t)g];
                        const int hi=r32_bounds_host[(size_t)g+1];
                        if(hi<=lo) continue;
                        const size_t base=(size_t)lo*(size_t)n_ff;
                        const size_t vals=(size_t)(hi-lo)*(size_t)n_ff;
                        double se_bn=0.0,sr_bn=0.0,se_db=0.0,sr_db=0.0;
                        for(size_t q=0;q<vals;++q){
                            const double nv=r33_native_host[base+q];
                            const double bv=r33_bf16_cublas_host[base+q];
                            const double dv=r32_dg_gate_host[base+q];
                            const double eb=bv-nv, ed=dv-bv;
                            se_bn+=eb*eb; sr_bn+=nv*nv;
                            se_db+=ed*ed; sr_db+=bv*bv;
                        }
                        const double bn=sr_bn>0.0?std::sqrt(se_bn/sr_bn):0.0;
                        const double db=sr_db>0.0?std::sqrt(se_db/sr_db):0.0;
                        std::fprintf(stderr,
                                "R33_GROUP group=%d global_expert=%d rows=%d bf16_cublas_vs_native_nrmse=%.9g dg_vs_bf16_cublas_nrmse=%.9g\n",
                                g,r32_unique_host[(size_t)g],hi-lo,bn,db);
                    }
                } else {
                    std::fprintf(stderr,
                            "R33_COLD_GATE_THREEWAY status=bf16_cublas_oracle_failed type=%s k=%lld n=%lld groups=%lld\n",
                            ggml_type_name(r33_pw.type),
                            (long long)r33_pw.k,(long long)r33_pw.n,
                            (long long)r33_pw.groups);
                }
                std::fflush(stderr);

                auto r32_compare_compact = [&](const char * label,
                        const std::vector<float> & dg,
                        const float * route_shaped,
                        int width) {
                    const size_t vals = (size_t)cur_tile.n_routes * (size_t)width;
                    cuda_cold_gather_route_output_rows<<<
                            (unsigned)((vals + 255)/256),256,0,stream>>>(
                            route_shaped, w.d_compact_routes[bank],
                            cur_tile.n_routes, width, w.d_sorted_x);
                    CUDA_CHECK(cudaGetLastError());
                    std::vector<float> native(vals);
                    CUDA_CHECK(cudaMemcpyAsync(native.data(), w.d_sorted_x,
                            vals*sizeof(float), cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));

                    double se=0.0, sr=0.0, sae=0.0, mx=0.0;
                    size_t gt1e4=0, gt1e3=0, gt1e2=0;
                    long long first=-1;
                    for (size_t q=0; q<vals; ++q) {
                        const double e=(double)dg[q]-(double)native[q];
                        const double ae=std::fabs(e);
                        se+=e*e; sr+=(double)native[q]*(double)native[q]; sae+=ae;
                        mx=std::max(mx,ae);
                        if (ae>1e-4) ++gt1e4;
                        if (ae>1e-3) ++gt1e3;
                        if (ae>1e-2) ++gt1e2;
                        if (first < 0 && ae>1e-6) first=(long long)q;
                    }
                    const double rmse=vals?std::sqrt(se/(double)vals):0.0;
                    const double rr=vals?std::sqrt(sr/(double)vals):0.0;
                    std::fprintf(stderr,
                            "R32_STAGE_COMPARE stage=%s elems=%zu mae=%.9g rmse=%.9g ref_rms=%.9g nrmse=%.9g max_abs=%.9g gt1e-4=%zu gt1e-3=%zu gt1e-2=%zu first=%lld\n",
                            label, vals, vals?sae/(double)vals:0.0, rmse, rr,
                            rr>0.0?rmse/rr:0.0, mx, gt1e4,gt1e3,gt1e2,first);
                };

                r32_compare_compact("gate", r32_dg_gate_host, w.d_gate_out, (int)n_ff);
                r32_compare_compact("up",   r32_dg_up_host,   w.d_up_out,   (int)n_ff);

                size_t mapping_bad=0, duplicate_routes=0, missing_rows=0;
                std::vector<uint8_t> route_seen(routes,0);
                int owner=0;
                for (int row=0; row<cur_tile.n_routes; ++row) {
                    while (owner < cur_tile.nt &&
                           row >= r32_bounds_host[(size_t)owner+1]) ++owner;
                    if (owner >= cur_tile.nt ||
                        row < r32_bounds_host[(size_t)owner] ||
                        row >= r32_bounds_host[(size_t)owner+1]) {
                        ++missing_rows;
                        continue;
                    }
                    const int route=r29_routes_host[(size_t)row];
                    if (route < 0 || (size_t)route >= routes) {
                        ++mapping_bad;
                        continue;
                    }
                    if (route_seen[(size_t)route]) ++duplicate_routes;
                    route_seen[(size_t)route]=1;

                    const int tok=route/(int)n_used;
                    const int lane=route%(int)n_used;
                    int32_t global=-1;
                    std::memcpy(&global,
                            r32_original_ids_host.data() +
                            (size_t)tok*ids->nb[1] + (size_t)lane*ids->nb[0],
                            sizeof(global));
                    const int32_t native_local=r32_native_ids_host[(size_t)route];
                    const int32_t expected_global=r32_unique_host[(size_t)owner];
                    if (native_local != owner || global != expected_global) {
                        if (mapping_bad < 12) {
                            std::fprintf(stderr,
                                    "R32_MAP_BAD row=%d group=%d route=%d token=%d lane=%d global=%d expected_global=%d native_local=%d\n",
                                    row, owner, route, tok, lane, global,
                                    expected_global, native_local);
                        }
                        ++mapping_bad;
                    }
                }
                std::fprintf(stderr,
                        "R32_MAP_SUMMARY rows=%d groups=%d bounds_first=%d bounds_last=%d mapping_bad=%zu duplicate_routes=%zu missing_rows=%zu\n",
                        cur_tile.n_routes, cur_tile.nt,
                        r32_bounds_host.empty()?-1:r32_bounds_host.front(),
                        r32_bounds_host.empty()?-1:r32_bounds_host.back(),
                        mapping_bad, duplicate_routes, missing_rows);

                double ise=0.0, isr=0.0, imx=0.0;
                size_t ibad=0;
                long long ifirst=-1;
                const int64_t lane_dim=std::max<int64_t>(1,x->ne[1]);
                const size_t input_vals=(size_t)cur_tile.n_routes*(size_t)x->ne[0];
                for (int row=0; row<cur_tile.n_routes; ++row) {
                    const int route=r29_routes_host[(size_t)row];
                    const int tok=route/(int)n_used;
                    const int lane=route%(int)n_used;
                    const size_t base=(size_t)tok*x->nb[2] +
                            (size_t)(lane % lane_dim)*x->nb[1];
                    for (int64_t col=0; col<x->ne[0]; ++col) {
                        float ref=0.0f;
                        std::memcpy(&ref, r32_x_host.data()+base+(size_t)col*x->nb[0],
                                sizeof(ref));
                        const float got=r32_dg_input_host[
                                (size_t)row*(size_t)x->ne[0]+(size_t)col];
                        const double e=(double)got-(double)ref;
                        const double ae=std::fabs(e);
                        ise+=e*e; isr+=(double)ref*(double)ref; imx=std::max(imx,ae);
                        if (ae>1e-7) {
                            ++ibad;
                            if (ifirst < 0)
                                ifirst=(long long)((size_t)row*(size_t)x->ne[0]+(size_t)col);
                        }
                    }
                }
                const double irmse=input_vals?std::sqrt(ise/(double)input_vals):0.0;
                const double irms=input_vals?std::sqrt(isr/(double)input_vals):0.0;
                std::fprintf(stderr,
                        "R32_INPUT_COMPARE elems=%zu differing=%zu rmse=%.9g ref_rms=%.9g nrmse=%.9g max_abs=%.9g first=%lld lane_dim=%lld\n",
                        input_vals, ibad, irmse, irms, irms>0.0?irmse/irms:0.0,
                        imx, ifirst, (long long)lane_dim);
                std::fflush(stderr);
            }

            const int blocks_i = (int)((interm + 255)/256);
            cuda_cold_swiglu<<<blocks_i,256,0,stream>>>(w.d_gate_out,w.d_up_out,w.d_act,interm);
            CUDA_CHECK(cudaGetLastError());

            if (r32_stage_compare) {
                const size_t vals=(size_t)cur_tile.n_routes*(size_t)n_ff;
                cuda_cold_gather_route_output_rows<<<
                        (unsigned)((vals+255)/256),256,0,stream>>>(
                        w.d_act,w.d_compact_routes[bank],cur_tile.n_routes,
                        (int)n_ff,w.d_sorted_x);
                CUDA_CHECK(cudaGetLastError());
                std::vector<float> native(vals);
                CUDA_CHECK(cudaMemcpyAsync(native.data(),w.d_sorted_x,
                        vals*sizeof(float),cudaMemcpyDeviceToHost,stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                double se=0.0,sr=0.0,mx=0.0;
                for(size_t q=0;q<vals;++q){
                    const double e=(double)r32_dg_act_host[q]-(double)native[q];
                    se+=e*e; sr+=(double)native[q]*(double)native[q];
                    mx=std::max(mx,std::fabs(e));
                }
                const double rmse=vals?std::sqrt(se/(double)vals):0.0;
                const double rr=vals?std::sqrt(sr/(double)vals):0.0;
                std::fprintf(stderr,
                        "R32_STAGE_COMPARE stage=swiglu elems=%zu rmse=%.9g ref_rms=%.9g nrmse=%.9g max_abs=%.9g\n",
                        vals,rmse,rr,rr>0.0?rmse/rr:0.0,mx);
                std::fflush(stderr);
            }
            ggml_tensor act = cuda_cold_f32_tensor(w.d_act, dst->buffer, n_ff, n_used, n_tokens);
            ggml_tensor dout = cuda_cold_f32_tensor(w.d_down_out, dst->buffer, n_out, n_used, n_tokens);
            dout.op=GGML_OP_MUL_MAT_ID; dout.src[0]=&wd; dout.src[1]=&act; dout.src[2]=&lid;
            cuda_mark_repeat_sentinel_mmid(&dout);
            ggml_cuda_mul_mat_id(ctx, &dout);

            if (r29_compare_tile) {
                GGML_ASSERT(n_out <= x->ne[0]);
                const size_t nvals = (size_t)cur_tile.n_routes * (size_t)n_out;
                cuda_cold_gather_route_output_rows<<<
                        (unsigned)((nvals + 255)/256),256,0,stream>>>(
                        w.d_down_out, w.d_compact_routes[bank],
                        cur_tile.n_routes, (int)n_out, w.d_sorted_x);
                CUDA_CHECK(cudaGetLastError());

                std::vector<float> native_host(nvals);
                CUDA_CHECK(cudaMemcpyAsync(native_host.data(), w.d_sorted_x,
                        nvals*sizeof(float), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));

                double se = 0.0;
                double sr = 0.0;
                double sae = 0.0;
                double max_abs = 0.0;
                size_t gt1e4 = 0, gt1e3 = 0, gt1e2 = 0;
                size_t first_bad = (size_t)-1;
                double first_dg = 0.0, first_native = 0.0;

                struct row_stat {
                    int row;
                    int route;
                    int token;
                    int lane;
                    double rmse;
                    double nrmse;
                    double max_abs;
                };
                std::vector<row_stat> row_stats;
                row_stats.reserve((size_t)cur_tile.n_routes);

                for (int row = 0; row < cur_tile.n_routes; ++row) {
                    double rse = 0.0, rsr = 0.0, rmax = 0.0;
                    const size_t base = (size_t)row * (size_t)n_out;
                    for (int64_t col = 0; col < n_out; ++col) {
                        const size_t idx = base + (size_t)col;
                        const double dv = (double)r29_dg_down_host[idx];
                        const double nv = (double)native_host[idx];
                        const double err = dv - nv;
                        const double ae = std::fabs(err);
                        se += err*err;
                        sr += nv*nv;
                        sae += ae;
                        rse += err*err;
                        rsr += nv*nv;
                        rmax = std::max(rmax, ae);
                        max_abs = std::max(max_abs, ae);
                        if (ae > 1e-4) ++gt1e4;
                        if (ae > 1e-3) ++gt1e3;
                        if (ae > 1e-2) ++gt1e2;
                        if (first_bad == (size_t)-1 && ae > 1e-6) {
                            first_bad = idx;
                            first_dg = dv;
                            first_native = nv;
                        }
                    }
                    const double rr = std::sqrt(rse/(double)n_out);
                    const double nr = std::sqrt(rsr/(double)n_out);
                    const int route = r29_routes_host[(size_t)row];
                    row_stats.push_back({
                        row, route, route/(int)n_used, route%(int)n_used,
                        rr, nr > 0.0 ? rr/nr : 0.0, rmax
                    });
                }

                const double rmse = nvals ? std::sqrt(se/(double)nvals) : 0.0;
                const double ref_rms = nvals ? std::sqrt(sr/(double)nvals) : 0.0;
                const double mae = nvals ? sae/(double)nvals : 0.0;
                std::fprintf(stderr,
                        "R29_COLD_COMPARE tile_experts=%d routes=%d max_m=%d elems=%zu mae=%.9g rmse=%.9g ref_rms=%.9g nrmse=%.9g max_abs=%.9g gt1e-4=%zu gt1e-3=%zu gt1e-2=%zu first=%lld first_dg=%.9g first_native=%.9g\n",
                        cur_tile.nt, cur_tile.n_routes, cur_tile.max_m, nvals,
                        mae, rmse, ref_rms, ref_rms > 0.0 ? rmse/ref_rms : 0.0,
                        max_abs, gt1e4, gt1e3, gt1e2,
                        first_bad == (size_t)-1 ? -1LL : (long long)first_bad,
                        first_dg, first_native);
                if (r32_stage_compare) {
                    std::fprintf(stderr,
                            "R32_STAGE_COMPARE stage=down elems=%zu mae=%.9g rmse=%.9g ref_rms=%.9g nrmse=%.9g max_abs=%.9g gt1e-4=%zu gt1e-3=%zu gt1e-2=%zu first=%lld\n",
                            nvals, mae, rmse, ref_rms,
                            ref_rms > 0.0 ? rmse/ref_rms : 0.0,
                            max_abs, gt1e4, gt1e3, gt1e2,
                            first_bad == (size_t)-1 ? -1LL : (long long)first_bad);
                }

                std::sort(row_stats.begin(), row_stats.end(),
                        [](const row_stat & a, const row_stat & b) {
                            return a.rmse > b.rmse;
                        });
                for (size_t rank = 0; rank < std::min<size_t>(12, row_stats.size()); ++rank) {
                    const auto & rr = row_stats[rank];
                    std::fprintf(stderr,
                            "R29_COLD_ROW rank=%zu row=%d route=%d token=%d lane=%d rmse=%.9g nrmse=%.9g max_abs=%.9g\n",
                            rank, rr.row, rr.route, rr.token, rr.lane,
                            rr.rmse, rr.nrmse, rr.max_abs);
                }
                std::fflush(stderr);
            }

            const int blocks_o = (int)((down_elems + 255)/256);
            cuda_cold_accum<<<blocks_o,256,0,stream>>>((float *)dst->data,w.d_down_out,down_elems);
            CUDA_CHECK(cudaGetLastError());
            g_cuda_moe_cold_internal = false;
        }
        CUDA_CHECK(cudaEventRecord(w.compute_done[bank], stream));
        w.bank_live[bank] = true;

        // Queue the next compressed tile only after current compute is enqueued;
        // the independent copy stream can now overlap PCIe DMA with DG/MMVQ.
        if (ti + 1 < ntiles) cur_tile = prepare_tile(ti + 1);
    }
    CUDA_CHECK(cudaEventRecord(dw.workspace_done, stream));
    dw.workspace_live = true;
    const uint64_t calls = g_cuda_cold_calls.fetch_add(1, std::memory_order_relaxed) + 1;
    g_cuda_cold_experts.fetch_add((uint64_t)n_cold, std::memory_order_relaxed);
    if (cuda_cold_stats_enabled() && (calls == 1 || (calls & 255u) == 0)) {
        GGML_LOG_INFO("R4.5.0 CUDA staged-cold stats: calls=%" PRIu64 " cold_experts=%" PRIu64
                      " h2d_mib=%.2f mailbox_kib=%.2f mapped_experts=%" PRIu64 " mapped_routes=%" PRIu64 "\n",
                calls, g_cuda_cold_experts.load(std::memory_order_relaxed),
                g_cuda_cold_h2d_bytes.load(std::memory_order_relaxed)/1048576.0,
                g_cuda_cold_mailbox_bytes.load(std::memory_order_relaxed)/1024.0,
                g_cuda_mapped_experts.load(std::memory_order_relaxed),
                g_cuda_mapped_routes.load(std::memory_order_relaxed));
    }
}


static void ggml_cuda_moe_cold_gpu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_moe_cold_gpu_impl(ctx, dst, nullptr);
}


static std::atomic<uint64_t> g_h200_dense_dg_calls{0};

static void ggml_cuda_h200_dg_matmul(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    uintptr_t wp = 0;
    memcpy(&wp, dst->op_params, sizeof(wp));
    const ggml_tensor * w = (const ggml_tensor *)wp;
    const ggml_tensor * a = dst->src[0];
    if (!w || !a) GGML_ABORT("H200 DG matmul missing weight/input");
    if (a->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) GGML_ABORT("H200 DG matmul requires F32 activation/output");
    if (w->ne[2] != 1 || w->ne[3] != 1 || !ggml_is_contiguous(a) || !ggml_is_contiguous(dst)) {
        GGML_ABORT("H200 DG single-copy requires 2-D weight and contiguous activation/output");
    }
    if (!ggml_cuda_deepgemm_dense_explicit(ctx, w, a, dst)) {
        GGML_LOG_ERROR("H200 single-copy DG rejection detail: weight=%s wt=%s"
                       " W=[%lld,%lld,%lld,%lld] act=%s at=%s"
                       " A=[%lld,%lld,%lld,%lld] dst=%s dt=%s"
                       " D=[%lld,%lld,%lld,%lld] a_contig=%d d_contig=%d\n",
                w->name, ggml_type_name(w->type),
                (long long) w->ne[0], (long long) w->ne[1],
                (long long) w->ne[2], (long long) w->ne[3],
                a->name, ggml_type_name(a->type),
                (long long) a->ne[0], (long long) a->ne[1],
                (long long) a->ne[2], (long long) a->ne[3],
                dst->name, ggml_type_name(dst->type),
                (long long) dst->ne[0], (long long) dst->ne[1],
                (long long) dst->ne[2], (long long) dst->ne[3],
                (int) ggml_is_contiguous(a), (int) ggml_is_contiguous(dst));
        const bool strict = !getenv("LLAMA_H200_DG_STRICT") || atoi(getenv("LLAMA_H200_DG_STRICT")) != 0;
        if (strict) {
            GGML_ABORT("H200 single-copy DG matmul rejected; disable LLAMA_H200_DG_SINGLE_COPY for generic CUDA fallback");
        }
        GGML_ABORT("H200 DG non-strict fallback unavailable for host-only single-copy weight");
    }
    const uint64_t n = g_h200_dense_dg_calls.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n == 1) {
        GGML_LOG_INFO("H200 DG-native dense path active: first=%s shape=[%lld,%lld] M=%lld\n",
                w->name, (long long)w->ne[0], (long long)w->ne[1], (long long)ggml_nrows(a));
    }
}

static std::atomic<uint64_t> g_h200_routed_prefill_calls{0};
static std::atomic<uint64_t> g_h200_routed_decode_calls{0};

static void ggml_cuda_h200_moe_routed(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    struct params_t { int32_t layer_id; int32_t reserved; int64_t n_out; } p{};
    memcpy(&p, dst->op_params, sizeof(p));
    cuda_h200_entry * hp = cuda_h200_lookup(p.layer_id);
    if (!hp) GGML_ABORT("H200 routed MoE layer is not registered");
    cuda_h200_entry & h = *hp;
    if (ctx.device != h.d.cuda_device) GGML_ABORT("H200 routed MoE device mismatch");
    const ggml_tensor * x = dst->src[0];
    const ggml_tensor * ids = dst->src[1];
    GGML_ASSERT(x && ids && x->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32);
    const int64_t n_used = ids->ne[0];
    const int64_t n_tokens = ids->ne[1];
    const int64_t n_ff = h.d.gate->ne[1];
    const int64_t n_out = h.d.down->ne[1];
    const size_t routes = (size_t)n_used * (size_t)n_tokens;
    const size_t input_elems = (size_t)x->ne[0] * routes;
    const size_t interm = (size_t)n_ff * routes;
    const size_t down_elems = (size_t)n_out * routes;
    const bool prefill = n_tokens > std::max<int32_t>(1, h.d.decode_native_max_tokens);
    static std::atomic<uint64_t> r23_routed_entries{0};
    const uint64_t r23_entry = r23_routed_entries.fetch_add(1, std::memory_order_relaxed) + 1;
    if (r23_entry <= 64) {
        GGML_LOG_INFO("R23_ROUTED_ENTRY call=%" PRIu64 " layer=%d tokens=%lld prefill=%d\n",
                r23_entry, p.layer_id, (long long)n_tokens, (int)prefill);
    }

    // First execute only the misses.  This reuses the R2 bounded two-bank
    // pinned staging pipeline.  In prefill it selects masked DeepGEMM; in
    // decode it selects native compressed MMVQ/MMQ.  It clears dst and writes
    // cold route slots only, which gives the resident branch below a clean
    // accumulation target.
    ggml_tensor cold = *dst;
    cold.op = GGML_OP_MOE_COLD_GPU;
    cold.src[0] = (ggml_tensor *) x;
    cold.src[1] = (ggml_tensor *) ids;
    for (int i = 2; i < GGML_MAX_SRC; ++i) cold.src[i] = nullptr;
    ggml_set_op_params(&cold, &h.cold_handle, sizeof(h.cold_handle));
    ggml_cuda_moe_cold_gpu_impl(ctx, &cold, &h);

    if (!h.d.gate_hot || !h.d.up_hot || !h.d.down_hot || !h.d.lut_device) {
        if (h.d.flags & GGML_CUDA_H200_MOE_F_STRICT_GPU) {
            GGML_ABORT("H200 routed MoE missing resident bank/LUT");
        }
        return;
    }

    // Resident routes never leave CUDA. The LUT maps logical expert ids to
    // compact HBM slots; cold routes map to the zero sentinel. This is the
    // decode path's critical invariant: router -> residency lookup -> MMVQ.
    cuda_cold_device_workspace & dw = cuda_cold_workspace_for_device(ctx.device);
    std::lock_guard<std::mutex> lock(dw.mu);
    cuda_cold_workspace & w = dw.w;
    const int tile_cap = std::max(4, std::min(64, h.d.prefill_tile_experts));
    cuda_cold_entry * cold_ep = cuda_cold_lookup(h.cold_handle);
    if (!cold_ep) GGML_ABORT("H200 routed MoE lost host staging descriptor");
    cuda_cold_ensure(*cold_ep, dw, tile_cap, routes, input_elems, interm, down_elems);
    cudaStream_t stream = ctx.stream();

    const int blocks_r = (int)((routes + 255) / 256);
    cuda_cold_remap_routes<<<blocks_r,256,0,stream>>>(
            (const int32_t *)ids->data, (int64_t)(ids->nb[1]/sizeof(int32_t)),
            (int)n_used, (int)n_tokens, (const int32_t *)h.d.lut_device->data, w.d_hot_ids);
    CUDA_CHECK(cudaGetLastError());

    ggml_tensor lid = cuda_cold_ids_tensor(w.d_hot_ids, dst->buffer, n_used, n_tokens);
    ggml_tensor go = cuda_cold_f32_tensor(w.d_gate_out, dst->buffer, n_ff, n_used, n_tokens);
    ggml_tensor uo = cuda_cold_f32_tensor(w.d_up_out, dst->buffer, n_ff, n_used, n_tokens);
    ggml_tensor act = cuda_cold_f32_tensor(w.d_act, dst->buffer, n_ff, n_used, n_tokens);
    go.op = GGML_OP_MUL_MAT_ID; go.src[0]=(ggml_tensor *)h.d.gate_hot; go.src[1]=(ggml_tensor *)x; go.src[2]=&lid;
    uo.op = GGML_OP_MUL_MAT_ID; uo.src[0]=(ggml_tensor *)h.d.up_hot;   uo.src[1]=(ggml_tensor *)x; uo.src[2]=&lid;
    cuda_mark_repeat_sentinel_mmid(&go);
    cuda_mark_repeat_sentinel_mmid(&uo);

    // R43_HOT_MMVQ_FUSION
    //
    // The ordinary CUDA graph optimizer already knows how to fuse
    //   gate MMVQ + up MMVQ + SwiGLU
    // into one quantized vector kernel. H200_MOE_ROUTED is a dynamic graph
    // barrier and internally calls ggml_cuda_mul_mat_id(), so that optimizer
    // can never see these three operations. Invoke the already-existing fused
    // primitive directly for resident decode routes.
    //
    // Qualification is fail-closed. In validation mode, each routed layer's
    // first eligible decode call executes BOTH fused and ordinary paths,
    // compares the post-SwiGLU tensor, and commits the ordinary result for that
    // first call. Only a passing layer may use fused output on later tokens.
    static std::array<std::atomic<int>, 512> r43_layer_state{}; // 0 unknown, 1 pass, -1 fail
    static std::atomic<uint64_t> r43_fused_calls{0};
    static std::atomic<uint64_t> r43_validation_pass{0};
    static std::atomic<uint64_t> r43_validation_fail{0};

    const bool r43_validate = [] {
        const char * e = std::getenv("LLAMA_H200_MMVQ_FUSION_VALIDATE");
        return e && *e && std::atoi(e) != 0;
    }();
    const bool r43_layer_index_ok = p.layer_id >= 0 && p.layer_id < (int32_t)r43_layer_state.size();
    const bool r43_eligible =
            !prefill &&
            r43_layer_index_ok &&
            down_elems >= interm &&
            h.d.gate_hot->type == h.d.up_hot->type &&
            ggml_cuda_mmvq_fusion_bench_enabled() &&
            ggml_cuda_should_fuse_mul_mat_vec_q(&go) &&
            ggml_cuda_should_fuse_mul_mat_vec_q(&uo);

    bool r43_use_fused = false;
    int r43_state = r43_layer_index_ok
            ? r43_layer_state[(size_t)p.layer_id].load(std::memory_order_relaxed)
            : -1;

    if (r43_eligible && r43_validate && r43_state == 0) {
        // d_down_out is larger than d_act for GLM-5.2 (6144 vs 2048 wide) and
        // is dead here until the subsequent down projection, so it is a safe
        // temporary fused-activation oracle buffer.
        ggml_tensor fused_act = cuda_cold_f32_tensor(
                w.d_down_out, dst->buffer, n_ff, n_used, n_tokens);
        fused_act.op = GGML_OP_GLU;

        ggml_cuda_mm_fusion_args_host fusion_data{};
        fusion_data.gate = h.d.gate_hot;
        fusion_data.glu_op = GGML_GLU_OP_SWIGLU;

        ggml_cuda_mul_mat_vec_q(
                ctx, h.d.up_hot, x, &lid, &fused_act, &fusion_data);

        // Trusted reference: the exact resident decode path used through R42.
        ggml_cuda_mul_mat_id(ctx, &go);
        ggml_cuda_mul_mat_id(ctx, &uo);
        cuda_cold_swiglu<<<(unsigned)((interm + 255)/256),256,0,stream>>>(
                w.d_gate_out, w.d_up_out, w.d_act, interm);
        CUDA_CHECK(cudaGetLastError());

        std::vector<float> fused_host(interm);
        std::vector<float> ref_host(interm);
        CUDA_CHECK(cudaMemcpyAsync(fused_host.data(), w.d_down_out,
                interm*sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(ref_host.data(), w.d_act,
                interm*sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        double se = 0.0, sr = 0.0, max_abs = 0.0, sae = 0.0;
        size_t gt1e4 = 0, gt1e3 = 0;
        for (size_t q = 0; q < interm; ++q) {
            const double err = (double)fused_host[q] - (double)ref_host[q];
            const double ae = std::fabs(err);
            se += err*err;
            sr += (double)ref_host[q]*(double)ref_host[q];
            sae += ae;
            max_abs = std::max(max_abs, ae);
            if (ae > 1e-4) ++gt1e4;
            if (ae > 1e-3) ++gt1e3;
        }
        const double rmse = interm ? std::sqrt(se/(double)interm) : 0.0;
        const double ref_rms = interm ? std::sqrt(sr/(double)interm) : 0.0;
        const double nrmse = ref_rms > 0.0 ? rmse/ref_rms : 0.0;

        // This compares two execution schedules over the SAME quantized
        // weights, not quantization against a higher-precision oracle. Require
        // tight agreement. The 0.5% NRMSE / 5e-3 absolute guard is still far
        // tighter than the quantization error already accepted by the model.
        const bool pass = nrmse <= 0.005 && max_abs <= 0.005;
        r43_layer_state[(size_t)p.layer_id].store(
                pass ? 1 : -1, std::memory_order_relaxed);
        if (pass) r43_validation_pass.fetch_add(1, std::memory_order_relaxed);
        else      r43_validation_fail.fetch_add(1, std::memory_order_relaxed);

        GGML_LOG_INFO(
                "R43_HOT_FUSION_VALIDATE layer=%d type=%s elems=%zu mae=%.9g "
                "rmse=%.9g ref_rms=%.9g nrmse=%.9g max_abs=%.9g "
                "gt1e-4=%zu gt1e-3=%zu status=%s\n",
                p.layer_id, ggml_type_name(h.d.up_hot->type), interm,
                interm ? sae/(double)interm : 0.0,
                rmse, ref_rms, nrmse, max_abs, gt1e4, gt1e3,
                pass ? "PASS" : "FAIL");

        // The first call intentionally keeps the ordinary reference already
        // present in d_act. Later calls may commit fusion if this layer passed.
        r43_state = pass ? 1 : -1;
    } else if (r43_eligible && !r43_validate) {
        // Production mode is enabled only by the existing validation marker
        // (or an explicit FORCE override), so no per-process revalidation is
        // necessary.
        r43_state = 1;
    }

    if (r43_eligible && r43_state == 1 &&
            (!r43_validate ||
             r43_layer_state[(size_t)p.layer_id].load(std::memory_order_relaxed) == 1)) {
        // In validation mode, avoid using fused output on the same call that
        // performed the A/B comparison; d_act currently contains the trusted
        // reference. Detect first-call validation by checking whether this is
        // still the first routed decode invocation for the layer via a local
        // one-shot flag encoded below.
        static std::array<std::atomic<bool>, 512> r43_validated_once{};
        bool just_validated = false;
        if (r43_validate) {
            bool expected = false;
            just_validated = r43_validated_once[(size_t)p.layer_id].compare_exchange_strong(
                    expected, true, std::memory_order_relaxed);
        }

        if (!just_validated) {
            ggml_cuda_mm_fusion_args_host fusion_data{};
            fusion_data.gate = h.d.gate_hot;
            fusion_data.glu_op = GGML_GLU_OP_SWIGLU;
            act.op = GGML_OP_GLU;
            ggml_cuda_mul_mat_vec_q(ctx, h.d.up_hot, x, &lid, &act, &fusion_data);
            const uint64_t fc = r43_fused_calls.fetch_add(1, std::memory_order_relaxed) + 1;
            if (fc <= 16) {
                GGML_LOG_INFO(
                        "R43_HOT_MMVQ_FUSION active call=%" PRIu64
                        " layer=%d type=%s tokens=%lld routes=%zu\n",
                        fc, p.layer_id, ggml_type_name(h.d.up_hot->type),
                        (long long)n_tokens, routes);
            }
            r43_use_fused = true;
        }
    }

    if (!r43_use_fused) {
        // Deliberately do not set g_cuda_moe_cold_internal here. Large prefill
        // batches are allowed to enter the masked/tiled DeepGEMM planner;
        // decode batches remain on native compressed MMVQ/MMQ.
        // If validation ran above, d_act already contains the reference.
        const bool reference_already_done =
                r43_eligible && r43_validate && r43_state != 0;
        if (!reference_already_done) {
            ggml_cuda_mul_mat_id(ctx, &go);
            ggml_cuda_mul_mat_id(ctx, &uo);
            cuda_cold_swiglu<<<(unsigned)((interm + 255)/256),256,0,stream>>>(
                    w.d_gate_out, w.d_up_out, w.d_act, interm);
            CUDA_CHECK(cudaGetLastError());
        }
    }
    ggml_tensor dout = cuda_cold_f32_tensor(w.d_down_out, dst->buffer, n_out, n_used, n_tokens);
    dout.op=GGML_OP_MUL_MAT_ID; dout.src[0]=(ggml_tensor *)h.d.down_hot; dout.src[1]=&act; dout.src[2]=&lid;
    cuda_mark_repeat_sentinel_mmid(&dout);
    ggml_cuda_mul_mat_id(ctx, &dout);
    cuda_cold_accum<<<(unsigned)((down_elems + 255)/256),256,0,stream>>>(
            (float *)dst->data, w.d_down_out, down_elems);
    CUDA_CHECK(cudaGetLastError());

    const uint64_t calls = prefill
        ? g_h200_routed_prefill_calls.fetch_add(1, std::memory_order_relaxed) + 1
        : g_h200_routed_decode_calls.fetch_add(1, std::memory_order_relaxed) + 1;
    if (calls == 1) {
        GGML_LOG_INFO("H200 routed %s path active: layer=%d tokens=%lld planner=%s\n",
                prefill ? "PREFILL" : "DECODE", p.layer_id, (long long)n_tokens,
                prefill ? "masked-DG/native-M partition" : "resident-MMVQ + staged-miss");
    }
}


static bool ggml_cuda_compute_forward(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst) {
    switch (dst->op) {
        case GGML_OP_ARGMAX:
            ggml_cuda_argmax(ctx, dst);
            break;
        case GGML_OP_COUNT_EQUAL:
            ggml_cuda_count_equal(ctx, dst);
            break;
        case GGML_OP_REPEAT:
            ggml_cuda_op_repeat(ctx, dst);
            break;
        case GGML_OP_REPEAT_BACK:
            ggml_cuda_op_repeat_back(ctx, dst);
            break;
        case GGML_OP_GET_ROWS:
            ggml_cuda_op_get_rows(ctx, dst);
            break;
        case GGML_OP_GET_ROWS_BACK:
            ggml_cuda_op_get_rows_back(ctx, dst);
            break;
        case GGML_OP_SET_ROWS:
            ggml_cuda_op_set_rows(ctx, dst);
            break;
        case GGML_OP_SET:
            ggml_cuda_op_set(ctx, dst);
            break;
        case GGML_OP_DUP:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_CPY:
            ggml_cuda_cpy(ctx, dst->src[0], dst->src[1]);
            break;
        case GGML_OP_CONT:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_ADD:
        case GGML_OP_ADD1: // TODO: more efficient implementation
            ggml_cuda_op_add(ctx, dst);
            break;
        case GGML_OP_ADD_ID:
            ggml_cuda_op_add_id(ctx, dst);
            break;
        case GGML_OP_SUB:
            ggml_cuda_op_sub(ctx, dst);
            break;
        case GGML_OP_ACC:
            ggml_cuda_op_acc(ctx, dst);
            break;
        case GGML_OP_MUL:
            ggml_cuda_op_mul(ctx, dst);
            break;
        case GGML_OP_DIV:
            ggml_cuda_op_div(ctx, dst);
            break;
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(dst)) {
                case GGML_UNARY_OP_ABS:
                    ggml_cuda_op_abs(ctx, dst);
                    break;
                case GGML_UNARY_OP_SGN:
                    ggml_cuda_op_sgn(ctx, dst);
                    break;
                case GGML_UNARY_OP_NEG:
                    ggml_cuda_op_neg(ctx, dst);
                    break;
                case GGML_UNARY_OP_STEP:
                    ggml_cuda_op_step(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU:
                    ggml_cuda_op_gelu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SILU:
                    ggml_cuda_op_silu(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_ERF:
                    ggml_cuda_op_gelu_erf(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_QUICK:
                    ggml_cuda_op_gelu_quick(ctx, dst);
                    break;
                case GGML_UNARY_OP_TANH:
                    ggml_cuda_op_tanh(ctx, dst);
                    break;
                case GGML_UNARY_OP_RELU:
                    ggml_cuda_op_relu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SIGMOID:
                    ggml_cuda_op_sigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSIGMOID:
                    ggml_cuda_op_hardsigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSWISH:
                    ggml_cuda_op_hardswish(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXP:
                    ggml_cuda_op_exp(ctx, dst);
                    break;
                case GGML_UNARY_OP_ELU:
                    ggml_cuda_op_elu(ctx, dst);
                    break;
                case GGML_UNARY_OP_XIELU:
                    ggml_cuda_op_xielu(ctx, dst);
                    break;
                case GGML_UNARY_OP_FLOOR:
                    ggml_cuda_op_floor(ctx, dst);
                    break;
                case GGML_UNARY_OP_CEIL:
                    ggml_cuda_op_ceil(ctx, dst);
                    break;
                case GGML_UNARY_OP_ROUND:
                    ggml_cuda_op_round(ctx, dst);
                    break;
                case GGML_UNARY_OP_TRUNC:
                    ggml_cuda_op_trunc(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXPM1:
                    ggml_cuda_op_expm1(ctx, dst);
                    break;
                case GGML_UNARY_OP_SOFTPLUS:
                    ggml_cuda_op_softplus(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(dst)) {
                case GGML_GLU_OP_REGLU:
                    ggml_cuda_op_reglu(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU:
                    ggml_cuda_op_geglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU:
                    ggml_cuda_op_swiglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_OAI:
                    ggml_cuda_op_swiglu_oai(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_ERF:
                    ggml_cuda_op_geglu_erf(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_QUICK:
                    ggml_cuda_op_geglu_quick(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_NORM:
            ggml_cuda_op_norm(ctx, dst);
            break;
        case GGML_OP_GROUP_NORM:
            ggml_cuda_op_group_norm(ctx, dst);
            break;
        case GGML_OP_L2_NORM:
            ggml_cuda_op_l2_norm(ctx, dst);
            break;
        case GGML_OP_CONCAT:
            ggml_cuda_op_concat(ctx, dst);
            break;
        case GGML_OP_UPSCALE:
            ggml_cuda_op_upscale(ctx, dst);
            break;
        case GGML_OP_PAD:
            ggml_cuda_op_pad(ctx, dst);
            break;
        case GGML_OP_PAD_REFLECT_1D:
            ggml_cuda_op_pad_reflect_1d(ctx, dst);
            break;
        case GGML_OP_ARANGE:
            ggml_cuda_op_arange(ctx, dst);
            break;
        case GGML_OP_TIMESTEP_EMBEDDING:
            ggml_cuda_op_timestep_embedding(ctx, dst);
            break;
        case GGML_OP_LEAKY_RELU:
            ggml_cuda_op_leaky_relu(ctx, dst);
            break;
        case GGML_OP_SILU_BACK:
            ggml_cuda_op_silu_back(ctx, dst);
            break;
        case GGML_OP_RMS_NORM:
            ggml_cuda_op_rms_norm(ctx, dst);
            break;
        case GGML_OP_RMS_NORM_BACK:
            ggml_cuda_op_rms_norm_back(ctx, dst);
            break;
        case GGML_OP_MUL_MAT:
            ggml_cuda_mul_mat(ctx, dst->src[0], dst->src[1], dst);
            break;
        case GGML_OP_MUL_MAT_ID:
            ggml_cuda_mul_mat_id(ctx, dst);
            break;
        case GGML_OP_MOE_COLD_GPU:
            ggml_cuda_moe_cold_gpu(ctx, dst);
            break;
        case GGML_OP_H200_MOE_ROUTED: {
            // H200 R9: prove scheduler/backend assignment reached CUDA even if
            // the routed runtime exits before its planner-completion marker.
            static std::atomic<uint64_t> h200_r9_dispatches{0};
            const uint64_t n = h200_r9_dispatches.fetch_add(1, std::memory_order_relaxed) + 1;
            if (n <= 16) {
                int32_t layer_id = -1;
                memcpy(&layer_id, dst->op_params, sizeof(layer_id));
                GGML_LOG_INFO("H200_R9_CUDA_DISPATCH: call=%" PRIu64 " layer=%d node=%s\n", n, layer_id, dst->name);
            }
            ggml_cuda_h200_moe_routed(ctx, dst);
        } break;
        case GGML_OP_H200_DG_MATMUL:
            ggml_cuda_h200_dg_matmul(ctx, dst);
            break;
        case GGML_OP_OUT_PROD:
            ggml_cuda_out_prod(ctx, dst);
            break;
        case GGML_OP_SCALE:
            ggml_cuda_op_scale(ctx, dst);
            break;
        case GGML_OP_SQR:
            ggml_cuda_op_sqr(ctx, dst);
            break;
        case GGML_OP_SQRT:
            ggml_cuda_op_sqrt(ctx, dst);
            break;
        case GGML_OP_SIN:
            ggml_cuda_op_sin(ctx, dst);
            break;
        case GGML_OP_COS:
            ggml_cuda_op_cos(ctx, dst);
            break;
        case GGML_OP_CLAMP:
            ggml_cuda_op_clamp(ctx, dst);
            break;
        case GGML_OP_LOG:
            ggml_cuda_op_log(ctx, dst);
            break;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
                break;
        case GGML_OP_DIAG:
            ggml_cuda_op_diag(ctx, dst);
            break;
        case GGML_OP_DIAG_MASK_INF:
            ggml_cuda_op_diag_mask_inf(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX:
            ggml_cuda_op_soft_max(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX_BACK:
            ggml_cuda_op_soft_max_back(ctx, dst);
            break;
        case GGML_OP_ROPE:
            ggml_cuda_op_rope(ctx, dst);
            break;
        case GGML_OP_ROPE_BACK:
            ggml_cuda_op_rope_back(ctx, dst);
            break;
        case GGML_OP_ROLL:
            ggml_cuda_op_roll(ctx, dst);
            break;
        case GGML_OP_IM2COL:
            ggml_cuda_op_im2col(ctx, dst);
            break;
        case GGML_OP_IM2COL_3D:
            ggml_cuda_op_im2col_3d(ctx, dst);
            break;
        case GGML_OP_CONV_2D:
            ggml_cuda_op_conv2d(ctx, dst);
            break;
        case GGML_OP_CONV_2D_DW:
            ggml_cuda_op_conv2d_dw(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_2D:
            ggml_cuda_conv_2d_transpose_p0(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            ggml_cuda_op_conv_transpose_1d(ctx,dst);
            break;
        case GGML_OP_COL2IM_1D:
            ggml_cuda_op_col2im_1d(ctx, dst);
            break;
        case GGML_OP_POOL_2D:
            ggml_cuda_op_pool2d(ctx, dst);
            break;
        case GGML_OP_SUM:
            ggml_cuda_op_sum(ctx, dst);
            break;
        case GGML_OP_CUMSUM:
            ggml_cuda_op_cumsum(ctx, dst);
            break;
        case GGML_OP_SUM_ROWS:
            ggml_cuda_op_sum_rows(ctx, dst);
            break;
        case GGML_OP_MEAN:
            ggml_cuda_op_mean(ctx, dst);
            break;
        case GGML_OP_SSM_CONV:
            ggml_cuda_op_ssm_conv(ctx, dst);
            break;
        case GGML_OP_SSM_SCAN:
            ggml_cuda_op_ssm_scan(ctx, dst);
            break;
        case GGML_OP_TOP_K:
            ggml_cuda_op_top_k(ctx, dst);
            break;
        case GGML_OP_ARGSORT:
            ggml_cuda_op_argsort(ctx, dst);
            break;
        case GGML_OP_FLASH_ATTN_EXT:
            ggml_cuda_flash_attn_ext(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS:
            ggml_cuda_cross_entropy_loss(ctx, dst);
            break;
        case GGML_OP_TRI:
            ggml_cuda_op_tri(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV6:
            ggml_cuda_op_rwkv_wkv6(ctx, dst);
            break;
        case GGML_OP_GATED_LINEAR_ATTN:
            ggml_cuda_op_gated_linear_attn(ctx, dst);
            break;
        case GGML_OP_GATED_DELTA_NET:
            ggml_cuda_op_gated_delta_net(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_COMB:
            ggml_cuda_op_dsv4_hc_comb(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_PRE:
            ggml_cuda_op_dsv4_hc_pre(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_POST:
            ggml_cuda_op_dsv4_hc_post(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV7:
            ggml_cuda_op_rwkv_wkv7(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
            ggml_cuda_cross_entropy_loss_back(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_ADAMW:
            ggml_cuda_opt_step_adamw(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_SGD:
            ggml_cuda_opt_step_sgd(ctx, dst);
            break;
        case GGML_OP_SOLVE_TRI:
            ggml_cuda_op_solve_tri(ctx, dst);
            break;
        case GGML_OP_FILL:
            ggml_cuda_op_fill(ctx, dst);
            break;
        case GGML_OP_LIGHTNING_INDEXER:
            ggml_cuda_lightning_indexer(ctx, dst);
            break;
        default:
            return false;
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: %s failed\n", __func__, ggml_op_desc(dst));
        CUDA_CHECK(err);
    }

    return true;
}

////////////////////////////////////////////////////////////////////////////////

// backend

static const char * ggml_backend_cuda_get_name(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    return cuda_ctx->name.c_str();
}

static void ggml_backend_cuda_free(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    delete cuda_ctx;
    delete backend;
}

static void ggml_backend_cuda_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cuda_ctx->stream()));
}

static void ggml_backend_cuda_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

static void ggml_backend_cuda_set_tensor_2d_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpy2DAsync(
        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cuda_ctx->stream()));
}

static void ggml_backend_cuda_get_tensor_2d_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

static bool ggml_backend_cuda_cpy_tensor_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {
    ggml_backend_buffer_t buf_src = src->view_src ? src->view_src->buffer : src->buffer;
    ggml_backend_buffer_t buf_dst = dst->view_src ? dst->view_src->buffer : dst->buffer;

    if (!ggml_backend_is_cuda(backend_src) || !ggml_backend_is_cuda(backend_dst)) {
        return false;
    }

    if (!ggml_backend_buffer_is_cuda(buf_src) || !ggml_backend_buffer_is_cuda(buf_dst)) {
        return false;
    }

    // device -> device copy
    ggml_backend_cuda_context * cuda_ctx_src = (ggml_backend_cuda_context *) backend_src->context;
    ggml_backend_cuda_context * cuda_ctx_dst = (ggml_backend_cuda_context *) backend_dst->context;

    ggml_backend_cuda_buffer_context * buf_ctx_src = (ggml_backend_cuda_buffer_context *) buf_src->context;
    ggml_backend_cuda_buffer_context * buf_ctx_dst = (ggml_backend_cuda_buffer_context *) buf_dst->context;

    if (cuda_ctx_src->device != buf_ctx_src->device || cuda_ctx_dst->device != buf_ctx_dst->device) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: backend and buffer devices do not match\n", __func__);
#endif // NDEBUG
        return false;
    }

    if (backend_src != backend_dst) {
        // copy on src stream
        // compare the backing physical devices: distinct virtual devices may share one physical GPU,
        // in which case a same-device copy (not a peer copy) is required
        const int src_physical = ggml_cuda_get_physical_device(cuda_ctx_src->device);
        const int dst_physical = ggml_cuda_get_physical_device(cuda_ctx_dst->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_physical, src->data, src_physical, ggml_nbytes(dst), cuda_ctx_src->stream()));
#endif // GGML_CUDA_NO_PEER_COPY
        }

        // record event on src stream after the copy
        if (!cuda_ctx_src->copy_event) {
            ggml_cuda_set_device(cuda_ctx_src->device);
            CUDA_CHECK(cudaEventCreateWithFlags(&cuda_ctx_src->copy_event, cudaEventDisableTiming));
        }

        CUDA_CHECK(cudaEventRecord(cuda_ctx_src->copy_event, cuda_ctx_src->stream()));

        // wait on dst stream for the copy to complete
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx_dst->stream(), cuda_ctx_src->copy_event, 0));
    } else {
        // src and dst are on the same backend
        CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
    }
    return true;
}

static void ggml_backend_cuda_synchronize(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));

    GGML_UNUSED(backend);
}

static bool ggml_cuda_is_view_or_noop(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE ||
           t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_NONE;
}

#ifdef USE_CUDA_GRAPH
// R4.5.1: one predicate owns the CUDA-capture safety decision for MUL_MAT_ID.
// The ordinary fallback sorter copies route ids D2H and synchronizes the stream.
// Any node that can reach that path must execute outside stream capture.  Keep
// this predicate shared by both graph compatibility and segmented barriers so
// we never capture a host-synchronizing MMID while still preserving graph
// replay for compatible regions before and after it.
static bool ggml_cuda_mmid_requires_host_sync(const ggml_tensor * node) {
    if (!node || node->op != GGML_OP_MUL_MAT_ID || !node->src[0]) {
        return false;
    }

    const uint32_t flags = ggml_mul_mat_id_get_flags(node);
    if ((flags & (GGML_MUL_MAT_ID_FLAG_IDS_MAY_REPEAT |
                  GGML_MUL_MAT_ID_FLAG_LAST_EXPERT_ZERO_SENTINEL)) != 0) {
        return true;
    }

    const ggml_type wt = node->src[0]->type;
    if (wt == GGML_TYPE_F8_E4M3 || wt == GGML_TYPE_F8_E5M2) {
        return true;
    }

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int mmvq_mmid_max = ggml_cuda_gen1_mmvq_max_batch(wt, cc);
    return !ggml_is_quantized(wt) || node->ne[2] > mmvq_mmid_max;
}

static bool ggml_cuda_graph_check_compability(ggml_cgraph * cgraph) {

    bool use_cuda_graph = true;
    // Loop over nodes in GGML graph to obtain info needed for CUDA graph

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];

        if (ggml_cuda_is_view_or_noop(node)) {
            continue;
        }

        // GPU-cold MoE performs route-dependent host-backed weight staging:
        // device route compaction -> compact D2H miss mailbox -> host memcpy ->
        // async H2D.  That control flow is intentionally dynamic and cannot be
        // represented by the current whole-graph CUDA capture.  Attempting to
        // capture it creates cross-stream dependencies from uncaptured H2D work
        // (cudaErrorStreamCaptureUnjoined / dependency created on uncaptured
        // work).  Execute graphs containing this op directly.  CUDA graphs can
        // be re-enabled once the scheduler partitions capture around cold-MoE
        // nodes or provides a fully device-resident backing-store mechanism.
        if (node->op == GGML_OP_MOE_COLD_GPU || node->op == GGML_OP_H200_MOE_ROUTED || node->op == GGML_OP_H200_DG_MATMUL) {
            use_cuda_graph = false;
#ifndef NDEBUG
            GGML_LOG_DEBUG("%s: disabling CUDA graphs due to dynamic GPU-cold MoE staging\n", __func__);
#endif
        }

        // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
        // R4.5.1: capture safety must mirror the execution path.  R4.5.0
        // correctly forced repeated/sentinel MMID away from CUDA's unsafe
        // fast paths, but the graph checker still classified those nodes as
        // capturable.  Their fallback sorter calls cudaStreamSynchronize(),
        // which CUDA explicitly forbids during stream capture.
        if (ggml_cuda_mmid_requires_host_sync(node)) {
            use_cuda_graph = false;
#ifndef NDEBUG
            GGML_LOG_DEBUG("%s: disabling CUDA graph for host-synchronizing MUL_MAT_ID\n", __func__);
#endif
        }

        if (!use_cuda_graph) {
            break;
        }
    }

    return use_cuda_graph;
}

static const void * ggml_cuda_graph_get_key(ggml_cgraph * cgraph) {
    return cgraph->nodes[0];
}

static bool ggml_cuda_graph_update_required(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, bool update_cache = true) {
    bool res = false;

    const void * graph_key = ggml_cuda_graph_get_key(cgraph);
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    if (update_cache && cgraph->uid != 0 &&
        cgraph->uid == graph->uid) {
        GGML_LOG_DEBUG("CUDA Graph id %zu reused\n", cgraph->uid);
        GGML_ASSERT((int)graph->node_props.size() == cgraph->n_nodes);
        return false;
    }

    if (update_cache) {
        graph->uid = cgraph->uid;
    }

    // Check if the graph size has changed
    if ((int)graph->node_props.size() != cgraph->n_nodes) {
        res = true;
        if (update_cache) {
            graph->node_props.resize(cgraph->n_nodes);
        }
    }

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_cuda_graph::node_properties prop = {};
        memcpy(&prop.node, cgraph->nodes[i], sizeof(ggml_tensor));

        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (cgraph->nodes[i]->src[j]) {
                prop.node_src_data_ptrs[j] = cgraph->nodes[i]->src[j]->data;
                memcpy(prop.node_src_ne[j], cgraph->nodes[i]->src[j]->ne, sizeof(prop.node_src_ne[j]));
                memcpy(prop.node_src_nb[j], cgraph->nodes[i]->src[j]->nb, sizeof(prop.node_src_nb[j]));
            }
        }

        const bool prior_missing = i >= (int) graph->node_props.size();
        if (res || prior_missing || memcmp(&graph->node_props[i], &prop, sizeof(prop)) != 0) {
            if (update_cache) {
                if (prior_missing) {
                    graph->node_props.resize(cgraph->n_nodes);
                }
                graph->node_props[i] = prop;
            }
            res = true;
        }
    }

    return res;
}

static void ggml_cuda_graph_update_executable(ggml_backend_cuda_context * cuda_ctx, const void * graph_key) {
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

#if CUDART_VERSION >= 12000
    cudaGraphExecUpdateResultInfo result_info;
    cudaError_t stat = cudaGraphExecUpdate(graph->instance, graph->graph, &result_info);
#else
    cudaGraphNode_t errorNode;
    cudaGraphExecUpdateResult result_info;
    cudaError_t stat = cudaGraphExecUpdate(graph->instance, graph->graph, &errorNode, &result_info);
#endif // CUDART_VERSION >= 12000

    if (stat == cudaErrorGraphExecUpdateFailure) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: CUDA graph update failed\n", __func__);
#endif
#if defined(GGML_CUDA_RESIDENT_GRAPHS)
        if (ggml_cuda_graphs_frozen()) {
            (void)cudaGetLastError();
            GGML_ABORT("R4.4.6 strict CUDA: GraphExec update would require re-instantiation after READY");
        }
#endif
        // Before READY it is legal to rebuild the executable while discovering stable graphs.
        (void)cudaGetLastError();
        CUDA_CHECK(cudaGraphExecDestroy(graph->instance));
        graph->instance = nullptr;
        CUDA_CHECK(cudaGraphInstantiate(&graph->instance, graph->graph, NULL, NULL, 0));
#if defined(GGML_CUDA_RESIDENT_GRAPHS)
        g_ggml_cuda_graph_exec_created.fetch_add(1, std::memory_order_relaxed);
#endif
    } else {
        GGML_ASSERT(stat == cudaSuccess);
    }
}
#endif // USE_CUDA_GRAPH

static bool ggml_cuda_should_fuse_rope_set_rows(const ggml_tensor * rope,
                                                const ggml_tensor * view,
                                                const ggml_tensor * set_rows) {

    if (rope->op != GGML_OP_ROPE || view->op != GGML_OP_VIEW || set_rows->op != GGML_OP_SET_ROWS) {
        return false;
    }
    // ne3 not tested
    if (rope->src[0]->ne[3] != 1) {
        return false;
    }

    if (set_rows->type != GGML_TYPE_F32 && set_rows->type != GGML_TYPE_F16) {
        return false;
    }

    if (set_rows->src[1]->type != GGML_TYPE_I64) {
        return false;
    }

    // The view should flatten two dims of rope into one dim
    if (!ggml_is_contiguous(view) || view->ne[0] != rope->ne[0] * rope->ne[1]) {
        return false;
    }

    // Only norm/neox shaders have the fusion code
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX) {
        return false;
    }

    return true;
}

// match gated_delta_net + the strided cpy that scatters its state snapshots into the cache
// (slot i -> rollback group i, slot 0 newest), so the kernel can write them and skip the cpy.
static int ggml_cuda_try_gdn_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_gated_delta_net_fused_cache & fused_state_cpy) {
    const ggml_tensor * gdn = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the gdn output must not be a graph output
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32 ||
        (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const ggml_tensor * src_v     = gdn->src[2];
    const int64_t       S_v       = src_v->ne[0];
    const int64_t       H         = src_v->ne[1];
    const int64_t       n_tokens  = src_v->ne[2];
    const int64_t       n_seqs    = src_v->ne[3];
    const int64_t       D         = S_v * S_v * H;
    const int64_t       K         = ggml_get_op_params_i32(gdn, 0); // snapshot slot count
    const int64_t       n_written = std::min<int64_t>(n_tokens, K); // newest n_written slots are written

    // snapshot tail starts right after the attention scores
    const size_t tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    // snapshot cpy is the first real node after the gdn (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the gdn snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != gdn || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D (the per-seq stride the kernel
    // assumes). ggml_cpy pins src to the same element count.
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback group 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;
    return skip;
}

static bool ggml_cuda_topk_moe_fusion(const struct ggml_cgraph * cgraph, int node_idx, ggml_cuda_topk_moe_args & args) {
    args.sigmoid         = false;
    args.sqrt_softplus   = false;
    args.softmax         = false;
    args.delayed_softmax = false;
    args.prob_bias       = false;
    args.norm            = false;

    const int      n_nodes = cgraph->n_nodes;
    ggml_tensor ** nodes   = cgraph->nodes;

    if (nodes[node_idx]->op == GGML_OP_SOFT_MAX) {
        args.softmax = true;
    }

    if (nodes[node_idx]->op == GGML_OP_UNARY) {
        const ggml_unary_op unary_op = ggml_get_unary_op(nodes[node_idx]);
        if (unary_op == GGML_UNARY_OP_SIGMOID) {
            args.sigmoid = true;
        } else if (unary_op == GGML_UNARY_OP_SOFTPLUS && node_idx + 1 < n_nodes &&
                   nodes[node_idx + 1]->op == GGML_OP_SQRT && nodes[node_idx + 1]->src[0] == nodes[node_idx]) {
            // sqrt(softplus(x)) scoring (DeepSeek-V4)
            args.sqrt_softplus = true;
            node_idx++;
        } else {
            return false;
        }
    }

    if (nodes[node_idx]->op == GGML_OP_ARGSORT) {
        args.delayed_softmax = true;
    }

    node_idx++;

    if (args.sigmoid || args.sqrt_softplus || args.softmax) {
        // SOFTMAX -> RESHAPE
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_RESHAPE ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx];
        node_idx++;

        if (node_idx >= n_nodes) {
            return false;
        }

        // src of bias add is the unreshaped probs (-2 instead of -1)
        if (nodes[node_idx]->op == GGML_OP_ADD && nodes[node_idx]->src[0] == nodes[node_idx - 2]) {
            args.prob_bias = true;
            node_idx++;
        }
        // RESHAPE/ADD -> ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_ARGSORT) {
            return false;
        }

        if (args.prob_bias && nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        } else if (!args.prob_bias && nodes[node_idx]->src[0] != nodes[node_idx - 2]) {
            return false;
        }

        node_idx++;

        // ARGSORT-> VIEW
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_GET_ROWS) {
            return false;
        }

        // GET_ROWS
        if (nodes[node_idx]->src[0] != probs_reshaped || nodes[node_idx]->src[1] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;
    } else if (args.delayed_softmax) {
        if (node_idx - 2 < 0) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx - 2];

        // VIEW->ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
            nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        // GET_ROWS
        if (node_idx >= n_nodes || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
                nodes[node_idx]->src[0] != probs_reshaped) {
            return false;
        }
        node_idx++;

        static const std::vector<ggml_op> remaining_ops = { GGML_OP_RESHAPE, GGML_OP_SOFT_MAX, GGML_OP_RESHAPE };

        for (const ggml_op op : remaining_ops) {
            if (node_idx >= n_nodes || nodes[node_idx]->op != op || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
                return false;
            }
            node_idx++;
        }
    }

    // At this point we can check for norm + scale. Everything is now at least valid till the norm
    if (node_idx >= n_nodes) {
        return true;
    }

    if (nodes[node_idx]->op == GGML_OP_RESHAPE) {
        //check RESHAPE->SUM_ROWS->CLAMP->DIV->RESHAPE
        static const std::vector<ggml_op> norm_ops = { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP };

        args.norm = true;
        for (const ggml_op op : norm_ops) {
            if (nodes[node_idx]->op == op && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
                node_idx++;
            } else {
                args.norm = false;
                return true;
            }
        }

        // DIV <- CLAMP, RESHAPE
        if (nodes[node_idx]->op != GGML_OP_DIV || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
            nodes[node_idx]->src[0] != nodes[node_idx - 3]) {
            args.norm = false;
            return true;
        }
        node_idx++;

        if (nodes[node_idx]->op != GGML_OP_RESHAPE || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }

        node_idx++;
    }

    if (nodes[node_idx]->op == GGML_OP_SCALE && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
        args.scale = true;
    }

    return true;
}

// returns whether the write (out) nodes overwrite the read nodes in operation
static bool ggml_cuda_check_fusion_memory_ranges(const ggml_cgraph * cgraph,
                                                 const int           node_idx,
                                                 const int           node_count,
                                                 const int *         out_nodes,
                                                 const int           out_count,
                                                 const bool          is_topk_moe = false) {
    auto nodes_overlap = [&](const ggml_tensor * a, const ggml_tensor * b) {
        const int64_t a_start = (int64_t) a->data;
        const int64_t a_end   = a_start + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);

        const int64_t b_start = (int64_t) b->data;
        const int64_t b_end   = b_start + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);

        if ((b_start <= a_start && a_start < b_end) || (a_start <= b_start && b_start < a_end)) {
            return true;
        }

        return false;
    };

    bool is_ok = true;
    // exception for topk-moe, as each row is read entirely before writing
    if (ggml_nrows(cgraph->nodes[node_idx]) == 1 && is_topk_moe) {
        return true;
    }

    for (int i = 0; i < out_count; ++i) {
        const ggml_tensor * dst = cgraph->nodes[out_nodes[i]];

        for (int j = node_idx; j < node_idx + node_count; ++j) {
            // Loop over all srcs of all nodes in the fusion. If the src overlaps
            // the destination and the src is not an intermediate node that's being
            // elided, then disable fusion.

            for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
                const ggml_tensor * src = cgraph->nodes[j]->src[src_idx];

                if (!src || src->op == GGML_OP_NONE) {
                    continue;
                }

                if (nodes_overlap(dst, src)) {
                    bool found = false;

                    for (int k = node_idx; k < j; ++k) {
                        if (cgraph->nodes[k] == src) {
                            found = true;
                            break;
                        }
                    }

                    if (!found) {
                        is_ok = false;
                        break;
                    }
                }
            }
        }
    }

    return is_ok;
}


static bool ggml_cuda_can_fuse(const struct ggml_cgraph *                cgraph,
                               int                                       node_idx,
                               std::initializer_list<enum ggml_op>       ops,
                               std::initializer_list<enum ggml_unary_op> unary_ops) {
#ifndef NDEBUG
    const size_t num_unary = std::count(ops.begin(), ops.end(), GGML_OP_UNARY);
    GGML_ASSERT(unary_ops.size() == num_unary);
#endif

    const auto is_equal = [](const std::initializer_list<enum ggml_op> & list1,
                             const std::initializer_list<enum ggml_op> & list2) {
        return std::equal(list1.begin(), list1.end(), list2.begin(), list2.end());
    };

    std::initializer_list<enum ggml_op> mul_mat_bias_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_id_bias_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_GLU };

    std::initializer_list<enum ggml_op> mul_mat_id_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_MUL_MAT,    GGML_OP_GLU };

    if ((is_equal(mul_mat_bias_glu_ops, ops) || is_equal(mul_mat_id_bias_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * ffn_gate      = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_gate_bias = cgraph->nodes[node_idx + 1];
        const ggml_tensor * ffn_up        = cgraph->nodes[node_idx + 2];
        const ggml_tensor * ffn_up_bias   = cgraph->nodes[node_idx + 3];
        const ggml_tensor * glu           = cgraph->nodes[node_idx + 4];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu, ffn_up_bias, ffn_gate_bias)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if ((is_equal(mul_mat_id_glu_ops, ops) || is_equal(mul_mat_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * ffn_gate = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_up   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * glu      = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    std::initializer_list<enum ggml_op> rope_set_rows_ops = { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * rope     = cgraph->nodes[node_idx];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 1];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            return true;
        }
    }

    if (!ggml_can_fuse(cgraph, node_idx, ops)) {
        return false;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor *rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor *mul      = cgraph->nodes[node_idx+1];
        const ggml_tensor *add      = nullptr;

        if (ops.size() == 3 && ops.begin()[2] == GGML_OP_ADD) {
            add = cgraph->nodes[node_idx+2];
        }

        GGML_ASSERT(rms_norm->src[0]->type == GGML_TYPE_F32);
        GGML_ASSERT(rms_norm->type == GGML_TYPE_F32);

        //rms norm only supports F32
        if (mul->src[0]->type != GGML_TYPE_F32 ||
            mul->src[1]->type != GGML_TYPE_F32 ||
            mul->type != GGML_TYPE_F32) {
            return false;
        }

        if (add && (add->src[0]->type != GGML_TYPE_F32 ||
            add->src[1]->type != GGML_TYPE_F32 ||
            add->type != GGML_TYPE_F32) ) {
            return false;
        }

        //if rms norm is the B operand, then we don't handle broadcast
        if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
            return false;
        }

        //rms_norm kernel assumes contiguous rows
        if (!ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
            return false;
        }

        if (add && (!ggml_is_contiguous(add->src[0]) || !ggml_is_contiguous_rows(add->src[1]))) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_UNARY
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+1];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_ADD
     && ops.begin()[2] == GGML_OP_UNARY && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * add      = cgraph->nodes[node_idx+1];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+2];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        // ADD must consume ssm_conv's output and broadcast a 1-D channel-wise bias.
        const ggml_tensor * bias = (add->src[0] == ssm_conv) ? add->src[1] : add->src[0];
        if (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias)) {
            return false;
        }
        if (ggml_nelements(bias) != ssm_conv->ne[0] || bias->ne[0] != ssm_conv->ne[0]) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_MUL
     && unary_ops.size() == 1 && (unary_ops.begin()[0] == GGML_UNARY_OP_SILU || unary_ops.begin()[0] == GGML_UNARY_OP_SIGMOID || unary_ops.begin()[0] == GGML_UNARY_OP_SOFTPLUS)) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * mul   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != unary_ops.begin()[0]) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16) {
            return false;
        }

        if (unary->type != mul->type) {
            return false;
        }

        const ggml_tensor * other = (mul->src[0] == unary) ? mul->src[1] : mul->src[0];
        if (other->type != unary->type) {
            return false;
        }
        if (!ggml_is_contiguous_1(other) || !ggml_is_contiguous_1(unary->src[0]) || !ggml_are_same_shape(other, unary)) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_SQR
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_RELU) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * sqr   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != GGML_UNARY_OP_RELU) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16) {
            return false;
        }

        if (unary->type != sqr->type) {
            return false;
        }

        if (!ggml_is_contiguous(unary->src[0])) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SCALE && ops.begin()[1] == GGML_OP_UNARY && ops.begin()[2] == GGML_OP_SCALE
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_TANH) {
        const ggml_tensor *scale  = cgraph->nodes[node_idx];
        const ggml_tensor *tanh   = cgraph->nodes[node_idx+1];
        const ggml_tensor *scale2 = cgraph->nodes[node_idx+2];

        GGML_ASSERT(scale->src[0]->type == GGML_TYPE_F32);
        GGML_ASSERT(scale->type == GGML_TYPE_F32);

        if (ggml_get_unary_op(tanh) != GGML_UNARY_OP_TANH) {
            return false;
        }

        // Check for bias
        if (ggml_get_op_params_f32(scale, 1) != 0.0f || ggml_get_op_params_f32(scale2, 1) != 0.0f) {
            return false;
        }

        return true;
    }

    return false;
}

// try and fuse nodes and return the number of nodes to skip
static int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {

    static bool disable_fusion = getenv("GGML_CUDA_DISABLE_FUSION") != nullptr && std::atoi(getenv("GGML_CUDA_DISABLE_FUSION"));
    if (disable_fusion) {
        return 0;
    }

    ggml_tensor * node = cgraph->nodes[i];

    // gated_delta_net -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_GATED_DELTA_NET) {
        ggml_cuda_gated_delta_net_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_gdn_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused gated_delta_net snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_gated_delta_net_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    //topk-moe
    if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
            cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
        ggml_cuda_topk_moe_args args;
        const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
        std::vector<ggml_op>    ops;

        if (can_fuse) {
            const ggml_tensor * logits  = node->src[0];
            ggml_tensor *       weights = nullptr;
            ggml_tensor *       ids     = nullptr;
            const ggml_tensor * bias    = nullptr;
            const ggml_tensor * clamp   = nullptr;
            const ggml_tensor * scale   = nullptr;

            if (!args.delayed_softmax) {
                int out_nodes[2];  // nodes which can't be elided

                if (args.sigmoid) {
                    ops.insert(ops.end(), { GGML_OP_UNARY });
                } else if (args.sqrt_softplus) {
                    ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                } else {
                    ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                }
                const int i_probs = i + (int) ops.size() - 1;  // last node of the gating activation

                if (args.prob_bias) {
                    bias = cgraph->nodes[i_probs + 2]->src[1];
                    ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW,
                                            GGML_OP_GET_ROWS });
                    out_nodes[0] = i_probs + 4;
                } else {
                    ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                    out_nodes[0] = i_probs + 3;
                }
                ids = cgraph->nodes[out_nodes[0]];

                if (args.norm) {
                    ops.insert(ops.end(),
                               { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE });
                    clamp = cgraph->nodes[i + ops.size() - 3];
                }
                if (args.scale) {
                    ops.insert(ops.end(), { GGML_OP_SCALE });
                    scale = cgraph->nodes[i + ops.size() - 1];
                }

                weights      = cgraph->nodes[i + ops.size() - 1];
                out_nodes[1] = i + ops.size() - 1;

                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(node, logits, weights, ids) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, /*is_topk_moe=*/true)) {
                    ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, clamp, scale, bias, args);
                    return ops.size() - 1;
                }
            } else if (!args.norm && !args.prob_bias) {
                //special case gpt-oss, no norm, no bias.
                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
                                        GGML_OP_SOFT_MAX, GGML_OP_RESHAPE });
                weights                     = cgraph->nodes[i + 5];
                ids                         = cgraph->nodes[i + 1];
                const ggml_tensor * softmax = cgraph->nodes[i + 4];

                int out_nodes[2] = { i + 1, i + 5 };
                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(softmax, logits, weights, ids) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, /*is_topk_moe=*/true)) {
                    ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, clamp, scale, bias, args);
                    return ops.size() - 1;
                }
            }
        }
    }

    //RoPE + view + set-rows
    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_tensor * rope     = cgraph->nodes[i];
        ggml_tensor * set_rows = cgraph->nodes[i + 2];

        ggml_cuda_op_rope_fused(*cuda_ctx, rope, set_rows);
        return 2;
    }

    // Snake activation: y = x + sin(a*x)^2 * inv_b
    // Naive 5-op decomposition emitted by frontends: mul -> sin -> sqr -> mul -> add
    if (ggml_can_fuse_subgraph(cgraph, i,
            { GGML_OP_MUL, GGML_OP_SIN, GGML_OP_SQR, GGML_OP_MUL, GGML_OP_ADD },
            { i + 4 })) {
        const ggml_tensor * mul0 = cgraph->nodes[i];
        const ggml_tensor * sqr  = cgraph->nodes[i + 2];
        const ggml_tensor * mul1 = cgraph->nodes[i + 3];
        ggml_tensor *       add  = cgraph->nodes[i + 4];

        // x carries the full activation shape, a is the broadcast operand
        const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
        const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];

        // mul1 reads sqr and inv_b in either operand order
        const ggml_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

        // closure check: the trailing add must read the same x as the leading mul
        const ggml_tensor * x_in_add = (add->src[0] == mul1) ? add->src[1] : add->src[0];

        // Kernel iterates over total = T * C, so x and add must be 2D and
        // a / inv_b must collapse to [1, C, 1, 1]. Higher dims are not handled.
        const bool dim_ok   = (x->ne[2]   == 1 && x->ne[3]   == 1) &&
                              (add->ne[2] == 1 && add->ne[3] == 1) &&
                              (a->ne[2]   == 1 && a->ne[3]   == 1);
        const bool shape_ok = ggml_are_same_shape(a, inv_b) && a->ne[0] == 1 && a->ne[1] == x->ne[1];

        // x is in the supported whitelist and every chain intermediate shares
        // x's type. launch_snake reads a and inv_b as const float *, so they
        // stay F32.
        const ggml_tensor * sin1 = cgraph->nodes[i + 1];
        const bool types_ok = (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16 || x->type == GGML_TYPE_BF16) &&
                              (a->type    == GGML_TYPE_F32) && (inv_b->type == GGML_TYPE_F32) &&
                              (mul0->type == x->type) && (sin1->type  == x->type) &&
                              (sqr->type  == x->type) && (mul1->type  == x->type) &&
                              (add->type  == x->type);

        // kernel reads x[idx] and a[c] / inv_b[c] linearly, so every operand is contiguous
        const bool contig_ok = ggml_is_contiguous(x) && ggml_is_contiguous(add) &&
                               ggml_is_contiguous(a) && ggml_is_contiguous(inv_b);

        if (types_ok && shape_ok && dim_ok && contig_ok && x_in_add == x) {
            ggml_cuda_op_snake_fused(*cuda_ctx, x, a, inv_b, add);
            return 4;
        }
    }

    // multi-(add or mul)
    if (node->op == GGML_OP_ADD || node->op == GGML_OP_MUL) {
        int     n_fuse = 0;
        ggml_op ops[8];
        std::fill(ops, ops + 8, node->op);

        for (; n_fuse <= 6; ++n_fuse) {
            if (!ggml_can_fuse(cgraph, i + n_fuse, ops + n_fuse, 2)) {
                break;
            }
            if (cgraph->nodes[i + n_fuse] != cgraph->nodes[i + n_fuse + 1]->src[0]) {
                break;
            }
            if (!ggml_are_same_layout(cgraph->nodes[i + n_fuse]->src[1], cgraph->nodes[i + n_fuse + 1]->src[1])) {
                break;
            }
        }

        n_fuse++;

        if (n_fuse > 1) {
            ggml_tensor fused_node;
            memcpy(&fused_node, node, sizeof(ggml_tensor));
            for (int j = 0; j < n_fuse - 1; ++j) {
                fused_node.src[j + 2] = cgraph->nodes[i + j + 1]->src[1];
            }
            fused_node.data = cgraph->nodes[i + n_fuse - 1]->data;
            if (node->op == GGML_OP_ADD) {
                ggml_cuda_op_fused_add(*cuda_ctx, &fused_node, n_fuse);
            } else {
                ggml_cuda_op_fused_mul(*cuda_ctx, &fused_node, n_fuse);
            }
            return n_fuse - 1;
        }
    }

    bool fused_mul_mat_vec = false;
    int  fused_node_count  = 0;

    auto get_mul_mat_scale = [](const ggml_tensor * scale_node, const ggml_tensor * mm_node) -> const ggml_tensor * {
        const bool scale_lhs_mm = scale_node->src[0] == mm_node;
        const bool scale_rhs_mm = scale_node->src[1] == mm_node;
        if (!scale_lhs_mm && !scale_rhs_mm) {
            return nullptr;
        }

        const ggml_tensor * scale = scale_lhs_mm ? scale_node->src[1] : scale_node->src[0];
        if (mm_node->src[0]->type != GGML_TYPE_NVFP4 || scale_node->type != GGML_TYPE_F32 ||
                scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale) || ggml_nelements(scale) != 1 ||
                !ggml_are_same_shape(scale_node, mm_node)) {
            return nullptr;
        }

        return scale;
    };

    auto get_mul_mat_id_scale = [](const ggml_tensor * reshape, const ggml_tensor * repeat, const ggml_tensor * getrows,
            const ggml_tensor * scale_node, const ggml_tensor * mm_node) -> const ggml_tensor * {
        if (repeat->src[0] != reshape || getrows->src[0] != repeat || getrows->src[1] != mm_node->src[2]) {
            return nullptr;
        }
        if (!((scale_node->src[0] == mm_node && scale_node->src[1] == getrows) ||
                (scale_node->src[0] == getrows && scale_node->src[1] == mm_node))) {
            return nullptr;
        }

        const ggml_tensor * scale = reshape->src[0];
        if (mm_node->src[0]->type != GGML_TYPE_NVFP4 || scale_node->type != GGML_TYPE_F32 ||
                scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale) || ggml_nelements(scale) != mm_node->src[0]->ne[2] ||
                !ggml_are_same_shape(scale_node, mm_node)) {
            return nullptr;
        }

        return scale;
    };

    auto get_bias_tensor = [](const ggml_tensor * bias_node, const ggml_tensor * mul_node, ggml_op op_bias) -> const ggml_tensor * {
        if (op_bias == GGML_OP_ADD) {
            if (bias_node->src[0] == mul_node) {
                return bias_node->src[1];
            }
            if (bias_node->src[1] == mul_node) {
                return bias_node->src[0];
            }
            return nullptr;
        }
        GGML_ASSERT(op_bias == GGML_OP_ADD_ID);
        GGML_ASSERT(bias_node->src[0] == mul_node);
        return bias_node->src[1];
    };

    // gate + glu + up, with optional scale/bias on both lanes.
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (op == GGML_OP_MUL_MAT) {
            for (const bool with_bias : { false, true }) {
                const int gate_idx       = i;
                const int gate_scale_idx = i + 1;
                const int gate_bias_idx  = with_bias ? i + 2 : -1;
                const int up_idx         = with_bias ? i + 3 : i + 2;
                const int up_scale_idx   = up_idx + 1;
                const int up_bias_idx    = with_bias ? up_idx + 2 : -1;
                const int glu_idx        = with_bias ? up_idx + 3 : up_idx + 2;

                const int out_nodes[] = { glu_idx };
                ggml_op ops[7];
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = bias_op;
                    ops[3] = op;
                    ops[4] = GGML_OP_MUL;
                    ops[5] = bias_op;
                    ops[6] = GGML_OP_GLU;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = op;
                    ops[3] = GGML_OP_MUL;
                    ops[4] = GGML_OP_GLU;
                }
                const int n_ops = with_bias ? 7 : 5;

                if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                    continue;
                }

                ggml_tensor * gate_n       = cgraph->nodes[gate_idx];
                ggml_tensor * gate_scale_n = cgraph->nodes[gate_scale_idx];
                ggml_tensor * gate_out_n   = with_bias ? cgraph->nodes[gate_bias_idx] : gate_scale_n;
                ggml_tensor * up_n         = cgraph->nodes[up_idx];
                ggml_tensor * up_scale_n   = cgraph->nodes[up_scale_idx];
                ggml_tensor * up_out_n     = with_bias ? cgraph->nodes[up_bias_idx] : up_scale_n;
                const ggml_tensor * glu = cgraph->nodes[glu_idx];

                if (!ggml_cuda_should_fuse_mul_mat(up_n, gate_n, glu,
                        with_bias ? up_out_n : nullptr, with_bias ? gate_out_n : nullptr, up_scale_n, gate_scale_n)) {
                    continue;
                }

                const ggml_tensor * gate_scale = get_mul_mat_scale(gate_scale_n, gate_n);
                const ggml_tensor * up_scale   = get_mul_mat_scale(up_scale_n, up_n);
                if (!gate_scale || !up_scale) {
                    continue;
                }

                const ggml_tensor * up_bias   = with_bias ? get_bias_tensor(up_out_n, up_scale_n, bias_op) : nullptr;
                const ggml_tensor * gate_bias = with_bias ? get_bias_tensor(gate_out_n, gate_scale_n, bias_op) : nullptr;
                if (with_bias && (!ggml_are_same_shape(gate_out_n->src[0], gate_out_n->src[1]) ||
                        !ggml_are_same_shape(up_out_n->src[0], up_out_n->src[1]))) {
                    continue;
                }

                const ggml_tensor * src0 = up_n->src[0];
                const ggml_tensor * src1 = up_n->src[1];
                const ggml_tensor * ids  = up_n->src[2];

                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias;
                fusion_data.gate_bias  = gate_bias;
                fusion_data.x_scale    = up_scale;
                fusion_data.gate_scale = gate_scale;
                fusion_data.glu_op     = ggml_get_glu_op(glu);

                if (ggml_cuda_mmvq_fusion_bench_enabled() && ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                    ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }
            }

            if (fused_mul_mat_vec) {
                break;
            }
        } else {
            for (const bool with_bias : { false, true }) {
                const int gate_idx       = i;
                const int gate_scale_idx = i + 4;
                const int gate_bias_idx  = with_bias ? i + 5 : -1;
                const int up_idx         = with_bias ? i + 6 : i + 5;
                const int up_scale_idx   = up_idx + 4;
                const int up_bias_idx    = with_bias ? up_idx + 5 : -1;
                const int glu_idx        = with_bias ? up_idx + 6 : up_idx + 5;

                const int out_nodes[] = { glu_idx };
                ggml_op ops[13];
                if (with_bias) {
                    ops[0]  = op;
                    ops[1]  = GGML_OP_RESHAPE;
                    ops[2]  = GGML_OP_REPEAT;
                    ops[3]  = GGML_OP_GET_ROWS;
                    ops[4]  = GGML_OP_MUL;
                    ops[5]  = bias_op;
                    ops[6]  = op;
                    ops[7]  = GGML_OP_RESHAPE;
                    ops[8]  = GGML_OP_REPEAT;
                    ops[9]  = GGML_OP_GET_ROWS;
                    ops[10] = GGML_OP_MUL;
                    ops[11] = bias_op;
                    ops[12] = GGML_OP_GLU;
                } else {
                    ops[0]  = op;
                    ops[1]  = GGML_OP_RESHAPE;
                    ops[2]  = GGML_OP_REPEAT;
                    ops[3]  = GGML_OP_GET_ROWS;
                    ops[4]  = GGML_OP_MUL;
                    ops[5]  = op;
                    ops[6]  = GGML_OP_RESHAPE;
                    ops[7]  = GGML_OP_REPEAT;
                    ops[8]  = GGML_OP_GET_ROWS;
                    ops[9]  = GGML_OP_MUL;
                    ops[10] = GGML_OP_GLU;
                }
                const int n_ops = with_bias ? 13 : 11;

                if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                    continue;
                }

                ggml_tensor * gate_n       = cgraph->nodes[gate_idx];
                ggml_tensor * gate_scale_n = cgraph->nodes[gate_scale_idx];
                ggml_tensor * gate_out_n   = with_bias ? cgraph->nodes[gate_bias_idx] : gate_scale_n;
                ggml_tensor * up_n         = cgraph->nodes[up_idx];
                ggml_tensor * up_scale_n   = cgraph->nodes[up_scale_idx];
                ggml_tensor * up_out_n     = with_bias ? cgraph->nodes[up_bias_idx] : up_scale_n;
                const ggml_tensor * glu = cgraph->nodes[glu_idx];

                if (!ggml_cuda_should_fuse_mul_mat(up_n, gate_n, glu,
                        with_bias ? up_out_n : nullptr, with_bias ? gate_out_n : nullptr, up_scale_n, gate_scale_n)) {
                    continue;
                }

                const ggml_tensor * gate_scale = get_mul_mat_id_scale(cgraph->nodes[gate_idx + 1], cgraph->nodes[gate_idx + 2],
                        cgraph->nodes[gate_idx + 3], gate_scale_n, gate_n);
                const ggml_tensor * up_scale = get_mul_mat_id_scale(cgraph->nodes[up_idx + 1], cgraph->nodes[up_idx + 2],
                        cgraph->nodes[up_idx + 3], up_scale_n, up_n);
                if (!gate_scale || !up_scale) {
                    continue;
                }

                const ggml_tensor * up_bias   = with_bias ? get_bias_tensor(up_out_n, up_scale_n, bias_op) : nullptr;
                const ggml_tensor * gate_bias = with_bias ? get_bias_tensor(gate_out_n, gate_scale_n, bias_op) : nullptr;

                const ggml_tensor * src0 = up_n->src[0];
                const ggml_tensor * src1 = up_n->src[1];
                const ggml_tensor * ids  = up_n->src[2];

                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias;
                fusion_data.gate_bias  = gate_bias;
                fusion_data.x_scale    = up_scale;
                fusion_data.gate_scale = gate_scale;
                fusion_data.glu_op     = ggml_get_glu_op(glu);

                if (ggml_cuda_mmvq_fusion_bench_enabled() && ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                    ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }
            }

            if (fused_mul_mat_vec) {
                break;
            }
        }

        if (ggml_cuda_can_fuse(cgraph, i, { op, bias_op, op, bias_op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu         = cgraph->nodes[i + 4];
            ggml_tensor * gate_bias_n = glu->src[0];
            ggml_tensor * up_bias_n   = glu->src[1];

            //we don't assume the order for {gate, up}. Instead infer it from the bias tensor
            ggml_tensor * gate_n = nullptr;
            ggml_tensor * up_n   = nullptr;

            if (gate_bias_n->src[0] == cgraph->nodes[i] || gate_bias_n->src[1] == cgraph->nodes[i]) {
                gate_n = cgraph->nodes[i];
                up_n   = cgraph->nodes[i + 2];
            } else if (gate_bias_n->src[0] == cgraph->nodes[i + 2] || gate_bias_n->src[1] == cgraph->nodes[i + 2]) {
                gate_n = cgraph->nodes[i + 2];
                up_n   = cgraph->nodes[i];
            } else {
                continue;
            }

            const ggml_tensor * up_bias_tensor   = get_bias_tensor(up_bias_n, up_n, bias_op);
            const ggml_tensor * gate_bias_tensor = get_bias_tensor(gate_bias_n, gate_n, bias_op);

            if (!up_bias_tensor || !gate_bias_tensor) {
                continue;
            }

            // we don't support repeating adds
            if (bias_op == GGML_OP_ADD && (!ggml_are_same_shape(gate_bias_n->src[0], gate_bias_n->src[1]) ||
                                           !ggml_are_same_shape(up_bias_n->src[0], up_bias_n->src[1]))) {
                continue;
            }

            const ggml_tensor * src0 = up_n->src[0];
            const ggml_tensor * src1 = up_n->src[1];
            const ggml_tensor * ids  = up_n->src[2];

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate_n->src[0];
                fusion_data.x_bias    = up_bias_tensor;
                fusion_data.gate_bias = gate_bias_tensor;
                fusion_data.glu_op    = ggml_get_glu_op(glu);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }

            if (ggml_cuda_mmvq_fusion_bench_enabled() && ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate_n->src[0];
                fusion_data.x_bias    = up_bias_tensor;
                fusion_data.gate_bias = gate_bias_tensor;
                fusion_data.glu_op    = ggml_get_glu_op(glu);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }
        } else if (ggml_cuda_can_fuse(cgraph, i, { op, op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];

            bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) ||
                      (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);

            if (!ok) {
                continue;
            }

            const ggml_tensor * src0 = up->src[0];
            const ggml_tensor * src1 = up->src[1];
            const ggml_tensor * ids  = up->src[2];

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate   = gate->src[0];
                fusion_data.glu_op = ggml_get_glu_op(glu);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_mmvq_fusion_bench_enabled() && ggml_cuda_should_fuse_mul_mat_vec_q(up)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate   = gate->src[0];
                fusion_data.glu_op = ggml_get_glu_op(glu);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    fused_mul_mat_vec = false;
    fused_node_count  = 0;

    // mul_mat + scale + optional bias
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        for (const bool with_bias : { false, true }) {
            const int n_ops = op == GGML_OP_MUL_MAT ? (with_bias ? 3 : 2) : (with_bias ? 6 : 5);
            const int out_nodes[] = { i + n_ops - 1 };
            ggml_op ops[6];
            if (op == GGML_OP_MUL_MAT) {
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = bias_op;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                }
            } else {
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_RESHAPE;
                    ops[2] = GGML_OP_REPEAT;
                    ops[3] = GGML_OP_GET_ROWS;
                    ops[4] = GGML_OP_MUL;
                    ops[5] = bias_op;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_RESHAPE;
                    ops[2] = GGML_OP_REPEAT;
                    ops[3] = GGML_OP_GET_ROWS;
                    ops[4] = GGML_OP_MUL;
                }
            }

            if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                    !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                continue;
            }

            ggml_tensor * mm_node    = cgraph->nodes[i];
            ggml_tensor * scale_node = op == GGML_OP_MUL_MAT ? cgraph->nodes[i + 1] : cgraph->nodes[i + 4];
            ggml_tensor * out_node   = with_bias ? cgraph->nodes[i + n_ops - 1] : scale_node;

            const ggml_tensor * scale = nullptr;
            if (op == GGML_OP_MUL_MAT) {
                scale = get_mul_mat_scale(scale_node, mm_node);
            } else {
                scale = get_mul_mat_id_scale(cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 3], scale_node, mm_node);
            }
            if (!scale) {
                continue;
            }

            const ggml_tensor * bias = with_bias ? get_bias_tensor(out_node, scale_node, bias_op) : nullptr;
            if (with_bias && !bias) {
                continue;
            }
            if (with_bias && bias_op == GGML_OP_ADD && !ggml_are_same_shape(out_node->src[0], out_node->src[1])) {
                continue;
            }
            if (with_bias && bias_op == GGML_OP_ADD_ID && out_node->src[2] != mm_node->src[2]) {
                continue;
            }

            const ggml_tensor * src0 = mm_node->src[0];
            const ggml_tensor * src1 = mm_node->src[1];
            const ggml_tensor * ids  = mm_node->src[2];

            ggml_cuda_mm_fusion_args_host fusion_data{};
            fusion_data.x_bias  = bias;
            fusion_data.x_scale = scale;

            if (ggml_cuda_mmvq_fusion_bench_enabled() && ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, out_node, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = n_ops;
                break;
            }
        }
        if (fused_mul_mat_vec) {
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    // mul_mat + add
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (!ggml_can_fuse(cgraph, i, { op, bias_op })) {
            continue;
        }

        ggml_tensor * mm_node   = cgraph->nodes[i];
        ggml_tensor * bias_node = cgraph->nodes[i + 1];

        ggml_tensor * bias_tensor = nullptr;
        if (bias_op == GGML_OP_ADD) {
            if (bias_node->src[0] == mm_node) {
                bias_tensor = bias_node->src[1];
            } else if (bias_node->src[1] == mm_node) {
                bias_tensor = bias_node->src[0];
            } else {
                continue;
            }
        } else {
            if (bias_node->src[0] != mm_node) {
                continue;
            }
            bias_tensor = bias_node->src[1];
        }

        const ggml_tensor * src0 = mm_node->src[0];
        const ggml_tensor * src1 = mm_node->src[1];
        const ggml_tensor * ids  = mm_node->src[2];

        if (bias_op == GGML_OP_ADD_ID && bias_node->src[2] != ids) {
            continue;
        }

        if (bias_op == GGML_OP_ADD && !ggml_are_same_shape(bias_node->src[0], bias_node->src[1])) {
            continue;
        }

        ggml_cuda_mm_fusion_args_host fusion_data{};
        fusion_data.x_bias = bias_tensor;

        if (ggml_cuda_should_fuse_mul_mat_vec_f(mm_node)) {
            ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }

        if (ggml_cuda_mmvq_fusion_bench_enabled() && ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_rms_norm_fused_add(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
        ggml_cuda_op_rms_norm_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, /*bias_add_node=*/ nullptr, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SILU }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SIGMOID }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SOFTPLUS })) {
        ggml_cuda_op_unary_mul(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SQR }, { GGML_UNARY_OP_RELU })) {
        ggml_cuda_op_relu_sqr(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE }, { GGML_UNARY_OP_TANH })) {
        ggml_cuda_op_softcap(*cuda_ctx, cgraph->nodes[i + 2], node);
        return 2;
    }

    return 0;
}

static void ggml_cuda_graph_evaluate_and_capture(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const bool use_cuda_graph, const bool cuda_graph_update_required, const void * graph_key) {
    bool graph_evaluated_or_captured = false;

    // flag used to determine whether it is an integrated_gpu
    const bool integrated            = ggml_cuda_info().devices[cuda_ctx->device].integrated;

    ggml_cuda_stream_context & stream_ctx = cuda_ctx->stream_context();
    bool                         is_concurrent_event_active = false;
    ggml_cuda_concurrent_event * concurrent_event           = nullptr;
    bool                         should_launch_concurrent_events = false;

    const auto try_launch_concurrent_event = [&](const ggml_tensor * node) {
        if (stream_ctx.concurrent_events.find(node) != stream_ctx.concurrent_events.end()) {
            concurrent_event = &stream_ctx.concurrent_events[node];

            is_concurrent_event_active = true;

            GGML_LOG_DEBUG("Launching %d streams at %s\n", concurrent_event->n_streams, node->name);

            cudaStream_t main_stream = cuda_ctx->stream();  // this should be stream 0
            GGML_ASSERT(cuda_ctx->curr_stream_no == 0);
            CUDA_CHECK(cudaEventRecord(concurrent_event->fork_event, main_stream));

            for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                cudaStream_t stream = cuda_ctx->stream(cuda_ctx->device, i);
                CUDA_CHECK(cudaStreamWaitEvent(stream, concurrent_event->fork_event));
            }
        }
    };

    while (!graph_evaluated_or_captured) {
        // Only perform the graph execution if CUDA graphs are not enabled, or we are capturing the graph.
        // With the use of CUDA graphs, the execution will be performed by the graph launch.
        if (!use_cuda_graph || cuda_graph_update_required) {
            [[maybe_unused]] int prev_i = 0;

            if (stream_ctx.concurrent_events.size() > 0) {
                should_launch_concurrent_events = true;
                for (const auto & [tensor, event] : stream_ctx.concurrent_events) {
                    should_launch_concurrent_events = should_launch_concurrent_events && event.is_valid();
                }
            }

            if (should_launch_concurrent_events) {
                // Restore original node order within each concurrent region to enable fusion within streams

                std::unordered_map<const ggml_tensor *, int> node_to_idx;
                node_to_idx.reserve(cgraph->n_nodes);
                for (int i = 0; i < cgraph->n_nodes; ++i) {
                    node_to_idx[cgraph->nodes[i]] = i;
                }

                for (auto & [fork_node, event] : stream_ctx.concurrent_events) {
                    // Find positions of all nodes from this event in the current graph
                    std::vector<int> positions;
                    positions.reserve(event.original_order.size());

                    bool all_found = true;
                    for (const ggml_tensor * orig_node : event.original_order) {
                        auto it = node_to_idx.find(orig_node);
                        if (it != node_to_idx.end()) {
                            positions.push_back(it->second);
                        } else {
                            all_found = false;
                            break;
                        }
                    }

                    if (!all_found || positions.size() != event.original_order.size()) {
                        continue;
                    }

                    // Sort positions to get contiguous range
                    std::vector<int> sorted_positions = positions;
                    std::sort(sorted_positions.begin(), sorted_positions.end());

                    bool is_contiguous = true;
                    for (size_t i = 1; i < sorted_positions.size(); ++i) {
                        if (sorted_positions[i] != sorted_positions[i-1] + 1) {
                            is_contiguous = false;
                            break;
                        }
                    }

                    if (!is_contiguous) {
                        continue;
                    }

                    // Restore original order at the sorted positions
                    int start_pos = sorted_positions[0];
                    for (size_t i = 0; i < event.original_order.size(); ++i) {
                        cgraph->nodes[start_pos + i] = const_cast<ggml_tensor *>(event.original_order[i]);
                    }
                }
            } else {
                stream_ctx.concurrent_events.clear();
            }

            for (int i = 0; i < cgraph->n_nodes; i++) {
                ggml_tensor * node = cgraph->nodes[i];
                if (is_concurrent_event_active) {
                    GGML_ASSERT(concurrent_event);

                    if (node == concurrent_event->join_node) {
                        cuda_ctx->curr_stream_no = 0;
                        for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                            // Wait on join events of forked streams in the main stream
                            CUDA_CHECK(cudaEventRecord(concurrent_event->join_events[i - 1],
                                                       cuda_ctx->stream(cuda_ctx->device, i)));
                            CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), concurrent_event->join_events[i - 1]));
                        }

                        is_concurrent_event_active = false;
                        concurrent_event           = nullptr;
                    } else {
                        GGML_ASSERT (concurrent_event->stream_mapping.find(node) != concurrent_event->stream_mapping.end());
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                } else if (i - prev_i > 1) {
                    //the previous node was fused
                    const ggml_tensor * prev_node = cgraph->nodes[i - 1];
                    try_launch_concurrent_event(prev_node);

                    if (is_concurrent_event_active) {
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                }

                prev_i = i;

                if (ggml_cuda_is_view_or_noop(node)) {
                    continue;
                }

                if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                    continue;
                }

                int nodes_to_skip = ggml_cuda_try_fuse(cuda_ctx, cgraph, i);

                if (nodes_to_skip != 0) {
#ifdef GGML_CUDA_DEBUG
                    const int last_fused = i + nodes_to_skip;
                    GGML_LOG_INFO("nodes_fused: %d, first: %s (%s), last: %s (%s)\n",
                            nodes_to_skip + 1, ggml_op_name(node->op), node->name,
                            ggml_op_name(cgraph->nodes[last_fused]->op), cgraph->nodes[last_fused]->name);
#endif
                    i += nodes_to_skip;
                    continue;
                }
#ifndef NDEBUG
                assert(node->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device));
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    if (node->src[j] != nullptr) {
                        assert(node->src[j]->buffer);
                        assert(node->src[j]->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) ||
                               (integrated && ggml_backend_buft_is_cuda_host(node->src[j]->buffer->buft)));
                    }
                }
#else
                GGML_UNUSED(integrated);
#endif  // NDEBUG

                bool ok = ggml_cuda_compute_forward(*cuda_ctx, node);
                if (!ok) {
                    GGML_LOG_ERROR("%s: op not supported %s (%s)\n", __func__, node->name, ggml_op_name(node->op));
                }
                GGML_ASSERT(ok);

                if (!is_concurrent_event_active) {
                    try_launch_concurrent_event(node);
               }
            }
        }

#ifdef USE_CUDA_GRAPH
        ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
        if (use_cuda_graph && cuda_graph_update_required) { // End CUDA graph capture
            if (graph->graph != nullptr) {
                CUDA_CHECK(cudaGraphDestroy(graph->graph));
                graph->graph = nullptr;
            }

            CUDA_CHECK(cudaStreamEndCapture(cuda_ctx->stream(), &graph->graph));
            graph_evaluated_or_captured = true; // CUDA graph has been captured

            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            if (ggml_cuda_lock_counter.fetch_sub(1, std::memory_order_relaxed) == 1) {
                ggml_cuda_lock_cv.notify_all();
            }
        } else {
            graph_evaluated_or_captured = true; // ggml graph has been directly evaluated
        }
    }

    if (use_cuda_graph) {
        ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
        if (graph->instance == nullptr) { // Create executable graph from captured graph.
#if defined(GGML_CUDA_RESIDENT_GRAPHS)
            if (ggml_cuda_graphs_frozen()) {
                GGML_ABORT("R4.4.6 strict CUDA: attempted cudaGraphInstantiate after READY");
            }
#endif
            CUDA_CHECK(cudaGraphInstantiate(&graph->instance, graph->graph, NULL, NULL, 0));
#if defined(GGML_CUDA_RESIDENT_GRAPHS)
            g_ggml_cuda_graph_exec_created.fetch_add(1, std::memory_order_relaxed);
#endif
        }
        if (cuda_graph_update_required) { // Update graph executable
            ggml_cuda_graph_update_executable(cuda_ctx, graph_key);
        }
        // Launch graph
        CUDA_CHECK(cudaGraphLaunch(graph->instance, cuda_ctx->stream()));
#else
        GGML_UNUSED(graph_key);
        graph_evaluated_or_captured = true;
#endif  // USE_CUDA_GRAPH
    }
}

#ifdef USE_CUDA_GRAPH
static bool ggml_cuda_graph_set_enabled(ggml_backend_cuda_context * cuda_ctx, const void * graph_key) {
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
#if defined(GGML_CUDA_RESIDENT_GRAPHS)
    if (graph == nullptr) {
        // Frozen cache miss: direct CUDA execution, never capture/instantiate.
        return false;
    }
#endif
    if (graph->graph == nullptr) {
        if (ggml_cuda_info().devices[cuda_ctx->device].cc < GGML_CUDA_CC_VOLTA) {
            if (!graph->disable_due_to_gpu_arch) {
                GGML_LOG_DEBUG("%s: disabling CUDA graphs due to GPU architecture\n", __func__);
            }
            graph->disable_due_to_gpu_arch = true;
        }
    }

    return graph->is_enabled();
}
#endif // USE_CUDA_GRAPH

static enum ggml_status ggml_backend_cuda_graph_compute_one(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph) {
    if (!cgraph || cgraph->n_nodes == 0) return GGML_STATUS_SUCCESS;

    bool use_cuda_graph             = false;
    bool cuda_graph_update_required = false;
    const void * graph_key = nullptr;

#ifdef USE_CUDA_GRAPH
    graph_key = ggml_cuda_graph_get_key(cgraph);
    const bool graph_enabled_for_key = ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);

    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
    if (graph_enabled_for_key && graph != nullptr && graph->is_enabled()) {
        const bool graph_compatible = ggml_cuda_graph_check_compability(cgraph);
        if (graph_compatible) {
#if defined(GGML_CUDA_RESIDENT_GRAPHS)
            const bool frozen = ggml_cuda_graphs_frozen();
#else
            const bool frozen = false;
#endif
            const bool properties_changed = ggml_cuda_graph_update_required(cuda_ctx, cgraph, !frozen);
            if (frozen) {
                if (!properties_changed && graph->warmup_complete && graph->instance != nullptr) {
                    use_cuda_graph = true;
                    cuda_graph_update_required = false;
                }
            } else if (!graph->warmup_complete) {
                if (!properties_changed) {
                    graph->warmup_complete = true;
                    GGML_LOG_DEBUG("%s: CUDA graph segment warmup complete key=%p nodes=%d\n",
                            __func__, graph_key, cgraph->n_nodes);
                    use_cuda_graph = true;
                    cuda_graph_update_required = true;
                }
            } else if (properties_changed) {
                graph->warmup_complete = false;
                GGML_LOG_DEBUG("%s: CUDA graph segment warmup reset key=%p\n", __func__, graph_key);
            } else {
                use_cuda_graph = true;
                cuda_graph_update_required = graph->instance == nullptr;
            }
        }
    }
#endif

    if (use_cuda_graph && cuda_graph_update_required) {
        {
            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            ggml_cuda_lock_counter.fetch_add(1, std::memory_order_relaxed);
        }
#if defined(GGML_CUDA_RESIDENT_GRAPHS)
        g_ggml_cuda_graph_capture_started.fetch_add(1, std::memory_order_relaxed);
#endif
        CUDA_CHECK(cudaStreamBeginCapture(cuda_ctx->stream(), cudaStreamCaptureModeRelaxed));
    }
    ggml_cuda_graph_evaluate_and_capture(cuda_ctx, cgraph, use_cuda_graph, cuda_graph_update_required, graph_key);
    return GGML_STATUS_SUCCESS;
}

static bool ggml_cuda_h200_dynamic_barrier(const ggml_tensor * node) {
    // Despite the historical name this is now the generic segmented-capture
    // barrier predicate.  Host-synchronizing MUL_MAT_ID nodes must be isolated
    // exactly like dynamic staged-MoE nodes, otherwise a single flagged expert
    // op disables the entire CUDA graph or, worse, is captured and crashes.
    return node && (node->op == GGML_OP_H200_MOE_ROUTED ||
                    node->op == GGML_OP_MOE_COLD_GPU ||
                    node->op == GGML_OP_H200_DG_MATMUL ||
                    ggml_cuda_mmid_requires_host_sync(node));
}

static bool ggml_cuda_h200_segmented_graphs_enabled() {
    const char * e = std::getenv("LLAMA_H200_SEGMENTED_GRAPHS");
    return !e || !*e || std::atoi(e) != 0;
}

static enum ggml_status ggml_backend_cuda_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(cuda_ctx->device);

#ifdef USE_CUDA_GRAPH
    // GLM-5.2 routed MoE has a route-dependent host-staging barrier. Capture
    // every compatible region before/after it as an independent CUDA graph,
    // execute only the dynamic node directly, then resume capture. This keeps
    // attention/dense graph replay without recreating the R3 cross-stream
    // capture failure or globally disabling graphs for the entire transformer.
    if (ggml_cuda_h200_segmented_graphs_enabled()) {
        bool has_barrier = false;
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            if (ggml_cuda_h200_dynamic_barrier(cgraph->nodes[i])) { has_barrier = true; break; }
        }
        if (has_barrier) {
            static std::atomic<bool> announced{false};
            if (!announced.exchange(true)) {
                GGML_LOG_INFO("R4.5.1 segmented CUDA graphs active: capture compatible ranges around dynamic MoE/MMID host-sync barriers\n");
            }
            int begin = 0;
            for (int i = 0; i < cgraph->n_nodes; ++i) {
                if (!ggml_cuda_h200_dynamic_barrier(cgraph->nodes[i])) continue;
                if (cgraph->nodes[i]->op == GGML_OP_H200_DG_MATMUL) {
                    static std::atomic<bool> h200_dg_graph_barrier_announced{false};
                    if (!h200_dg_graph_barrier_announced.exchange(true)) {
                        GGML_LOG_INFO("H200 DG graph barrier active: host-only single-copy DeepGEMM executes outside CUDA capture\n");
                    }
                }
                if (begin < i) {
                    ggml_cgraph seg = ggml_graph_view(cgraph, begin, i);
                    const enum ggml_status st = ggml_backend_cuda_graph_compute_one(cuda_ctx, &seg);
                    if (st != GGML_STATUS_SUCCESS) return st;
                }
                ggml_cgraph barrier = ggml_graph_view(cgraph, i, i + 1);
                const enum ggml_status st = ggml_backend_cuda_graph_compute_one(cuda_ctx, &barrier);
                if (st != GGML_STATUS_SUCCESS) return st;
                begin = i + 1;
            }
            if (begin < cgraph->n_nodes) {
                ggml_cgraph seg = ggml_graph_view(cgraph, begin, cgraph->n_nodes);
                return ggml_backend_cuda_graph_compute_one(cuda_ctx, &seg);
            }
            return GGML_STATUS_SUCCESS;
        }
    }
#endif
    return ggml_backend_cuda_graph_compute_one(cuda_ctx, cgraph);
}

static void ggml_backend_cuda_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    CUDA_CHECK(cudaEventRecord((cudaEvent_t)event->context, cuda_ctx->stream()));
}

static void ggml_backend_cuda_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    if (ggml_backend_is_cuda(backend)) {
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), (cudaEvent_t)event->context, 0));
    } else {
#if 0
        // untested
        auto wait_fn = [](void * user_data) {
            ggml_backend_event_t event = (ggml_backend_event_t)user_data;
            ggml_backend_event_synchronize(event);
        };

        CUDA_CHECK(cudaLaunchHostFunc(cuda_ctx->stream(), wait_fn, event));
#endif
        GGML_ABORT("fatal error");
    }
}

static void ggml_backend_cuda_graph_optimize(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

#ifdef USE_CUDA_GRAPH
    const void * graph_key = ggml_cuda_graph_get_key(cgraph);
    const bool use_cuda_graph = ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);
#else
    const bool use_cuda_graph = false;
    GGML_UNUSED(cuda_ctx);
    GGML_UNUSED(cgraph);
#endif

    static bool enable_graph_optimization = [] {
        const char * env     = getenv("GGML_CUDA_GRAPH_OPT");
        return env != nullptr && atoi(env) == 1;
    }();

    if (!enable_graph_optimization) {
        return;
    }

    ggml_cuda_stream_context & stream_context = cuda_ctx->stream_context();
    stream_context.reset();

    if (!use_cuda_graph || ggml_backend_cuda_get_device_count() != 1) {
        return;
    }

    // number of out-degrees for a particular node
    std::unordered_map<const ggml_tensor *, int> fan_out;
    // reverse mapping of node to index in the cgraph
    std::unordered_map<const ggml_tensor *, int> node_indices;

    const auto & is_noop = [](const ggml_tensor * node) -> bool {
        return ggml_is_empty(node) || node->op == GGML_OP_NONE || node->op == GGML_OP_RESHAPE ||
               node->op == GGML_OP_TRANSPOSE || node->op == GGML_OP_VIEW || node->op == GGML_OP_PERMUTE;
    };

    const auto & depends_on = [](const ggml_tensor * dst, const ggml_tensor * src) -> bool {
        for (uint32_t s = 0; s < GGML_MAX_SRC; ++s) {
            if (dst->src[s] == src) {
                return true;
            }
        }
        // implicit dependency if they view the same tensor
        const ggml_tensor * dst2 = dst->view_src ? dst->view_src : dst;
        const ggml_tensor * src2 = src->view_src ? src->view_src : src;
        if (dst2 == src2) {
            return true;
        }
        return false;
    };

    for (int node_idx = 0; node_idx < cgraph->n_nodes; node_idx++) {
        const ggml_tensor * node = cgraph->nodes[node_idx];
        node_indices[node]       = node_idx;

        if (is_noop(node)) {
            continue;
        }
        for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
            const ggml_tensor * src = cgraph->nodes[node_idx]->src[src_idx];
            //TODO: check why nrows > 1 fails
            if (node && !is_noop(node) && ggml_nrows(node) <= 1) {
                fan_out[src] += 1;
            }
        }
    }

    // Target Q, K, V for concurrency
    // this is a more general way to find nodes which can be candidates for concurrency (although it has not been tested for anything else):
    // 1. find fan-out (fork) nodes where the same input is used at least N times (in QKV, it would be "attn-norm")
    // 2. find the join node, where 2 or more of the outputs are required (in QKV, this would "KQ" or "flash-attn")
    // 3. account for all branches from the fork to the join
    // 4. To extend lifetimes of the tensors, we interleave the branches (see below for more details)
    // 5. save the original cgraph and restore it in graph_compute, to enable fusion within streams
    // See discussion: https://github.com/ggml-org/llama.cpp/pull/16991#issuecomment-3522620030

    const int min_fan_out = 3;
    const int max_fan_out = 3;

    // store {fork_idx, join_idx}
    std::vector<std::pair<int, int>> concurrent_node_ranges;

    for (const auto & [root_node, count] : fan_out) {
        if (count >= min_fan_out && count <= max_fan_out) {
            const int root_node_idx = node_indices[root_node];

            // only optimize for attn_norm
            // TODO: make this more generic
            if (!strstr(root_node->name, "attn_norm")) {
                continue;
            }

            bool is_part_of_event = false;
            for (const auto & [start, end] : concurrent_node_ranges) {
                if (root_node_idx >= start && root_node_idx <= end) {
                    is_part_of_event = true;
                }
            }

            if (is_part_of_event) {
                continue;
            }

            std::vector<std::vector<const ggml_tensor *>> nodes_per_branch;
            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * node = cgraph->nodes[i];
                if (!is_noop(node) && depends_on(node, root_node)) {
                    nodes_per_branch.push_back({ node });
                }
            }

            GGML_ASSERT(nodes_per_branch.size() == (size_t) count);

            //find the join point
            const ggml_tensor * join_node = nullptr;

            const auto & belongs_to_branch = [&](const ggml_tensor *                      node,
                                                 const std::vector<const ggml_tensor *> & branch) -> bool {
                for (const ggml_tensor * n : branch) {
                    if (depends_on(node, n)) {
                        return true;
                    }
                }
                return false;
            };

            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * curr_node = cgraph->nodes[i];

                int num_joins = 0;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    if (belongs_to_branch(curr_node, nodes_per_branch[branch_idx])) {
                        num_joins++;
                    }
                }

                if (num_joins >= 2) {
                    join_node = curr_node;
                    break;
                }

                bool found_branch = false;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    std::vector<const ggml_tensor *> & branch_vec = nodes_per_branch[branch_idx];
                    if (belongs_to_branch(curr_node, branch_vec)) {
                        //continue accumulating
                        if (std::find(branch_vec.begin(), branch_vec.end(), curr_node) == branch_vec.end()) {
                            branch_vec.push_back(curr_node);
                        }
                        found_branch = true;
                    }
                }

                if (!found_branch && is_noop(curr_node)) {
                    // we can put it in any branch because it will be ignored
                    nodes_per_branch[0].push_back({ curr_node });
                }
            }

            if (join_node) {
                //Create ggml_cuda_concurrent_event
                ggml_cuda_concurrent_event concurrent_event(nodes_per_branch.size());
                concurrent_event.join_node = join_node;

                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    for (const ggml_tensor * n : nodes_per_branch[branch_idx]) {
                        concurrent_event.stream_mapping[n] = branch_idx + 1;
                    }
                }

                int fork_node_idx = node_indices[root_node];
                int join_node_idx = node_indices[join_node];

                int       current_branch_idx = 0;
                int       current_node_idx   = fork_node_idx + 1;
                const int n_branches         = nodes_per_branch.size();

                int total_branch_nodes = 0;
                for (std::vector<const ggml_tensor *> branch_nodes : nodes_per_branch) {
                    total_branch_nodes += branch_nodes.size();
                }

                // there are other nodes in the middle which are unaccounted for
                // usually (cpy) nodes, then ignore this fork
                if (join_node_idx - fork_node_idx - 1 != total_branch_nodes) {
                    GGML_LOG_DEBUG(
                        "Skipping %s because the number of nodes in the middle is not equal to the total number of "
                        "branch nodes %d != %d\n",
                        root_node->name, join_node_idx - fork_node_idx - 1, total_branch_nodes);
                    continue;
                }

                // Save the original order of nodes in this region before interleaving
                // This is used later to restore grouping for fusion within streams
                concurrent_event.original_order.reserve(total_branch_nodes);
                for (int i = fork_node_idx + 1; i < join_node_idx; ++i) {
                    concurrent_event.original_order.push_back(cgraph->nodes[i]);
                }

                std::unordered_map<const ggml_tensor *, ggml_cuda_concurrent_event> & concurrent_events = cuda_ctx->stream_context().concurrent_events;
                GGML_ASSERT(concurrent_events.find(root_node) == concurrent_events.end());
                concurrent_events.emplace(root_node, std::move(concurrent_event));
                GGML_LOG_DEBUG("Adding stream at node %s %p\n", root_node->name, root_node);
                concurrent_node_ranges.emplace_back(fork_node_idx, join_node_idx);

                // interleave tensors to extend lifetimes so that ggml graph doesn't recycle them
                // example transformation:
                // [attn-norm, QMul, QNorm, QRope, KMul, KNorm, KRope, VMul, attn] ->
                // [attn-norm, QMul, KMul, VMul, QNorm, VNorm, QRope, KRope, attn]
                while (current_node_idx < join_node_idx) {
                    std::vector<const ggml_tensor *> & branch_nodes = nodes_per_branch[current_branch_idx];

                    bool has_node = false;
                    for (std::vector<const ggml_tensor *> branch_node : nodes_per_branch) {
                        has_node |= branch_node.size() > 0;
                    }

                    GGML_ASSERT(has_node);

                    if (branch_nodes.empty()) {
                        current_branch_idx = (current_branch_idx + 1) % n_branches;
                        continue;
                    }

                    cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                    current_node_idx++;
                    branch_nodes.erase(branch_nodes.begin());

                    // append all empty nodes
                    while (!branch_nodes.empty() && is_noop(branch_nodes.front())) {
                        cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                        current_node_idx++;
                        branch_nodes.erase(branch_nodes.begin());
                    }

                    current_branch_idx = (current_branch_idx + 1) % n_branches;
                }
            }
        }
    }
}

static const ggml_backend_i ggml_backend_cuda_interface = {
    /* .get_name                = */ ggml_backend_cuda_get_name,
    /* .free                    = */ ggml_backend_cuda_free,
    /* .set_tensor_async        = */ ggml_backend_cuda_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_cuda_get_tensor_async,
    /* .set_tensor_2d_async     = */ ggml_backend_cuda_set_tensor_2d_async,
    /* .get_tensor_2d_async     = */ ggml_backend_cuda_get_tensor_2d_async,
    /* .cpy_tensor_async        = */ ggml_backend_cuda_cpy_tensor_async,
    /* .synchronize             = */ ggml_backend_cuda_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_cuda_graph_compute,
    /* .event_record            = */ ggml_backend_cuda_event_record,
    /* .event_wait              = */ ggml_backend_cuda_event_wait,
    /* .graph_optimize          = */ ggml_backend_cuda_graph_optimize,
};

static ggml_guid_t ggml_backend_cuda_guid() {
    static ggml_guid guid = { 0x2c, 0xdd, 0xe8, 0x1c, 0x65, 0xb3, 0x65, 0x73, 0x6a, 0x12, 0x88, 0x61, 0x1c, 0xc9, 0xdc, 0x25 };
    return &guid;
}

bool ggml_backend_is_cuda(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_cuda_guid());
}

int ggml_backend_cuda_get_device_count() {
    return ggml_cuda_info().device_count;
}

static std::string ggml_cuda_device_description(int device) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(device)));

    const ggml_cuda_device_info & info = ggml_cuda_info();
    std::string description = prop.name;
    if (info.device_count > info.physical_device_count) {
        description += " (physical device " + std::to_string(info.devices[device].physical_device) +
                       ", virtual device " + std::to_string(info.devices[device].virtual_index) + ")";
    }
    return description;
}

void ggml_backend_cuda_get_device_description(int device, char * description, size_t description_size) {
    snprintf(description, description_size, "%s", ggml_cuda_device_description(device).c_str());
}

static int ggml_cuda_physical_device_share_count(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    GGML_ASSERT(device >= 0 && device < info.device_count);
    return info.devices[device].physical_share_count;
}

void ggml_backend_cuda_get_device_memory(int device, size_t * free, size_t * total) {
    ggml_cuda_set_device(device);

    CUDA_CHECK(cudaMemGetInfo(free, total));

    // virtual devices sharing one physical GPU share its memory pool; split it between them
    const int share_count = ggml_cuda_physical_device_share_count(device);
    *free  /= share_count;
    *total /= share_count;
}

bool ggml_backend_cuda_register_host_buffer(void * buffer, size_t size) {
    if (getenv("GGML_CUDA_REGISTER_HOST") == nullptr) {
        return false;
    }

#if CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA) || defined(GGML_USE_HIP)
    cudaError_t err = cudaHostRegister(buffer, size, cudaHostRegisterPortable | cudaHostRegisterReadOnly);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();

        GGML_LOG_DEBUG("%s: failed to register %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return false;
    }
    return true;
#else
    GGML_UNUSED(buffer);
    GGML_UNUSED(size);
    return false;
#endif // CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA)
}

void ggml_backend_cuda_unregister_host_buffer(void * buffer) {
    if (getenv("GGML_CUDA_REGISTER_HOST") == nullptr) {
        return;
    }

    cudaError_t err = cudaHostUnregister(buffer);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
    }
}


bool ggml_backend_cuda_register_host_buffer_mapped(void * buffer, size_t size, void ** device_alias) {
    if (!buffer || size == 0 || !device_alias) return false;
    *device_alias = nullptr;
#if CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA) || defined(GGML_USE_HIP)
    cudaError_t err = cudaHostRegister(buffer, size,
            cudaHostRegisterPortable | cudaHostRegisterMapped | cudaHostRegisterReadOnly);
    if (err != cudaSuccess) {
        (void) cudaGetLastError();
        GGML_LOG_WARN("%s: cudaHostRegister(mapped) failed for %.2f MiB: %s\n",
                __func__, size/1048576.0, cudaGetErrorString(err));
        return false;
    }
    err = cudaHostGetDevicePointer(device_alias, buffer, 0);
    if (err != cudaSuccess || !*device_alias) {
        (void) cudaGetLastError();
        (void) cudaHostUnregister(buffer);
        *device_alias = nullptr;
        GGML_LOG_WARN("%s: cudaHostGetDevicePointer failed: %s\n", __func__, cudaGetErrorString(err));
        return false;
    }
    return true;
#else
    GGML_UNUSED(buffer); GGML_UNUSED(size); GGML_UNUSED(device_alias);
    return false;
#endif
}

void ggml_backend_cuda_unregister_host_buffer_mapped(void * buffer) {
    if (!buffer) return;
    cudaError_t err = cudaHostUnregister(buffer);
    if (err != cudaSuccess) (void) cudaGetLastError();
}


// backend device

struct ggml_backend_cuda_device_context {
    int device;
    std::string name;
    std::string description;
    std::string pci_bus_id;
    int op_offload_min_batch_size;
};

static const char * ggml_backend_cuda_device_get_name(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->name.c_str();
}

static const char * ggml_backend_cuda_device_get_description(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->description.c_str();
}

#if defined(__linux__)
// Helper function to get available memory from /proc/meminfo for UMA systems
static bool ggml_backend_cuda_get_available_uma_memory(long * available_memory_kb, long * free_swap_kb) {
    FILE * meminfo_file = nullptr;
    // 2KB buffer for reading /proc/meminfo since it does not report size info, should be enough
    const size_t BUFFER_SIZE = 2048;
    auto file_buffer = std::make_unique<char[]>(BUFFER_SIZE);
    size_t bytes_read = 0;
    long huge_tlb_total_pages = -1;
    long huge_tlb_free_pages = -1;
    long huge_tlb_page_size = -1;

    if (available_memory_kb == nullptr || free_swap_kb == nullptr) {
        return false;
    }

    meminfo_file = fopen("/proc/meminfo", "r");
    if (meminfo_file == nullptr) {
        GGML_LOG_ERROR("%s: failed to open /proc/meminfo\n", __func__);
        return false;
    }

    // Read file into buffer
    bytes_read = fread(file_buffer.get(), 1, BUFFER_SIZE - 1, meminfo_file);
    fclose(meminfo_file);

    if (bytes_read == 0) {
        GGML_LOG_ERROR("%s: failed to read from /proc/meminfo\n", __func__);
        return false;
    }
    file_buffer[bytes_read] = '\0';

    *available_memory_kb = -1;
    *free_swap_kb = -1;

    // Parse the file buffer line by line
    char * line = file_buffer.get();
    char * line_next;
    while (line < file_buffer.get() + bytes_read) {
        // Find the end of the current line
        line_next = strchr(line, '\n');
        if (line_next != nullptr) {
            *line_next = '\0';
            line_next++;
        } else {
            line_next = file_buffer.get() + bytes_read;
        }

        long value;
        if (sscanf(line, "MemAvailable: %ld kB", &value) == 1) {
            *available_memory_kb = value;
        } else if (sscanf(line, "SwapFree: %ld kB", &value) == 1) {
            *free_swap_kb = value;
        } else if (sscanf(line, "HugePages_Total: %ld", &value) == 1) {
            huge_tlb_total_pages = value;
        } else if (sscanf(line, "HugePages_Free: %ld", &value) == 1) {
            huge_tlb_free_pages = value;
        } else if (sscanf(line, "Hugepagesize: %ld kB", &value) == 1) {
            huge_tlb_page_size = value;
        }

        line = line_next;
    }

    if (huge_tlb_total_pages != 0 && huge_tlb_total_pages != -1) {
        *available_memory_kb = huge_tlb_free_pages * huge_tlb_page_size;

        // Hugetlbfs pages are not swappable.
        *free_swap_kb = 0;
    }

    GGML_LOG_DEBUG("%s: final available_memory_kb: %ld\n", __func__, *available_memory_kb);
    return true;
}
#endif // defined(__linux__)

static void ggml_backend_cuda_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    ggml_cuda_set_device(ctx->device);
    cudaError_t err = cudaMemGetInfo(free, total);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        GGML_LOG_WARN("%s: cudaMemGetInfo failed (%s), returning 0/0\n", __func__, cudaGetErrorString(err));
        *free = 0;
        *total = 0;
        return;
    }

// ref: https://github.com/ggml-org/llama.cpp/pull/17368
#if defined(__linux__)
    // Check if this is a UMA (Unified Memory Architecture) system
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(ctx->device)));

    // Check if UMA is explicitly enabled via environment variable
    bool uma_env = getenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY") != nullptr;
    bool is_uma = prop.integrated > 0 || uma_env;

    if (is_uma) {
        // For UMA systems (like DGX Spark), use system memory info
        long available_memory_kb = 0;
        long free_swap_kb = 0;

        if (ggml_backend_cuda_get_available_uma_memory(&available_memory_kb, &free_swap_kb) && available_memory_kb > 0) {
            *free = (size_t)available_memory_kb * 1024;
        } else {
            GGML_LOG_ERROR("%s: /proc/meminfo reading failed, using cudaMemGetInfo\n", __func__);
        }
    }
#endif // defined(__linux__)

    // virtual devices sharing one physical GPU share its memory pool; split it between them
    const int share_count = ggml_cuda_physical_device_share_count(ctx->device);
    *free  /= share_count;
    *total /= share_count;
}

static enum ggml_backend_dev_type ggml_backend_cuda_device_get_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *) dev->context;

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(ctx->device)));

    return prop.integrated
        ? GGML_BACKEND_DEVICE_TYPE_IGPU
        : GGML_BACKEND_DEVICE_TYPE_GPU;
}

static void ggml_backend_cuda_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;

    props->name        = ggml_backend_cuda_device_get_name(dev);
    props->description = ggml_backend_cuda_device_get_description(dev);
    props->type        = ggml_backend_cuda_device_get_type(dev);
    props->device_id   = ctx->pci_bus_id.empty() ? nullptr : ctx->pci_bus_id.c_str();
    ggml_backend_cuda_device_get_memory(dev, &props->memory_free, &props->memory_total);

    bool host_buffer = getenv("GGML_CUDA_NO_PINNED") == nullptr;
#ifdef GGML_CUDA_NO_PEER_COPY
    bool events = false;
#else
    bool events = true;
#endif

    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ host_buffer,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ events,
    };
}

static ggml_backend_t ggml_backend_cuda_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    GGML_UNUSED(params);
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ggml_backend_cuda_init(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_buffer_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ggml_backend_cuda_buffer_type(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_host_buffer_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return ggml_backend_cuda_host_buffer_type();
}

// TODO: move these functions here
static bool ggml_backend_cuda_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;

    // check if all the sources are allocated on this device
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (op->src[i] && op->src[i]->buffer && ggml_backend_buft_is_cuda(op->src[i]->buffer->buft)) {
            ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)op->src[i]->buffer->buft->context;
            if (buft_ctx->device != dev_ctx->device) {
                return false;
            }
        }
    }

    // In a GGML_BACKEND_DL build CUDA and HIP/Vulkan devices can coexist in
    // one scheduler. Never claim an op whose source tensor is resident in a
    // foreign accelerator buffer: doing so makes the scheduler duplicate or
    // bounce weights across APIs and can select an invalid backend. CPU/host
    // buffers remain legal offload sources. This code is compiled by HIP too,
    // where ggml_backend_buft_is_cuda() names that backend's native buffers.
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        if (!op->src[i] || !op->src[i]->buffer) continue;
        ggml_backend_buffer_type_t buft = op->src[i]->buffer->buft;
        if (!buft || !buft->device) continue;
        const enum ggml_backend_dev_type bt = ggml_backend_dev_type(buft->device);
        const bool accelerator = bt == GGML_BACKEND_DEVICE_TYPE_GPU || bt == GGML_BACKEND_DEVICE_TYPE_IGPU || bt == GGML_BACKEND_DEVICE_TYPE_ACCEL;
        const bool native = ggml_backend_buft_is_cuda(buft) ||
                            ggml_backend_buft_is_cuda_repack(buft) ||
                            ggml_backend_buft_is_cuda_host(buft);
        if (accelerator && !native) return false;
    }

    // GCN-repacked weights support exactly one op shape: MUL_MAT as
    // src0 (weight), and MUL_MAT_ID as src0 (expert stack). All other
    // ops are unsupported on repacked tensors.
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (op->src[i] && op->src[i]->buffer && ggml_backend_buft_is_cuda_repack(op->src[i]->buffer->buft)) {
            if (op->op != GGML_OP_MUL_MAT && op->op != GGML_OP_MUL_MAT_ID) {
                return false;
            }
            if (op->src[0] && !ggml_cuda_repack_tensor_supported(op->src[0])) {
                return false;
            }
            break;
        }
    }

    switch (op->op) {
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(op)) {
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_SGN:
                case GGML_UNARY_OP_NEG:
                case GGML_UNARY_OP_STEP:
                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_HARDSWISH:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_GELU_QUICK:
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_EXPM1:
                case GGML_UNARY_OP_SOFTPLUS:
                case GGML_UNARY_OP_ELU:
                case GGML_UNARY_OP_XIELU:
                case GGML_UNARY_OP_FLOOR:
                case GGML_UNARY_OP_CEIL:
                case GGML_UNARY_OP_ROUND:
                case GGML_UNARY_OP_TRUNC:
                    // TODO: should become:
                    //return ggml_is_contiguous_rows(op->src[0]);
                    return ggml_is_contiguous(op->src[0]);
                default:
                    return false;
            }
            break;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(op)) {
                case GGML_GLU_OP_REGLU:
                case GGML_GLU_OP_GEGLU:
                case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_SWIGLU_OAI:
                case GGML_GLU_OP_GEGLU_ERF:
                case GGML_GLU_OP_GEGLU_QUICK:
                    return ggml_is_contiguous_1(op->src[0]);
                default:
                    return false;
            }
            break;
        case GGML_OP_MOE_COLD_GPU:
        case GGML_OP_H200_MOE_ROUTED:
            return op->src[0] && op->src[1] && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_I32;
        case GGML_OP_H200_DG_MATMUL:
            return op->src[0] && op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
            {
                struct ggml_tensor * a = op->src[0];
                struct ggml_tensor * b = op->src[1];
                if (a->nb[0] != ggml_element_size(a) || b->nb[0] != ggml_element_size(b)) {
                    return false; // TODO this could in principle be implemented though currently there is no use case.
                }
                if (b->type == GGML_TYPE_F16 && a->type != GGML_TYPE_F16) {
                    return false;
                }
#ifdef GGML_USE_MUSA
                const int cc = ggml_cuda_info().devices[dev_ctx->device].cc;
                if (b->ne[2]*b->ne[3] > 1 && !ggml_is_transposed(a) && !ggml_is_transposed(b)) {
                    if (GGML_CUDA_CC_IS_QY1(cc) && op->op == GGML_OP_MUL_MAT &&
                            a->type == GGML_TYPE_F16 && b->type == GGML_TYPE_F16) {
                        return false;
                    }
                    if (GGML_CUDA_CC_IS_QY2(cc) && op->op == GGML_OP_MUL_MAT_ID &&
                            a->type == GGML_TYPE_Q2_K && b->type == GGML_TYPE_F32) {
                        return false;
                    }
                }
#endif // GGML_USE_MUSA
                switch (a->type) {
                    case GGML_TYPE_F32:
                    case GGML_TYPE_F16:
                    case GGML_TYPE_F8_E4M3:
                    case GGML_TYPE_F8_E5M2:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_MXFP4:
                    case GGML_TYPE_NVFP4:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_Q8_K:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_IQ4_XS:
                    case GGML_TYPE_BF16:
                        return true;
                    default:
                        return false;
                }
            } break;
        case GGML_OP_OUT_PROD:
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_GET_ROWS:
            {
                switch (op->src[0]->type) {
                    case GGML_TYPE_F16:
                    case GGML_TYPE_F32:
                    case GGML_TYPE_BF16:
                    case GGML_TYPE_I32:
                    case GGML_TYPE_Q1_0:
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
                    case GGML_TYPE_IQ4_XS:
                        return true;
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_MXFP4:
                        // 32-value sub-blocks, the row size does not guarantee
                        // the QK_K super-blocks the get_rows kernel iterates on
                        return op->src[0]->ne[0] % QK_K == 0;
                    default:
                        return false;
                }
            } break;
        case GGML_OP_GET_ROWS_BACK:
            {
                return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->ne[2] == 1 && op->ne[3] == 1;
            } break;
        case GGML_OP_SET_ROWS:
            {
                return (
                           (
                               (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_BF16 ||
                               op->type == GGML_TYPE_Q4_0 || op->type == GGML_TYPE_Q4_1 || op->type == GGML_TYPE_Q5_0 ||
                               op->type == GGML_TYPE_Q5_1 || op->type == GGML_TYPE_Q8_0 || op->type == GGML_TYPE_IQ4_NL) &&
                               op->src[0]->type == GGML_TYPE_F32
                           ) || (
                               op->type == GGML_TYPE_F16 && op->src[0]->type == GGML_TYPE_F16
                           )
                       ) &&
                       (op->src[1]->type == GGML_TYPE_I64 || op->src[1]->type == GGML_TYPE_I32);
            } break;
        case GGML_OP_SET:
            {
                const ggml_type t = op->type;
                return (t == GGML_TYPE_F32 || t == GGML_TYPE_I32) &&
                    t == op->src[0]->type &&
                    t == op->src[1]->type;
            } break;
        case GGML_OP_CPY:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if ((src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_BF16 || src0_type == GGML_TYPE_F16) &&
                    (src1_type == GGML_TYPE_F32 || src1_type == GGML_TYPE_BF16 || src1_type == GGML_TYPE_F16)
                ) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q8_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q8_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_IQ4_NL) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == src1_type && ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1])) {
                    return true;
                }
                return false;
            } break;
        case GGML_OP_DUP:
            {
                ggml_type src0_type = op->src[0]->type;
                return src0_type != GGML_TYPE_I32 && src0_type != GGML_TYPE_I16;
            } break;
        case GGML_OP_ARGMAX:
        case GGML_OP_COUNT_EQUAL:
            {
                return true;
            } break;
        case GGML_OP_REPEAT:
            {
                // the CUDA REPEAT path only implements F32/F16; other types assert at runtime
                ggml_type src0_type = op->src[0]->type;
                return src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16;
            } break;
        case GGML_OP_REPEAT_BACK:
                return op->type == GGML_TYPE_F32 && (op->src[0]->ne[2]*op->src[0]->ne[3]) <= (1 << 15);
        case GGML_OP_CONCAT:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                const int32_t dim = op->op_params[0];
                return src0_type == src1_type &&
                       src0_type == op->type &&
                       (
                           (
                               ggml_is_quantized(src0_type) &&
                               (
                                   (
                                       dim == 3 &&
                                       ggml_is_contiguous(op->src[0]) &&
                                       ggml_is_contiguous(op->src[1])
                                   ) || (
                                       dim != 3 &&
                                       ggml_is_contiguous_to_3(op->src[0]) &&
                                       ggml_is_contiguous_to_3(op->src[1])
                                   )
                               ) &&
                               op->src[0]->ne[0] % ggml_blck_size(src0_type) == 0 &&
                               op->src[1]->ne[0] % ggml_blck_size(src0_type) == 0
                           ) || (
                               !ggml_is_quantized(src0_type) &&
                               ggml_blck_size(src0_type) == 1 &&
                               (
                                   ggml_type_size(src0_type) == 1 ||
                                   ggml_type_size(src0_type) == 2 ||
                                   ggml_type_size(src0_type) == 4 ||
                                   ggml_type_size(src0_type) == 8
                               )
                           )
                       );
            } break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                return false;
            } break;
        case GGML_OP_COL2IM_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                return (src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16 || src0_type == GGML_TYPE_BF16) &&
                    op->type == src0_type &&
                    ggml_is_contiguous(op->src[0]) &&
                    ggml_is_contiguous(op);
            } break;
        case GGML_OP_SILU_BACK:
            return ggml_is_contiguous(op->src[0]) && op->src[0]->type == GGML_TYPE_F32;
            break;
        case GGML_OP_NORM:
        case GGML_OP_RMS_NORM:
        case GGML_OP_L2_NORM:
            return ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_RMS_NORM_BACK:
            return ggml_is_contiguous(op->src[0]);
            break;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_ADD_ID:
        case GGML_OP_ADD1:
        case GGML_OP_SCALE:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_CLAMP:
        case GGML_OP_LOG:
            return true;
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) &&
                   (op->src[1]->type == GGML_TYPE_F32 || op->src[1]->type == GGML_TYPE_F16) &&
                   (op->type         == GGML_TYPE_F32 || op->type         == GGML_TYPE_F16);
        case GGML_OP_SSM_SCAN: {
            if (op->src[3]->ne[0] == 1) {
                // Mamba2
                // (kernel only supports (d_state == 128 || d_state == 256) && d_head % 16 == 0)
                return (op->src[0]->ne[0] == 128 || op->src[0]->ne[0] == 256) && op->src[0]->ne[1] % 16 == 0;
            } else {
                // Mamba
                // (kernel only supports d_state == 16, d_head == 1, n_head % 128 == 0, n_group == 1)
                return op->src[0]->ne[0] == 16 && op->src[0]->ne[1] == 1 && op->src[0]->ne[2] % 128 == 0 && op->src[4]->ne[1] == 1;
            }
        }
        case GGML_OP_SSM_CONV: {
            // assumes d_inner % threads == 0
            return op->src[0]->ne[1] % 128 == 0;
        }
        case GGML_OP_CONT:
            return true;
        case GGML_OP_DIAG_MASK_INF:
            return true;
        case GGML_OP_SOFT_MAX:
            return true;
        case GGML_OP_SOFT_MAX_BACK: {
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) op->op_params + 1, sizeof(float));
            return max_bias == 0.0f;
        }
        case GGML_OP_ROLL:
            if(op->src[0]->type == GGML_TYPE_F32) {
                return true;
            }
            return false;
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK: {
            return op->src[0]->nb[0] == ggml_type_size(op->src[0]->type) && ggml_is_contiguous_2(op->src[0]);
        }
        case GGML_OP_IM2COL:
        case GGML_OP_IM2COL_3D:
        case GGML_OP_CONV_2D:
            return true;
        case GGML_OP_CONV_2D_DW:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_CONV_TRANSPOSE_2D:
        case GGML_OP_POOL_2D:
            return true;
        case GGML_OP_ACC:
            // TODO: extend support like so:
            //return ggml_is_contiguous_rows(op->src[0]) && ggml_is_contiguous_rows(op->src[1]);
            return ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]);
        case GGML_OP_SUM:
            return ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_TOP_K:
        case GGML_OP_ARGSORT:
#ifndef GGML_CUDA_USE_CUB
            return op->src[0]->ne[0] <= 1024;
#else
            return true;
#endif
        case GGML_OP_SUM_ROWS:
        case GGML_OP_MEAN:
        case GGML_OP_GROUP_NORM:
            return ggml_is_contiguous(op->src[0]);
        case GGML_OP_PAD:
            return true;
        case GGML_OP_UPSCALE:
        case GGML_OP_PAD_REFLECT_1D:
        case GGML_OP_ARANGE:
        case GGML_OP_TIMESTEP_EMBEDDING:
        case GGML_OP_LEAKY_RELU:
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_GATED_LINEAR_ATTN:
        case GGML_OP_RWKV_WKV7:
            return true;
        case GGML_OP_GATED_DELTA_NET:
            //TODO: enable once MUSA compiler is solved https://github.com/ggml-org/llama.cpp/pull/19504#issuecomment-4018634327
#ifdef GGML_USE_MUSA
            return false;
#else
            return true;
#endif // GGML_USE_MUSA
        case GGML_OP_DSV4_HC_COMB:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_DSV4_HC_PRE:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->type == GGML_TYPE_F32;
        case GGML_OP_DSV4_HC_POST:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 && op->src[3]->type == GGML_TYPE_F32 &&
                op->type == GGML_TYPE_F32;
        case GGML_OP_FLASH_ATTN_EXT:
            return ggml_cuda_flash_attn_ext_supported(dev_ctx->device, op);
        case GGML_OP_CROSS_ENTROPY_LOSS:
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
        case GGML_OP_OPT_STEP_ADAMW:
        case GGML_OP_OPT_STEP_SGD:
        case GGML_OP_FILL:
        case GGML_OP_CUMSUM:
        case GGML_OP_TRI:
        case GGML_OP_DIAG:
        case GGML_OP_SOLVE_TRI:
            return true;
        case GGML_OP_LIGHTNING_INDEXER:
            return ggml_cuda_lightning_indexer_supported(dev_ctx->device, op);

        default:
            return false;
    }
}

static bool ggml_backend_cuda_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;
    const bool integrated = ggml_cuda_info().devices[dev_ctx->device].integrated;
    return (ggml_backend_buft_is_cuda(buft) && buft->device == dev) || (integrated && ggml_backend_buft_is_cuda_host(buft));
}

static int64_t get_op_batch_size(const ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_GET_ROWS:
            return 0;
        case GGML_OP_MUL_MAT:
            return op->ne[1];
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
            return op->ne[2];
        default:
            return ggml_nrows(op);
    }
}

static bool ggml_backend_cuda_device_offload_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;

    return get_op_batch_size(op) >= dev_ctx->op_offload_min_batch_size;
}

static ggml_backend_event_t ggml_backend_cuda_device_event_new(ggml_backend_dev_t dev) {
#ifdef GGML_CUDA_NO_PEER_COPY
    return nullptr;
#else
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *)dev->context;

    ggml_cuda_set_device(dev_ctx->device);

    cudaEvent_t event;
    CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));

    return new ggml_backend_event {
        /* .device  = */ dev,
        /* .context = */ event,
    };
#endif
}

static void ggml_backend_cuda_device_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);

    CUDA_CHECK(cudaEventDestroy((cudaEvent_t)event->context));
    delete event;
}

static void ggml_backend_cuda_device_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);
    CUDA_CHECK(cudaEventSynchronize((cudaEvent_t)event->context));
}

static bool ggml_backend_cuda_device_event_query(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);
    const cudaError_t err = cudaEventQuery((cudaEvent_t) event->context);
    if (err == cudaSuccess) {
        return true;
    }
    if (err == cudaErrorNotReady) {
        return false;
    }
    CUDA_CHECK(err);
    return false;
}

static const ggml_backend_device_i ggml_backend_cuda_device_interface = {
    /* .get_name                = */ ggml_backend_cuda_device_get_name,
    /* .get_description         = */ ggml_backend_cuda_device_get_description,
    /* .get_memory              = */ ggml_backend_cuda_device_get_memory,
    /* .get_type                = */ ggml_backend_cuda_device_get_type,
    /* .get_props               = */ ggml_backend_cuda_device_get_props,
    /* .init_backend            = */ ggml_backend_cuda_device_init_backend,
    /* .get_buffer_type         = */ ggml_backend_cuda_device_get_buffer_type,
    /* .get_host_buffer_type    = */ ggml_backend_cuda_device_get_host_buffer_type,
    /* .buffer_from_host_ptr    = */ NULL,
    /* .supports_op             = */ ggml_backend_cuda_device_supports_op,
    /* .supports_buft           = */ ggml_backend_cuda_device_supports_buft,
    /* .offload_op              = */ ggml_backend_cuda_device_offload_op,
    /* .event_new               = */ ggml_backend_cuda_device_event_new,
    /* .event_free              = */ ggml_backend_cuda_device_event_free,
    /* .event_synchronize       = */ ggml_backend_cuda_device_event_synchronize,
    /* .event_query             = */ ggml_backend_cuda_device_event_query,
};

// backend reg

struct ggml_backend_cuda_reg_context {
    std::vector<ggml_backend_dev_t> devices;
};

static const char * ggml_backend_cuda_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return GGML_CUDA_NAME;
}

static size_t ggml_backend_cuda_reg_get_device_count(ggml_backend_reg_t reg) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    return ctx->devices.size();
}

static ggml_backend_dev_t ggml_backend_cuda_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    GGML_ASSERT(index < ctx->devices.size());
    return ctx->devices[index];
}

// Extra buffer types exposed via ggml_backend_dev_get_extra_bufts.
// The GCN-repack buffer type is returned here so that model loading can
// allocate weight tensors in the repacked layout on gfx906.
static ggml_backend_buffer_type_t * ggml_backend_cuda_device_get_extra_bufts(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *)dev->context;

    // one lazily-built, null-terminated list per device (the env gate
    // and device arch cannot change mid-process)
    static std::vector<ggml_backend_buffer_type_t> bufts[GGML_CUDA_MAX_DEVICES];
    auto & v = bufts[dev_ctx->device];
    if (v.empty()) {
        ggml_backend_buffer_type_t repack = ggml_backend_cuda_repack_buffer_type(dev_ctx->device);
        if (repack != nullptr) {
            v.push_back(repack);
        }
        v.push_back(nullptr);
    }
    return v.data();
}

static ggml_backend_feature * ggml_backend_cuda_get_features(ggml_backend_reg_t reg) {
    static std::vector<ggml_backend_feature> features = []() {
        std::vector<ggml_backend_feature> features;
    #define _STRINGIFY(...) #__VA_ARGS__
    #define STRINGIFY(...) _STRINGIFY(__VA_ARGS__)

    #ifdef __CUDA_ARCH_LIST__
        features.push_back({ "ARCHS", STRINGIFY(__CUDA_ARCH_LIST__) });
    #endif

    #ifdef GGML_CUDA_FORCE_MMQ
        features.push_back({ "FORCE_MMQ", "1" });
    #endif

    #ifdef GGML_CUDA_FORCE_CUBLAS
        features.push_back({ "FORCE_CUBLAS", "1" });
    #endif

    #ifndef GGML_USE_VMM
        features.push_back({ "NO_VMM", "1" });
    #endif

    #ifdef GGML_CUDA_NO_PEER_COPY
        features.push_back({ "NO_PEER_COPY", "1" });
    #endif

    #ifdef GGML_CUDA_USE_GRAPHS
        features.push_back({ "USE_GRAPHS", "1" });
    #endif
    #ifdef GGML_CUDA_RESIDENT_GRAPHS
        features.push_back({ "RESIDENT_GRAPHS", "1" });
    #endif
    #ifdef GGML_CUDA_STRICT_IO
        features.push_back({ "STRICT_IO", "1" });
    #endif

    #ifdef GGML_CUDA_FA_ALL_QUANTS
        features.push_back({ "FA_ALL_QUANTS", "1" });
    #endif

    {
        const auto & info = ggml_cuda_info();
        for (int id = 0; id < info.device_count; ++id) {
            if (blackwell_mma_available(info.devices[id].cc)) {
                features.push_back({ "BLACKWELL_NATIVE_FP4", "1"});
                break;
            }
        }
    }

    #undef _STRINGIFY
    #undef STRINGIFY

        features.push_back({ nullptr, nullptr });

        return features;
    }();

    return features.data();

    GGML_UNUSED(reg);
}

static void * ggml_backend_cuda_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_UNUSED(reg);
    if (strcmp(name, "ggml_backend_comm_init") == 0) {
        return (void *)ggml_backend_cuda_comm_init;
    }
    if (strcmp(name, "ggml_backend_comm_free") == 0) {
        return (void *)ggml_backend_cuda_comm_free;
    }
    if (strcmp(name, "ggml_backend_comm_allreduce_tensor") == 0) {
        return (void *)ggml_backend_cuda_comm_allreduce_tensor;
    }
    if (strcmp(name, "ggml_backend_register_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_register_host_buffer;
    }
    if (strcmp(name, "ggml_backend_unregister_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_unregister_host_buffer;
    }
    if (strcmp(name, "ggml_backend_cuda_register_host_buffer_mapped") == 0) {
        return (void *)ggml_backend_cuda_register_host_buffer_mapped;
    }
    if (strcmp(name, "ggml_backend_cuda_unregister_host_buffer_mapped") == 0) {
        return (void *)ggml_backend_cuda_unregister_host_buffer_mapped;
    }
    if (strcmp(name, "ggml_backend_get_features") == 0) {
        return (void *)ggml_backend_cuda_get_features;
    }
    if (strcmp(name, "ggml_backend_dev_get_extra_bufts") == 0) {
        return (void *)ggml_backend_cuda_device_get_extra_bufts;
    }
    if (strcmp(name, "ggml_cuda_expert_cold_register_v1") == 0) {
        return (void *)ggml_cuda_expert_cold_register_v1;
    }
    if (strcmp(name, "ggml_cuda_expert_cold_available_v1") == 0) {
        return (void *)ggml_cuda_expert_cold_available_v1;
    }
    if (strcmp(name, "ggml_cuda_h200_moe_register_v2") == 0) {
        return (void *)ggml_cuda_h200_moe_register_v2;
    }
    if (strcmp(name, "ggml_cuda_h200_moe_available_v2") == 0) {
        return (void *)ggml_cuda_h200_moe_available_v2;
    }

#if defined(GGML_CUDA_RESIDENT_GRAPHS)
    if (strcmp(name, "ggml_backend_cuda_resident_graphs_freeze") == 0) {
        return (void *)ggml_backend_cuda_resident_graphs_freeze;
    }
#endif
    return nullptr;
}

static const ggml_backend_reg_i ggml_backend_cuda_reg_interface = {
    /* .get_name          = */ ggml_backend_cuda_reg_get_name,
    /* .get_device_count  = */ ggml_backend_cuda_reg_get_device_count,
    /* .get_device        = */ ggml_backend_cuda_reg_get_device,
    /* .get_proc_address  = */ ggml_backend_cuda_reg_get_proc_address,
};

// backend registry
ggml_backend_reg_t ggml_backend_cuda_reg() {
    static ggml_backend_reg reg;
    static bool initialized = false;

    {
        static std::mutex mutex;
        std::lock_guard<std::mutex> lock(mutex);
        if (!initialized) {
            ggml_backend_cuda_reg_context * ctx = new ggml_backend_cuda_reg_context;
            const int min_batch_size = getenv("GGML_OP_OFFLOAD_MIN_BATCH") ? atoi(getenv("GGML_OP_OFFLOAD_MIN_BATCH")) : 32;

            const ggml_cuda_device_info & info = ggml_cuda_info();
            const bool virtual_devices = info.device_count > info.physical_device_count;

            for (int i = 0; i < info.device_count; i++) {
                const int physical_id = info.devices[i].physical_device;

                ggml_backend_cuda_device_context * dev_ctx = new ggml_backend_cuda_device_context;
                dev_ctx->device = i;
                dev_ctx->name = GGML_CUDA_NAME + std::to_string(i);
                dev_ctx->description = ggml_cuda_device_description(i);

                char pci_bus_id[32] = {};
                CUDA_CHECK(cudaDeviceGetPCIBusId(pci_bus_id, sizeof(pci_bus_id), physical_id));
                dev_ctx->pci_bus_id = pci_bus_id;
                if (virtual_devices) {
                    // make the pci bus id unique for virtual devices
                    dev_ctx->pci_bus_id += "-v" + std::to_string(i);
                }
                for (char & c : dev_ctx->pci_bus_id) {
                    c = std::tolower(c);
                }
                dev_ctx->op_offload_min_batch_size = min_batch_size;

                ggml_backend_dev_t dev = new ggml_backend_device {
                    /* .iface   = */ ggml_backend_cuda_device_interface,
                    /* .reg     = */ &reg,
                    /* .context = */ dev_ctx
                };
                ctx->devices.push_back(dev);
            }

            reg = ggml_backend_reg {
                /* .api_version = */ GGML_BACKEND_API_VERSION,
                /* .iface       = */ ggml_backend_cuda_reg_interface,
                /* .context     = */ ctx
            };
        }

        initialized = true;
    }

    return &reg;
}

ggml_backend_t ggml_backend_cuda_init(int device) {
    if (device < 0 || device >= ggml_backend_cuda_get_device_count()) {
        GGML_LOG_ERROR("%s: invalid device %d\n", __func__, device);
        return nullptr;
    }

    ggml_backend_cuda_context * ctx = new ggml_backend_cuda_context(device);
    if (ctx == nullptr) {
        GGML_LOG_ERROR("%s: failed to allocate context\n", __func__);
        return nullptr;
    }

    ggml_backend_t cuda_backend = new ggml_backend {
        /* .guid    = */ ggml_backend_cuda_guid(),
        /* .iface   = */ ggml_backend_cuda_interface,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), device),
        /* .context = */ ctx,
    };

    return cuda_backend;
}

GGML_BACKEND_DL_IMPL(ggml_backend_cuda_reg)
