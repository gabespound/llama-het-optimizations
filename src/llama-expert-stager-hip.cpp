// llama-expert-stager-hip.cpp
// HIP async staging backend for gfx906/Furnace and other HIP devices.
//
// Design:
// - Uses ggml CUDA/HIP backend APIs (via ggml-cuda.h) for compatibility.
// - HIP calls map through vendors/hip.h (cudaMemcpyAsync -> hipMemcpyAsync).
// - No Furnace kernel rewrites; staging operates at buffer level only.
// - Persistent per-device staging allocations (double-buffered).
// - Pinned host buffers via cudaHostAlloc (mapped to hipHostAlloc).
// - Dedicated transfer stream separate from compute.
// - Events for readiness signaling.
// - NO cudaDeviceSynchronize / hipDeviceSynchronize in normal path.
// - Goal: transfer(next) || compute(current).

#ifdef GGML_CUDA

#include "llama-expert-stager.h"

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

#include "ggml-cuda.h"

#define HIP_CHECK(call)                                                     \
    do {                                                                    \
        cudaError_t err = (call);                                           \
        if (err != cudaSuccess) {                                           \
            fprintf(stderr, "HIP error at %s:%d: %s\n",                     \
                    __FILE__, __LINE__, cudaGetErrorString(err));           \
            abort();                                                        \
        }                                                                   \
    } while (0)

// Internal state for a single slot in the HIP stager.
struct hip_stager_slot {
    void * host_ptr;           // pinned host buffer (hipHostAlloc)
    void * device_ptr;         // device-local buffer (hipMalloc)
    cudaEvent_t ready_event;   // signaled when transfer completes
    bool in_use;               // true if slot is currently acquired
    bool transfer_pending;     // true if an async transfer is in flight
};

// HIP-specific stager implementation.
struct llama_expert_stager {
    int device_index;
    size_t max_slot_bytes;
    int max_slots;

    // Transfer stream: dedicated, non-blocking, separate from compute streams.
    cudaStream_t transfer_stream;

    // Double-buffered slots.
    std::vector<hip_stager_slot> slots;

    // Mutex for slot acquisition/release (lightweight, only for bookkeeping).
    std::mutex mtx;

    // Backend type identifier.
    const char * backend_type;
};

// Helper: set HIP device.
static void hip_stager_set_device(int device) {
    HIP_CHECK(cudaSetDevice(device));
}

// Helper: free a single slot's resources.
static void hip_stager_slot_destroy(hip_stager_slot & slot) {
    if (slot.device_ptr) {
        HIP_CHECK(cudaFree(slot.device_ptr));
        slot.device_ptr = nullptr;
    }
    if (slot.host_ptr) {
        HIP_CHECK(cudaFreeHost(slot.host_ptr));
        slot.host_ptr = nullptr;
    }
    if (slot.ready_event) {
        HIP_CHECK(cudaEventDestroy(slot.ready_event));
        slot.ready_event = nullptr;
    }
    slot.in_use = false;
    slot.transfer_pending = false;
}

// Helper: create a single slot's resources.
static void hip_stager_slot_create(hip_stager_slot & slot, int device, size_t bytes) {
    hip_stager_set_device(device);

    // Allocate pinned host buffer for fast async transfers.
    HIP_CHECK(cudaHostAlloc(&slot.host_ptr, bytes, cudaHostAllocDefault));

    // Allocate device-local buffer.
    HIP_CHECK(cudaMalloc(&slot.device_ptr, bytes));

    // Create event for transfer completion signaling.
    HIP_CHECK(cudaEventCreateWithFlags(&slot.ready_event, cudaEventDisableTiming));

    slot.in_use = false;
    slot.transfer_pending = false;
}

// llama_expert_stager_create implementation for HIP.
llama_expert_stager * llama_expert_stager_create_hip(
    int device_index,
    size_t max_slot_bytes,
    int max_slots)
{
    // Ensure at least 2 slots for double-buffering.
    if (max_slots < 2) {
        max_slots = 2;
    }

    hip_stager_set_device(device_index);

    auto * stager = new llama_expert_stager();
    stager->device_index = device_index;
    stager->max_slot_bytes = max_slot_bytes;
    stager->max_slots = max_slots;
    stager->backend_type = "hip";

    // Create dedicated transfer stream.
    HIP_CHECK(cudaStreamCreateWithFlags(&stager->transfer_stream, cudaStreamNonBlocking));

    // Allocate slots.
    stager->slots.resize(max_slots);
    for (int i = 0; i < max_slots; i++) {
        hip_stager_slot_create(stager->slots[i], device_index, max_slot_bytes);
    }

    return stager;
}

// llama_expert_stager_free implementation.
void llama_expert_stager_free(llama_expert_stager * stager) {
    if (!stager) return;

    hip_stager_set_device(stager->device_index);

    // Destroy all slots.
    for (auto & slot : stager->slots) {
        hip_stager_slot_destroy(slot);
    }

    // Destroy transfer stream.
    if (stager->transfer_stream) {
        HIP_CHECK(cudaStreamDestroy(stager->transfer_stream));
        stager->transfer_stream = nullptr;
    }

    delete stager;
}

// llama_expert_stager_acquire_slot implementation.
llama_expert_stager_slot_id llama_expert_stager_acquire_slot(llama_expert_stager * stager) {
    if (!stager) return -1;

    std::lock_guard<std::mutex> lock(stager->mtx);

    for (int i = 0; i < stager->max_slots; i++) {
        if (!stager->slots[i].in_use && !stager->slots[i].transfer_pending) {
            stager->slots[i].in_use = true;
            return static_cast<llama_expert_stager_slot_id>(i);
        }
    }

    return -1;
}

// llama_expert_stager_release_slot implementation.
void llama_expert_stager_release_slot(llama_expert_stager * stager, llama_expert_stager_slot_id slot_id) {
    if (!stager) return;
    if (slot_id < 0 || slot_id >= stager->max_slots) return;

    std::lock_guard<std::mutex> lock(stager->mtx);

    hip_stager_slot & slot = stager->slots[slot_id];
    slot.in_use = false;
    slot.transfer_pending = false;
}

// llama_expert_stager_get_host_ptr implementation.
void * llama_expert_stager_get_host_ptr(llama_expert_stager * stager, llama_expert_stager_slot_id slot_id) {
    if (!stager) return nullptr;
    if (slot_id < 0 || slot_id >= stager->max_slots) return nullptr;
    return stager->slots[slot_id].host_ptr;
}

// llama_expert_stager_get_device_ptr implementation.
void * llama_expert_stager_get_device_ptr(llama_expert_stager * stager, llama_expert_stager_slot_id slot_id) {
    if (!stager) return nullptr;
    if (slot_id < 0 || slot_id >= stager->max_slots) return nullptr;
    return stager->slots[slot_id].device_ptr;
}

// llama_expert_stager_submit_transfer implementation.
int llama_expert_stager_submit_transfer(
    llama_expert_stager * stager,
    llama_expert_stager_slot_id slot_id,
    size_t slot_bytes,
    llama_expert_stager_done_cb done_cb,
    void * user_data)
{
    if (!stager) return -1;
    if (slot_id < 0 || slot_id >= stager->max_slots) return -1;
    if (slot_bytes > stager->max_slot_bytes) return -1;

    hip_stager_slot & slot = stager->slots[slot_id];

    // Async copy from pinned host to device.
    HIP_CHECK(cudaMemcpyAsync(
        slot.device_ptr,
        slot.host_ptr,
        slot_bytes,
        cudaMemcpyHostToDevice,
        stager->transfer_stream));

    // Record completion event AFTER the copy.
    HIP_CHECK(cudaEventRecord(slot.ready_event, stager->transfer_stream));

    slot.transfer_pending = true;

    (void)done_cb;
    (void)user_data;

    return 0;
}

// llama_expert_stager_submit_transfer_spans implementation.
int llama_expert_stager_submit_transfer_spans(
    llama_expert_stager * stager,
    llama_expert_stager_slot_id slot_id,
    const llama_expert_stager_span * spans,
    int n_spans,
    llama_expert_stager_done_cb done_cb,
    void * user_data)
{
    if (!stager) return -1;
    if (slot_id < 0 || slot_id >= stager->max_slots) return -1;

    hip_stager_slot & slot = stager->slots[slot_id];

    // Async copy each span to its offset within the slot.
    for (int i = 0; i < n_spans; i++) {
        const auto & span = spans[i];
        if (span.size == 0) continue;

        HIP_CHECK(cudaMemcpyAsync(
            (char *) slot.device_ptr + span.offset,
            span.host_ptr,
            span.size,
            cudaMemcpyHostToDevice,
            stager->transfer_stream));
    }

    // Record completion event AFTER all copies.
    HIP_CHECK(cudaEventRecord(slot.ready_event, stager->transfer_stream));

    slot.transfer_pending = true;

    (void)done_cb;
    (void)user_data;

    return 0;
}

// llama_expert_stager_get_event implementation.
void * llama_expert_stager_get_event(llama_expert_stager * stager, llama_expert_stager_slot_id slot_id) {
    if (!stager) return nullptr;
    if (slot_id < 0 || slot_id >= stager->max_slots) return nullptr;
    return (void *) stager->slots[slot_id].ready_event;
}

// llama_expert_stager_wait_event implementation.
int llama_expert_stager_wait_event(void * backend, llama_expert_stager * stager, llama_expert_stager_slot_id slot_id) {
    if (!stager || !backend) return -1;
    if (slot_id < 0 || slot_id >= stager->max_slots) return -1;

    hip_stager_slot & slot = stager->slots[slot_id];
    cudaEvent_t event = slot.ready_event;

    hip_stager_set_device(stager->device_index);

    // Wait on the default stream; compute backend will handle stream sync.
    HIP_CHECK(cudaStreamWaitEvent(nullptr, event, 0));

    return 0;
}

// llama_expert_stager_flush implementation.
void llama_expert_stager_flush(llama_expert_stager * stager) {
    if (!stager) return;
    // Non-blocking flush: transfers already enqueued on the transfer stream.
    (void)stager->transfer_stream;
}

// llama_expert_stager_get_backend_type implementation.
const char * llama_expert_stager_get_backend_type(llama_expert_stager * stager) {
    if (!stager) return nullptr;
    return stager->backend_type;
}

// llama_expert_stager_get_device_index implementation.
int llama_expert_stager_get_device_index(llama_expert_stager * stager) {
    if (!stager) return -1;
    return stager->device_index;
}

// llama_expert_stager_get_max_slot_bytes implementation.
size_t llama_expert_stager_get_max_slot_bytes(llama_expert_stager * stager) {
    if (!stager) return 0;
    return stager->max_slot_bytes;
}

// llama_expert_stager_get_max_slots implementation.
int llama_expert_stager_get_max_slots(llama_expert_stager * stager) {
    if (!stager) return 0;
    return stager->max_slots;
}

#endif // GGML_CUDA

// Fallback when GGML_CUDA is not enabled.
#ifndef GGML_CUDA
#include "llama-expert-stager.h"
extern "C" {
llama_expert_stager * llama_expert_stager_create_hip(
    int device_index, size_t max_slot_bytes, int max_slots) {
    (void)device_index; (void)max_slot_bytes; (void)max_slots;
    return nullptr;
}
}
#endif
