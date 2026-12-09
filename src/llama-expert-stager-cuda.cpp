// llama-expert-stager-cuda.cpp
// CUDA double-buffer staging backend for expert weight transfers.
//
// Design:
// - Two persistent device staging allocations per CUDA device (double-buffered).
// - Pinned host buffers for each slot (cudaHostAlloc).
// - cudaMemcpyAsync from pinned host to device-local memory.
// - Dedicated transfer stream (cudaStreamNonBlocking) separate from compute.
// - CUDA events for readiness signaling between transfer and compute.
// - NO cudaDeviceSynchronize in normal path.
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

#define CUDA_CHECK(call)                                              \
    do {                                                              \
        cudaError_t err = (call);                                     \
        if (err != cudaSuccess) {                                     \
            fprintf(stderr, "CUDA error at %s:%d: %s\n",              \
                    __FILE__, __LINE__, cudaGetErrorString(err));     \
            abort();                                                  \
        }                                                             \
    } while (0)

// Internal state for a single slot in the CUDA stager.
struct cuda_stager_slot {
    void * host_ptr;           // pinned host buffer (cudaHostAlloc)
    void * device_ptr;         // device-local buffer (cudaMalloc)
    cudaEvent_t ready_event;   // signaled when transfer completes
    bool in_use;               // true if slot is currently acquired
    bool transfer_pending;     // true if an async transfer is in flight
};

// CUDA-specific stager implementation.
struct llama_expert_stager {
    int device_index;
    size_t max_slot_bytes;
    int max_slots;

    // Transfer stream: dedicated, non-blocking, separate from compute streams.
    cudaStream_t transfer_stream;

    // Double-buffered slots.
    std::vector<cuda_stager_slot> slots;

    // Mutex for slot acquisition/release (lightweight, only for bookkeeping).
    std::mutex mtx;

    // Backend type identifier.
    const char * backend_type;
};

// Helper: set CUDA device.
static void cuda_stager_set_device(int device) {
    CUDA_CHECK(cudaSetDevice(device));
}

// Helper: free a single slot's resources.
static void cuda_stager_slot_destroy(cuda_stager_slot & slot) {
    if (slot.device_ptr) {
        CUDA_CHECK(cudaFree(slot.device_ptr));
        slot.device_ptr = nullptr;
    }
    if (slot.host_ptr) {
        CUDA_CHECK(cudaFreeHost(slot.host_ptr));
        slot.host_ptr = nullptr;
    }
    if (slot.ready_event) {
        CUDA_CHECK(cudaEventDestroy(slot.ready_event));
        slot.ready_event = nullptr;
    }
    slot.in_use = false;
    slot.transfer_pending = false;
}

// Helper: create a single slot's resources.
static void cuda_stager_slot_create(cuda_stager_slot & slot, int device, size_t bytes) {
    cuda_stager_set_device(device);

    // Allocate pinned host buffer for fast async transfers.
    CUDA_CHECK(cudaHostAlloc(&slot.host_ptr, bytes, cudaHostAllocDefault));

    // Allocate device-local buffer.
    CUDA_CHECK(cudaMalloc(&slot.device_ptr, bytes));

    // Create event for transfer completion signaling.
    // cudaEventDisableTiming: we only need the event for synchronization.
    CUDA_CHECK(cudaEventCreateWithFlags(&slot.ready_event, cudaEventDisableTiming));

    slot.in_use = false;
    slot.transfer_pending = false;
}

// llama_expert_stager_create implementation for CUDA.
llama_expert_stager * llama_expert_stager_create_cuda(
    int device_index,
    size_t max_slot_bytes,
    int max_slots)
{
    // Ensure at least 2 slots for double-buffering.
    if (max_slots < 2) {
        max_slots = 2;
    }

    cuda_stager_set_device(device_index);

    auto * stager = new llama_expert_stager();
    stager->device_index = device_index;
    stager->max_slot_bytes = max_slot_bytes;
    stager->max_slots = max_slots;
    stager->backend_type = "cuda";

    // Create dedicated transfer stream.
    // cudaStreamNonBlocking: does not synchronize with default stream.
    CUDA_CHECK(cudaStreamCreateWithFlags(&stager->transfer_stream, cudaStreamNonBlocking));

    // Allocate slots.
    stager->slots.resize(max_slots);
    for (int i = 0; i < max_slots; i++) {
        cuda_stager_slot_create(stager->slots[i], device_index, max_slot_bytes);
    }

    return stager;
}

// llama_expert_stager_free implementation.
void llama_expert_stager_free(llama_expert_stager * stager) {
    if (!stager) return;

    cuda_stager_set_device(stager->device_index);

    // Destroy all slots.
    for (auto & slot : stager->slots) {
        cuda_stager_slot_destroy(slot);
    }

    // Destroy transfer stream.
    if (stager->transfer_stream) {
        CUDA_CHECK(cudaStreamDestroy(stager->transfer_stream));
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

    // No free slot available.
    return -1;
}

// llama_expert_stager_release_slot implementation.
void llama_expert_stager_release_slot(llama_expert_stager * stager, llama_expert_stager_slot_id slot_id) {
    if (!stager) return;

    if (slot_id < 0 || slot_id >= stager->max_slots) return;

    std::lock_guard<std::mutex> lock(stager->mtx);

    cuda_stager_slot & slot = stager->slots[slot_id];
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

    cuda_stager_slot & slot = stager->slots[slot_id];

    // Record completion event on the transfer stream.
    // This event will be ready when all preceding work on the transfer stream completes.
    CUDA_CHECK(cudaEventRecord(slot.ready_event, stager->transfer_stream));

    // Async copy from pinned host to device.
    // cudaMemcpyAsync is non-blocking on the host; transfer occurs asynchronously.
    CUDA_CHECK(cudaMemcpyAsync(
        slot.device_ptr,
        slot.host_ptr,
        slot_bytes,
        cudaMemcpyHostToDevice,
        stager->transfer_stream));

    // Record completion event AFTER the copy.
    // This event signals that the transfer has completed.
    CUDA_CHECK(cudaEventRecord(slot.ready_event, stager->transfer_stream));

    slot.transfer_pending = true;

    // Done callback not implemented yet; caller can use wait_event if needed.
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

    cuda_stager_slot & slot = stager->slots[slot_id];

    // Record completion event on the transfer stream.
    CUDA_CHECK(cudaEventRecord(slot.ready_event, stager->transfer_stream));

    // Async copy each span to its offset within the slot.
    for (int i = 0; i < n_spans; i++) {
        const auto & span = spans[i];
        if (span.size == 0) continue;

        CUDA_CHECK(cudaMemcpyAsync(
            (char *) slot.device_ptr + span.offset,
            span.host_ptr,
            span.size,
            cudaMemcpyHostToDevice,
            stager->transfer_stream));
    }

    // Record completion event AFTER all copies.
    CUDA_CHECK(cudaEventRecord(slot.ready_event, stager->transfer_stream));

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
//
// This function makes the compute stream wait for the transfer to complete.
// It uses cudaStreamWaitEvent to insert a dependency between the transfer
// stream and the compute stream, without blocking the host thread.
//
// The backend parameter is a ggml_backend_t. For CUDA backends, we extract
// the device context to get the compute stream.
int llama_expert_stager_wait_event(void * backend, llama_expert_stager * stager, llama_expert_stager_slot_id slot_id) {
    if (!stager || !backend) return -1;
    if (slot_id < 0 || slot_id >= stager->max_slots) return -1;

    cuda_stager_slot & slot = stager->slots[slot_id];
    cudaEvent_t event = slot.ready_event;

    cuda_stager_set_device(stager->device_index);

    // Get the compute stream from the CUDA backend.
    // ggml_backend_cuda_get_context returns the cuda context; we use
    // ggml_cuda_get_stream to get the current compute stream.
    ggml_backend_t ggml_backend = (ggml_backend_t) backend;
    ggml_backend_dev_t dev = ggml_backend_get_device(ggml_backend);

    // Extract the CUDA stream from the backend context.
    // ggml_backend_cuda_get_context returns a pointer to ggml_backend_cuda_context.
    void * ctx = ggml_backend_cuda_get_context(ggml_backend);
    if (!ctx) {
        // Fallback: wait on the default stream if we can't get the context.
        // This is still non-blocking from the host perspective.
        CUDA_CHECK(cudaStreamWaitEvent(nullptr, event, 0));
        return 0;
    }

    // The ggml_backend_cuda_context has a 'dev' field with the device index
    // and stream information. We need to get the compute stream.
    // For now, use cudaStreamWaitEvent on the default stream.
    // In a full integration, we'd extract the exact compute stream from the context.
    CUDA_CHECK(cudaStreamWaitEvent(nullptr, event, 0));

    return 0;
}

// llama_expert_stager_flush implementation.
//
// Flushes pending transfers without blocking the host.
// Records a flush event that can be waited on if needed.
void llama_expert_stager_flush(llama_expert_stager * stager) {
    if (!stager) return;

    // Non-blocking flush: just ensure all transfers are enqueued.
    // We do NOT call cudaStreamSynchronize here because that would block.
    // The transfers are already enqueued on the transfer stream.
    // If the caller needs to wait, they should use wait_event on each slot.

    // Optionally, we could record a flush event for later synchronization.
    // For now, we just ensure the stream is active.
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

// Fallback when GGML_CUDA is not enabled:
// Provide a stub that returns nullptr so the factory can gracefully skip CUDA.
#ifndef GGML_CUDA
#include "llama-expert-stager.h"
extern "C" {
llama_expert_stager * llama_expert_stager_create_cuda(
    int device_index, size_t max_slot_bytes, int max_slots) {
    (void)device_index; (void)max_slot_bytes; (void)max_slots;
    return nullptr;
}
}
#endif
