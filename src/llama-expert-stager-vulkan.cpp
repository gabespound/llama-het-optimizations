// llama-expert-stager-vulkan.cpp
// Vulkan double-buffer staging backend for expert weight transfers.
//
// Design:
// - Uses ggml-vulkan public API only (no internal handle extraction).
// - Persistent per-device host-visible staging buffers (ggml_backend_vk_host_buffer_type).
// - Device-local destination buffers (ggml_backend_vk_buffer_type).
// - Transfers via ggml_backend_tensor_copy (async on Vulkan).
// - NO create/destroy buffers per expert miss.
// - NO deviceWaitIdle per transfer.
// - Double-buffered: two persistent staging slots per device.

#include "llama-expert-stager.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-vulkan.h"

// Internal state for a single slot in the Vulkan stager.
struct vk_stager_slot {
    ggml_backend_buffer_t host_buf;    // host-visible pinned buffer
    ggml_backend_buffer_t device_buf;  // device-local buffer
    ggml_tensor * host_tensor;         // tensor view of host buffer
    ggml_tensor * device_tensor;       // tensor view of device buffer
    ggml_context * meta_ctx;           // metadata context for tensors

    bool in_use;                       // true if slot is currently acquired
    bool transfer_pending;             // true if an async transfer is in flight
};

// Vulkan-specific stager implementation using ggml-backend API.
struct llama_expert_stager {
    int device_index;
    size_t max_slot_bytes;
    int max_slots;

    ggml_backend_t vk_backend;         // Vulkan backend instance
    ggml_context * meta_ctx;           // metadata context for all slot tensors

    // Double-buffered slots.
    std::vector<vk_stager_slot> slots;

    // Mutex for slot acquisition/release.
    std::mutex mtx;

    // Backend type identifier.
    const char * backend_type;
};

// Helper: free a single slot's resources.
static void vk_stager_slot_destroy(vk_stager_slot & slot) {
    if (slot.meta_ctx) {
        ggml_free(slot.meta_ctx);
        slot.meta_ctx = nullptr;
    }
    if (slot.host_buf) {
        ggml_backend_buffer_free(slot.host_buf);
        slot.host_buf = nullptr;
    }
    if (slot.device_buf) {
        ggml_backend_buffer_free(slot.device_buf);
        slot.device_buf = nullptr;
    }
    slot.host_tensor = nullptr;
    slot.device_tensor = nullptr;
    slot.in_use = false;
    slot.transfer_pending = false;
}

// Helper: create a single slot's resources.
static bool vk_stager_slot_create(vk_stager_slot & slot,
    ggml_backend_t vk_backend, size_t bytes)
{
    if (bytes == 0) return false;

    // Create metadata context for tensors.
    struct ggml_init_params meta_params = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 2 + 4096,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    slot.meta_ctx = ggml_init(meta_params);
    if (!slot.meta_ctx) {
        return false;
    }

    // Allocate host-visible pinned buffer via Vulkan host buffer type.
    ggml_backend_buffer_type_t host_buft = ggml_backend_vk_host_buffer_type();
    if (!host_buft) {
        ggml_free(slot.meta_ctx);
        slot.meta_ctx = nullptr;
        return false;
    }
    slot.host_buf = ggml_backend_buft_alloc_buffer(host_buft, bytes);
    if (!slot.host_buf) {
        ggml_free(slot.meta_ctx);
        slot.meta_ctx = nullptr;
        return false;
    }

    // Allocate device-local buffer.
    ggml_backend_buffer_type_t device_buft = ggml_backend_vk_buffer_type(0);
    if (!device_buft) {
        vk_stager_slot_destroy(slot);
        return false;
    }
    slot.device_buf = ggml_backend_buft_alloc_buffer(device_buft, bytes);
    if (!slot.device_buf) {
        vk_stager_slot_destroy(slot);
        return false;
    }

    // Create tensor views for the buffers (1D, f16 elements for transfer).
    // We use f16 as the element type; actual expert data is copied as raw bytes.
    // Each f16 element is 2 bytes.
    int64_t n_elements = bytes / 2;
    if (n_elements == 0) {
        vk_stager_slot_destroy(slot);
        return false;
    }
    slot.host_tensor = ggml_new_tensor_1d(slot.meta_ctx, GGML_TYPE_F16, n_elements);
    slot.device_tensor = ggml_new_tensor_1d(slot.meta_ctx, GGML_TYPE_F16, n_elements);

    // Allocate tensors in their respective buffers.
    ggml_backend_tensor_alloc(slot.host_buf, slot.host_tensor, nullptr);
    ggml_backend_tensor_alloc(slot.device_buf, slot.device_tensor, nullptr);

    slot.in_use = false;
    slot.transfer_pending = false;
    return true;
}

extern "C" {

// llama_expert_stager_create implementation for Vulkan.
llama_expert_stager * llama_expert_stager_create_vulkan_public(
    int device_index,
    size_t max_slot_bytes,
    int max_slots)
{
    // Ensure at least 2 slots for double-buffering.
    if (max_slots < 2) {
        max_slots = 2;
    }

    // Get Vulkan device count and validate device_index.
    int vk_device_count = ggml_backend_vk_get_device_count();
    if (device_index < 0 || device_index >= vk_device_count) {
        return nullptr;
    }

    // Initialize Vulkan backend.
    ggml_backend_t vk_backend = ggml_backend_vk_init(device_index);
    if (!vk_backend) {
        fprintf(stderr, "Vulkan stager: failed to init Vulkan backend for device %d\n", device_index);
        return nullptr;
    }

    auto * stager = new llama_expert_stager();
    stager->device_index = device_index;
    stager->max_slot_bytes = max_slot_bytes;
    stager->max_slots = max_slots;
    stager->vk_backend = vk_backend;
    stager->backend_type = "vulkan";

    // Allocate slots.
    stager->slots.resize(max_slots);
    for (int i = 0; i < max_slots; i++) {
        if (!vk_stager_slot_create(stager->slots[i], vk_backend, max_slot_bytes)) {
            fprintf(stderr, "Vulkan stager: failed to create slot %d\n", i);
            // Clean up previously created slots.
            for (int j = 0; j < i; j++) {
                vk_stager_slot_destroy(stager->slots[j]);
            }
            ggml_backend_free(vk_backend);
            delete stager;
            return nullptr;
        }
    }

    return stager;
}

// llama_expert_stager_free implementation (Vulkan).
void llama_expert_stager_free(llama_expert_stager * stager) {
    if (!stager) return;

    // Destroy all slots.
    for (auto & slot : stager->slots) {
        vk_stager_slot_destroy(slot);
    }

    // Free Vulkan backend.
    if (stager->vk_backend) {
        ggml_backend_free(stager->vk_backend);
        stager->vk_backend = nullptr;
    }

    delete stager;
}

// llama_expert_stager_acquire_slot implementation (Vulkan).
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

// llama_expert_stager_release_slot implementation (Vulkan).
void llama_expert_stager_release_slot(llama_expert_stager * stager, llama_expert_stager_slot_id slot_id) {
    if (!stager) return;
    if (slot_id < 0 || slot_id >= stager->max_slots) return;

    std::lock_guard<std::mutex> lock(stager->mtx);

    vk_stager_slot & slot = stager->slots[slot_id];
    slot.in_use = false;
    slot.transfer_pending = false;
}

// llama_expert_stager_get_host_ptr implementation (Vulkan).
void * llama_expert_stager_get_host_ptr(llama_expert_stager * stager, llama_expert_stager_slot_id slot_id) {
    if (!stager) return nullptr;
    if (slot_id < 0 || slot_id >= stager->max_slots) return nullptr;
    vk_stager_slot & slot = stager->slots[slot_id];
    if (!slot.host_buf) return nullptr;
    return ggml_backend_buffer_get_base(slot.host_buf);
}

// llama_expert_stager_get_device_ptr implementation (Vulkan).
// Returns the base pointer of the device buffer (for backend integration).
void * llama_expert_stager_get_device_ptr(llama_expert_stager * stager, llama_expert_stager_slot_id slot_id) {
    if (!stager) return nullptr;
    if (slot_id < 0 || slot_id >= stager->max_slots) return nullptr;
    vk_stager_slot & slot = stager->slots[slot_id];
    if (!slot.device_buf) return nullptr;
    return ggml_backend_buffer_get_base(slot.device_buf);
}

// llama_expert_stager_submit_transfer implementation (Vulkan).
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
    if (!stager->vk_backend) return -1;

    vk_stager_slot & slot = stager->slots[slot_id];
    if (!slot.host_tensor || !slot.device_tensor) return -1;

    // ggml_backend_tensor_copy performs async transfer on Vulkan backend.
    // It uses the backend's internal command buffer infrastructure.
    ggml_backend_tensor_copy(slot.host_tensor, slot.device_tensor);

    // Vulkan backend's tensor_copy is async; we mark the slot as pending.
    // The backend manages its own fences/synchronization internally.
    slot.transfer_pending = true;

    (void)slot_bytes;
    (void)done_cb;
    (void)user_data;

    return 0;
}

// llama_expert_stager_submit_transfer_spans implementation (Vulkan).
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

    vk_stager_slot & slot = stager->slots[slot_id];
    if (!slot.host_buf) return -1;

    // Copy spans into the host-visible staging buffer (synchronous, on host).
    void * host_base = ggml_backend_buffer_get_base(slot.host_buf);
    if (!host_base) return -1;

    for (int i = 0; i < n_spans; i++) {
        const auto & span = spans[i];
        if (span.size == 0) continue;
        memcpy((char *) host_base + span.offset, span.host_ptr, span.size);
    }

    // Now perform the async transfer to device.
    return llama_expert_stager_submit_transfer(stager, slot_id, stager->max_slot_bytes, done_cb, user_data);
}

// llama_expert_stager_get_event implementation (Vulkan).
// Returns nullptr since we rely on ggml-backend internal synchronization.
void * llama_expert_stager_get_event(llama_expert_stager * stager, llama_expert_stager_slot_id slot_id) {
    (void)stager; (void)slot_id;
    return nullptr;
}

// llama_expert_stager_wait_event implementation (Vulkan).
//
// Synchronizes the Vulkan backend to ensure transfers are complete.
// Uses ggml_backend_synchronize for correctness.
int llama_expert_stager_wait_event(void * backend, llama_expert_stager * stager, llama_expert_stager_slot_id slot_id) {
    if (!stager || !stager->vk_backend) return -1;
    (void)backend;
    (void)slot_id;

    // Synchronize the Vulkan backend to ensure all pending transfers complete.
    ggml_backend_synchronize(stager->vk_backend);

    return 0;
}

// llama_expert_stager_flush implementation (Vulkan).
//
// Flushes pending transfers by synchronizing the Vulkan backend.
void llama_expert_stager_flush(llama_expert_stager * stager) {
    if (!stager || !stager->vk_backend) return;

    ggml_backend_synchronize(stager->vk_backend);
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

} // extern "C"
