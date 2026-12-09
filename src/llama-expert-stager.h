#pragma once

#include <cstddef>
#include <cstdint>

struct ggml_tensor;

#ifdef __cplusplus
extern "C" {
#endif

// Backend-neutral asynchronous expert-weight transport.
//
// Ownership contract:
//   * llama_expert_stager owns pinned-host staging memory, the transfer backend,
//     device events, and transfer completion tracking.
//   * llama-expert-tier owns residency. A completed DMA does NOT make an expert
//     resident; only expert-tier may publish LUT/mask/slot metadata after poll()
//     reports completion.
//
// The production path copies directly into the real destination tensors
// (w_hot slot offsets). Legacy scratch-buffer APIs are retained for existing
// tests/grouping code but are not used for hot-store promotion.

struct llama_expert_stager;
typedef int32_t llama_expert_stager_slot_id;

// Legacy span for scratch-buffer transport.
struct llama_expert_stager_span {
    const void * host_ptr;
    size_t       offset;
    size_t       size;
};

// One destination-bound copy within a promotion transaction.
// src_offset is relative to the acquired slot's pinned host buffer.
// dst_offset is relative to dst tensor byte 0.
struct llama_expert_stager_copy {
    struct ggml_tensor * dst;
    size_t src_offset;
    size_t dst_offset;
    size_t size;
};

typedef void (*llama_expert_stager_done_cb)(void * user_data);

llama_expert_stager * llama_expert_stager_create(
    const char * backend_type,
    int          device_index,
    size_t       max_slot_bytes,
    int          max_slots);

llama_expert_stager * llama_expert_stager_create_from_device(
    void * ggml_backend_dev,
    size_t max_slot_bytes,
    int max_slots);

void llama_expert_stager_free(llama_expert_stager * stager);

llama_expert_stager_slot_id llama_expert_stager_acquire_slot(llama_expert_stager * stager);
void llama_expert_stager_release_slot(llama_expert_stager * stager, llama_expert_stager_slot_id slot_id);
void * llama_expert_stager_get_host_ptr(llama_expert_stager * stager, llama_expert_stager_slot_id slot_id);

// Production destination-bound API. All copies are validated before any H2D
// command is queued. On success one completion event is recorded after the
// final copy. The function returns immediately.
int llama_expert_stager_submit_copies(
    llama_expert_stager * stager,
    llama_expert_stager_slot_id slot_id,
    const llama_expert_stager_copy * copies,
    size_t n_copies);

// Nonblocking completion query for a submitted transaction:
//   1 = complete, destination bytes are safe to publish
//   0 = still in flight
//  -1 = invalid slot/state
// The stager uses a nonblocking backend event query; only after query reports
// complete does it perform the backend's immediate event cleanup/synchronize.
int llama_expert_stager_poll(llama_expert_stager * stager, llama_expert_stager_slot_id slot_id);

// Blocking wait used only for shutdown/tests. Returns 0 on completion, -1 on
// invalid state.
int llama_expert_stager_wait_slot(llama_expert_stager * stager, llama_expert_stager_slot_id slot_id);

// Legacy scratch-buffer API retained for compatibility with stager-group/tests.
// Scratch device memory is allocated lazily so production promotion does not
// burn VRAM on detached buffers.
void * llama_expert_stager_get_device_ptr(llama_expert_stager * stager, llama_expert_stager_slot_id slot_id);
int llama_expert_stager_submit_transfer(
    llama_expert_stager * stager,
    llama_expert_stager_slot_id slot_id,
    size_t slot_bytes,
    llama_expert_stager_done_cb done_cb,
    void * user_data);
int llama_expert_stager_submit_transfer_spans(
    llama_expert_stager * stager,
    llama_expert_stager_slot_id slot_id,
    const llama_expert_stager_span * spans,
    int n_spans,
    llama_expert_stager_done_cb done_cb,
    void * user_data);
void * llama_expert_stager_get_event(llama_expert_stager * stager, llama_expert_stager_slot_id slot_id);
int llama_expert_stager_wait_event(void * backend, llama_expert_stager * stager, llama_expert_stager_slot_id slot_id);
void llama_expert_stager_flush(llama_expert_stager * stager);

const char * llama_expert_stager_get_backend_type(llama_expert_stager * stager);
int llama_expert_stager_get_device_index(llama_expert_stager * stager);
size_t llama_expert_stager_get_max_slot_bytes(llama_expert_stager * stager);
int llama_expert_stager_get_max_slots(llama_expert_stager * stager);

#ifdef __cplusplus
}
#endif
