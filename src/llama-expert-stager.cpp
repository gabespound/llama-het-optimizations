// Backend-neutral destination-bound expert staging transport.
//
// The production implementation uses only public ggml-backend operations so a
// single llama target can serve CUDA (Ampere/Blackwell/H200), HIP/ROCm
// (Vega/RDNA), and Vulkan devices simultaneously.
//
// Ownership contract:
//   * stager: pinned-host slots, H2D submission, completion events
//   * expert-tier: victim selection, LUT/mask/slot publication
//
// A successful H2D transaction never makes an expert resident by itself.

#include "llama-expert-stager.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

struct stager_slot {
    ggml_backend_buffer_t host_buf = nullptr;

    // Legacy detached scratch allocation. Production destination-bound
    // promotion never allocates this; it is created lazily only if an old
    // scratch API is used by a test/grouping caller.
    ggml_context * legacy_meta = nullptr;
    ggml_backend_buffer_t legacy_device_buf = nullptr;
    ggml_tensor * legacy_device_tensor = nullptr;

    ggml_backend_event_t ready = nullptr;

    bool in_use = false;
    bool pending = false;
    bool completed = false;
};

struct llama_expert_stager {
    ggml_backend_dev_t dev = nullptr;
    ggml_backend_t transfer_backend = nullptr;
    std::string backend_type;
    int device_index = -1;
    size_t max_slot_bytes = 0;
    int max_slots = 0;
    bool async = false;
    bool events = false;
    std::vector<stager_slot> slots;
    std::mutex mutex;
};

static std::string backend_family(ggml_backend_dev_t dev) {
    if (!dev) return "unknown";
    std::string name = ggml_backend_dev_name(dev) ? ggml_backend_dev_name(dev) : "";
    std::string reg = "";
    if (auto r = ggml_backend_dev_backend_reg(dev)) {
        reg = ggml_backend_reg_name(r) ? ggml_backend_reg_name(r) : "";
    }
    std::string both = name + " " + reg;
    std::transform(both.begin(), both.end(), both.begin(), [](unsigned char c) { return (char) std::tolower(c); });
    if (both.find("cuda") != std::string::npos) return "cuda";
    if (both.find("hip") != std::string::npos || both.find("rocm") != std::string::npos) return "hip";
    if (both.find("vulkan") != std::string::npos) return "vulkan";
    return "unknown";
}

static int backend_local_index(ggml_backend_dev_t target, const std::string & family) {
    int idx = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto dev = ggml_backend_dev_get(i);
        if (backend_family(dev) != family) continue;
        if (dev == target) return idx;
        ++idx;
    }
    return -1;
}

static bool production_family_supported(const std::string & family) {
    // CUDA source is hipified for the ROCm backend, so HIP gets the same event
    // query implementation as CUDA. Vulkan has its own timeline-semaphore query.
    return family == "cuda" || family == "hip" || family == "vulkan";
}

static void slot_destroy(stager_slot & s) {
    if (s.ready) {
        ggml_backend_event_free(s.ready);
        s.ready = nullptr;
    }
    if (s.host_buf) {
        ggml_backend_buffer_free(s.host_buf);
        s.host_buf = nullptr;
    }
    if (s.legacy_device_buf) {
        ggml_backend_buffer_free(s.legacy_device_buf);
        s.legacy_device_buf = nullptr;
    }
    if (s.legacy_meta) {
        ggml_free(s.legacy_meta);
        s.legacy_meta = nullptr;
    }
    s.legacy_device_tensor = nullptr;
    s.in_use = false;
    s.pending = false;
    s.completed = false;
}

static bool slot_create(llama_expert_stager * stager, stager_slot & s) {
    if (!stager || stager->max_slot_bytes == 0) return false;

    auto host_buft = ggml_backend_dev_host_buffer_type(stager->dev);
    if (!host_buft) host_buft = ggml_backend_cpu_buffer_type();
    if (!host_buft) return false;

    s.host_buf = ggml_backend_buft_alloc_buffer(host_buft, stager->max_slot_bytes);
    if (!s.host_buf) return false;

    s.ready = ggml_backend_event_new(stager->dev);
    if (!s.ready) return false;
    return true;
}

static bool ensure_legacy_device_slot(llama_expert_stager * stager, stager_slot & s) {
    if (s.legacy_device_tensor && s.legacy_device_buf) return true;

    auto dev_buft = ggml_backend_dev_buffer_type(stager->dev);
    if (!dev_buft) return false;

    ggml_init_params ip = {
        /*.mem_size   =*/ ggml_tensor_overhead() + 4096,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    s.legacy_meta = ggml_init(ip);
    if (!s.legacy_meta) return false;

    s.legacy_device_buf = ggml_backend_buft_alloc_buffer(dev_buft, stager->max_slot_bytes);
    if (!s.legacy_device_buf) return false;

    s.legacy_device_tensor = ggml_new_tensor_1d(s.legacy_meta, GGML_TYPE_I8, (int64_t) stager->max_slot_bytes);
    if (!s.legacy_device_tensor ||
        ggml_backend_tensor_alloc(s.legacy_device_buf, s.legacy_device_tensor, nullptr) != GGML_STATUS_SUCCESS) {
        return false;
    }
    return true;
}

static bool validate_destination_copy(
        llama_expert_stager * stager,
        const llama_expert_stager_copy & c) {
    if (!c.dst || !c.dst->buffer || c.size == 0) return false;
    if (c.src_offset > stager->max_slot_bytes || c.size > stager->max_slot_bytes - c.src_offset) return false;
    const size_t dst_bytes = ggml_nbytes(c.dst);
    if (c.dst_offset > dst_bytes || c.size > dst_bytes - c.dst_offset) return false;

    // Physical-device guard: never let a CUDA/HIP/Vulkan ordinal mismatch
    // silently DMA into another GPU's hot store on a heterogeneous host.
    const auto buft = ggml_backend_buffer_get_type(c.dst->buffer);
    const auto dst_dev = buft ? ggml_backend_buft_get_device(buft) : nullptr;
    if (dst_dev && dst_dev != stager->dev) return false;
    return true;
}

extern "C" {

llama_expert_stager * llama_expert_stager_create_from_device(
    void * ggml_backend_dev,
    size_t max_slot_bytes,
    int max_slots) {
    auto dev = (ggml_backend_dev_t) ggml_backend_dev;
    if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU || max_slot_bytes == 0) return nullptr;

    ggml_backend_dev_props props{};
    ggml_backend_dev_get_props(dev, &props);
    const std::string family = backend_family(dev);

    // Production async promotion requires all three: true async tensor writes,
    // events, and a backend for which this branch implements nonblocking event
    // query. Unsupported devices simply fall back to the old synchronous path.
    if (!props.caps.async || !props.caps.events || !production_family_supported(family)) {
        return nullptr;
    }

    auto * s = new llama_expert_stager();
    s->dev = dev;
    s->backend_type = family;
    s->device_index = backend_local_index(dev, family);
    s->max_slot_bytes = max_slot_bytes;
    s->max_slots = std::max(2, std::min(max_slots, 4));
    s->async = props.caps.async;
    s->events = props.caps.events;
    s->transfer_backend = ggml_backend_dev_init(dev, nullptr);
    if (!s->transfer_backend) {
        delete s;
        return nullptr;
    }

    s->slots.resize((size_t) s->max_slots);
    for (auto & slot : s->slots) {
        if (!slot_create(s, slot)) {
            llama_expert_stager_free(s);
            return nullptr;
        }
    }
    return s;
}

llama_expert_stager * llama_expert_stager_create(
    const char * backend_type,
    int device_index,
    size_t max_slot_bytes,
    int max_slots) {
    if (!backend_type || device_index < 0) return nullptr;
    const std::string want(backend_type);
    int seen = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto dev = ggml_backend_dev_get(i);
        if (backend_family(dev) != want) continue;
        if (seen++ == device_index) {
            return llama_expert_stager_create_from_device(dev, max_slot_bytes, max_slots);
        }
    }
    return nullptr;
}

void llama_expert_stager_free(llama_expert_stager * stager) {
    if (!stager) return;
    // Shutdown is allowed to block. Normal inference completion uses poll().
    if (stager->transfer_backend) ggml_backend_synchronize(stager->transfer_backend);
    for (auto & slot : stager->slots) slot_destroy(slot);
    if (stager->transfer_backend) {
        ggml_backend_free(stager->transfer_backend);
        stager->transfer_backend = nullptr;
    }
    delete stager;
}

llama_expert_stager_slot_id llama_expert_stager_acquire_slot(llama_expert_stager * stager) {
    if (!stager) return -1;
    std::lock_guard<std::mutex> lock(stager->mutex);
    for (int i = 0; i < stager->max_slots; ++i) {
        auto & slot = stager->slots[(size_t) i];
        if (!slot.in_use && !slot.pending) {
            slot.in_use = true;
            slot.completed = false;
            return i;
        }
    }
    return -1;
}

void llama_expert_stager_release_slot(llama_expert_stager * stager, llama_expert_stager_slot_id slot_id) {
    if (!stager || slot_id < 0 || slot_id >= stager->max_slots) return;
    auto & slot = stager->slots[(size_t) slot_id];
    if (slot.pending) {
        // Fail-safe for shutdown/error callers. Production publication calls
        // release only after poll() reported completion, so this does not run
        // on the normal decode path.
        ggml_backend_event_synchronize(slot.ready);
        slot.pending = false;
        slot.completed = true;
    }
    std::lock_guard<std::mutex> lock(stager->mutex);
    slot.in_use = false;
    slot.completed = false;
}

void * llama_expert_stager_get_host_ptr(llama_expert_stager * stager, llama_expert_stager_slot_id slot_id) {
    if (!stager || slot_id < 0 || slot_id >= stager->max_slots) return nullptr;
    return ggml_backend_buffer_get_base(stager->slots[(size_t) slot_id].host_buf);
}

int llama_expert_stager_submit_copies(
    llama_expert_stager * stager,
    llama_expert_stager_slot_id slot_id,
    const llama_expert_stager_copy * copies,
    size_t n_copies) {
    if (!stager || !copies || n_copies == 0 || slot_id < 0 || slot_id >= stager->max_slots) return -1;
    for (size_t i = 0; i < n_copies; ++i) {
        if (!validate_destination_copy(stager, copies[i])) return -1;
    }

    auto * host = (const unsigned char *) llama_expert_stager_get_host_ptr(stager, slot_id);
    if (!host) return -1;

    {
        std::lock_guard<std::mutex> lock(stager->mutex);
        auto & slot = stager->slots[(size_t) slot_id];
        if (!slot.in_use || slot.pending) return -1;
        slot.pending = true;
        slot.completed = false;
    }

    for (size_t i = 0; i < n_copies; ++i) {
        const auto & c = copies[i];
        ggml_backend_tensor_set_async(
            stager->transfer_backend,
            c.dst,
            host + c.src_offset,
            c.dst_offset,
            c.size);
    }

    ggml_backend_event_record(stager->slots[(size_t) slot_id].ready, stager->transfer_backend);
    return 0;
}

int llama_expert_stager_poll(llama_expert_stager * stager, llama_expert_stager_slot_id slot_id) {
    if (!stager || slot_id < 0 || slot_id >= stager->max_slots) return -1;

    {
        std::lock_guard<std::mutex> lock(stager->mutex);
        const auto & slot = stager->slots[(size_t) slot_id];
        if (!slot.in_use) return -1;
        if (!slot.pending) return slot.completed ? 1 : -1;
    }

    auto & slot = stager->slots[(size_t) slot_id];
    if (!ggml_backend_event_query(slot.ready)) {
        return 0;
    }

    // Query proves completion, so synchronize is nonblocking in practice and
    // lets backends such as Vulkan recycle event/command-buffer bookkeeping.
    ggml_backend_event_synchronize(slot.ready);

    {
        std::lock_guard<std::mutex> lock(stager->mutex);
        slot.pending = false;
        slot.completed = true;
    }
    return 1;
}

int llama_expert_stager_wait_slot(llama_expert_stager * stager, llama_expert_stager_slot_id slot_id) {
    if (!stager || slot_id < 0 || slot_id >= stager->max_slots) return -1;
    auto & slot = stager->slots[(size_t) slot_id];
    if (!slot.in_use) return -1;
    if (slot.pending) {
        ggml_backend_event_synchronize(slot.ready);
        std::lock_guard<std::mutex> lock(stager->mutex);
        slot.pending = false;
        slot.completed = true;
    }
    return 0;
}

// -------------------------------------------------------------------------
// Legacy detached scratch-buffer API
// -------------------------------------------------------------------------

void * llama_expert_stager_get_device_ptr(llama_expert_stager * stager, llama_expert_stager_slot_id slot_id) {
    if (!stager || slot_id < 0 || slot_id >= stager->max_slots) return nullptr;
    auto & slot = stager->slots[(size_t) slot_id];
    if (!ensure_legacy_device_slot(stager, slot)) return nullptr;
    return ggml_backend_buffer_get_base(slot.legacy_device_buf);
}

int llama_expert_stager_submit_transfer(
    llama_expert_stager * stager,
    llama_expert_stager_slot_id slot_id,
    size_t slot_bytes,
    llama_expert_stager_done_cb done_cb,
    void * user_data) {
    if (!stager || slot_id < 0 || slot_id >= stager->max_slots || slot_bytes > stager->max_slot_bytes) return -1;
    auto & slot = stager->slots[(size_t) slot_id];
    if (!ensure_legacy_device_slot(stager, slot)) return -1;

    llama_expert_stager_copy c{};
    c.dst = slot.legacy_device_tensor;
    c.src_offset = 0;
    c.dst_offset = 0;
    c.size = slot_bytes;
    const int rc = llama_expert_stager_submit_copies(stager, slot_id, &c, 1);
    (void) done_cb;
    (void) user_data;
    return rc;
}

int llama_expert_stager_submit_transfer_spans(
    llama_expert_stager * stager,
    llama_expert_stager_slot_id slot_id,
    const llama_expert_stager_span * spans,
    int n_spans,
    llama_expert_stager_done_cb done_cb,
    void * user_data) {
    if (!stager || !spans || n_spans < 0 || slot_id < 0 || slot_id >= stager->max_slots) return -1;
    auto * host = (unsigned char *) llama_expert_stager_get_host_ptr(stager, slot_id);
    if (!host) return -1;
    size_t high = 0;
    for (int i = 0; i < n_spans; ++i) {
        if (!spans[i].host_ptr || spans[i].size == 0) continue;
        if (spans[i].offset > stager->max_slot_bytes || spans[i].size > stager->max_slot_bytes - spans[i].offset) return -1;
        std::memcpy(host + spans[i].offset, spans[i].host_ptr, spans[i].size);
        high = std::max(high, spans[i].offset + spans[i].size);
    }
    return llama_expert_stager_submit_transfer(stager, slot_id, high, done_cb, user_data);
}

void * llama_expert_stager_get_event(llama_expert_stager * stager, llama_expert_stager_slot_id slot_id) {
    if (!stager || slot_id < 0 || slot_id >= stager->max_slots) return nullptr;
    return (void *) stager->slots[(size_t) slot_id].ready;
}

int llama_expert_stager_wait_event(void * backend, llama_expert_stager * stager, llama_expert_stager_slot_id slot_id) {
    if (!stager || slot_id < 0 || slot_id >= stager->max_slots) return -1;
    auto & slot = stager->slots[(size_t) slot_id];
    if (slot.ready && backend) {
        ggml_backend_event_wait((ggml_backend_t) backend, slot.ready);
        return 0;
    }
    return llama_expert_stager_wait_slot(stager, slot_id);
}

void llama_expert_stager_flush(llama_expert_stager * stager) {
    if (!stager) return;
    for (int i = 0; i < stager->max_slots; ++i) {
        bool in_use = false;
        {
            std::lock_guard<std::mutex> lock(stager->mutex);
            in_use = stager->slots[(size_t) i].in_use;
        }
        if (in_use) llama_expert_stager_wait_slot(stager, i);
    }
}

const char * llama_expert_stager_get_backend_type(llama_expert_stager * stager) {
    return stager ? stager->backend_type.c_str() : nullptr;
}
int llama_expert_stager_get_device_index(llama_expert_stager * stager) {
    return stager ? stager->device_index : -1;
}
size_t llama_expert_stager_get_max_slot_bytes(llama_expert_stager * stager) {
    return stager ? stager->max_slot_bytes : 0;
}
int llama_expert_stager_get_max_slots(llama_expert_stager * stager) {
    return stager ? stager->max_slots : 0;
}

} // extern "C"
