// llama-expert-stager-group.cpp
// PHASE 6: Expert transfer grouping/coalescing
//
// Groups expert selections per layer/batch to reduce redundant transfers.
// Uses composition (wraps an underlying llama_expert_stager), NOT inheritance.
//
// Key features:
// - Tracks expert selections per layer/batch
// - Coalesces duplicate expert selections (only transfer once)
// - Tracks metrics: unique experts, duplicates, transfers avoided
// - Configurable prefetch confidence threshold
// - Works as a front-end to any underlying stager

#include "llama-expert-tier.h"
#include "llama-expert-stager.h"
#include "llama-model.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace llama_expert_tier {

namespace {

// Composite key for (layer, expert)
struct group_layer_expert_key {
    int layer;
    int expert;

    bool operator==(const group_layer_expert_key & other) const {
        return layer == other.layer && expert == other.expert;
    }
};

struct group_layer_expert_key_hash {
    std::size_t operator()(const group_layer_expert_key & k) const noexcept {
        return static_cast<std::size_t>(k.layer) * 1000003ULL +
               static_cast<std::size_t>(k.expert);
    }
};

// Expert selection tracking per batch
struct group_batch_state {
    // Selected experts per layer (unique set)
    std::unordered_map<int, std::unordered_set<int>> layer_experts;

    // Total selection counts (including duplicates)
    std::unordered_map<group_layer_expert_key, int, group_layer_expert_key_hash> selection_counts;

    // Experts already staged in this batch
    std::unordered_set<group_layer_expert_key, group_layer_expert_key_hash> staged;

    // Batch ID
    int batch_id;
};

// Expert grouping/coalescing layer.
// Uses composition: wraps an underlying llama_expert_stager * for actual transfers.
// This is NOT a subclass of llama_expert_stager; it is a separate C++ class
// that provides expert selection grouping before staging.
class llama_expert_stager_group_impl {
public:
    explicit llama_expert_stager_group_impl(int prefetch_confidence_threshold);
    ~llama_expert_stager_group_impl();

    // Initialize with model parameters
    bool init(const struct llama_model & model, int device);

    // Add an expert selection to the current batch for grouping.
    // The expert will be coalesced with other selections.
    void add_selection(int layer, int expert, float confidence);

    // Start a new batch. Previous batch selections are processed.
    void begin_batch();

    // End the current batch. Triggers staging of unique experts.
    void end_batch();

    // Set the underlying stager to use for actual staging.
    // If nullptr, uses a simple in-memory cache.
    void set_underlying_stager(llama_expert_stager * stager);

    // Check if an expert is ready (staged and transfer complete)
    bool is_ready(int layer, int expert);

    // Dump statistics
    void dump_stats();

private:
    bool make_key(const group_layer_expert_key & k) const;
    void process_batch(group_batch_state & batch);
    void stage_unique_experts(group_batch_state & batch);

    int m_device;
    bool m_initialized;
    int m_n_layers;
    int m_n_experts;

    // Prefetch confidence threshold: only stage experts with confidence >= this
    int m_prefetch_confidence_threshold;

    // Current batch state
    group_batch_state m_current_batch;
    int m_batch_counter;

    // Underlying stager for actual staging (optional)
    llama_expert_stager * m_underlying_stager;

    // In-memory cache for staged data (used when no underlying stager)
    struct group_cached_slot {
        void * data = nullptr;
        size_t bytes = 0;
        bool ready = false;
    };
    std::unordered_map<group_layer_expert_key, group_cached_slot, group_layer_expert_key_hash> m_cache;
    std::mutex m_cache_mutex;

    // Source pointers for staging (layer, expert) -> (src, bytes)
    std::unordered_map<group_layer_expert_key, std::pair<const void *, size_t>, group_layer_expert_key_hash> m_sources;
    std::mutex m_sources_mutex;

    // Statistics
    std::atomic<uint64_t> m_total_selections{0};
    std::atomic<uint64_t> m_unique_experts{0};
    std::atomic<uint64_t> m_duplicate_selections{0};
    std::atomic<uint64_t> m_transfers_avoided{0};
    std::atomic<uint64_t> m_transfers_performed{0};
    std::atomic<uint64_t> m_below_threshold{0};
    std::atomic<uint64_t> m_batches_processed{0};
};

llama_expert_stager_group_impl::llama_expert_stager_group_impl(int prefetch_confidence_threshold)
    : m_device(0)
    , m_initialized(false)
    , m_n_layers(0)
    , m_n_experts(0)
    , m_prefetch_confidence_threshold(prefetch_confidence_threshold)
    , m_current_batch{}
    , m_batch_counter(0)
    , m_underlying_stager(nullptr)
{
    m_current_batch.batch_id = 0;
}

llama_expert_stager_group_impl::~llama_expert_stager_group_impl() {
    // Clean up cache
    std::lock_guard<std::mutex> lock(m_cache_mutex);
    for (auto & kv : m_cache) {
        if (kv.second.data) {
            free(kv.second.data);
            kv.second.data = nullptr;
        }
    }
    m_cache.clear();

    // Note: we don't delete m_underlying_stager; caller owns it
}

bool llama_expert_stager_group_impl::make_key(const group_layer_expert_key & k) const {
    if (k.layer < 0 || k.layer >= m_n_layers) {
        return false;
    }
    if (k.expert < 0 || k.expert >= m_n_experts) {
        return false;
    }
    return true;
}

bool llama_expert_stager_group_impl::init(const struct llama_model & model, int device) {
    if (m_initialized) {
        return true;
    }

    m_device = device;
    m_n_layers = model.hparams.n_layer();
    m_n_experts = model.hparams.n_expert;

    // Initialize batch state
    m_current_batch.batch_id = ++m_batch_counter;

    m_initialized = true;
    return true;
}

void llama_expert_stager_group_impl::add_selection(int layer, int expert, float confidence) {
    if (!m_initialized) {
        return;
    }

    group_layer_expert_key k{layer, expert};
    if (!make_key(k)) {
        return;
    }

    m_total_selections.fetch_add(1, std::memory_order_relaxed);

    // Check confidence threshold
    // Threshold is stored as int (0-100), confidence is float (0.0-1.0)
    float threshold_float = static_cast<float>(m_prefetch_confidence_threshold) / 100.0f;
    if (confidence < threshold_float) {
        m_below_threshold.fetch_add(1, std::memory_order_relaxed);
        return;
    }

    // Track selection
    m_current_batch.layer_experts[layer].insert(expert);
    m_current_batch.selection_counts[k]++;
}

void llama_expert_stager_group_impl::begin_batch() {
    if (!m_initialized) {
        return;
    }

    // Start fresh batch
    m_current_batch.layer_experts.clear();
    m_current_batch.selection_counts.clear();
    m_current_batch.staged.clear();
    m_current_batch.batch_id = ++m_batch_counter;
}

void llama_expert_stager_group_impl::end_batch() {
    if (!m_initialized) {
        return;
    }

    process_batch(m_current_batch);
    m_batches_processed.fetch_add(1, std::memory_order_relaxed);
}

void llama_expert_stager_group_impl::process_batch(group_batch_state & batch) {
    // Calculate unique vs duplicate selections
    uint64_t unique = 0;
    uint64_t duplicates = 0;

    for (const auto & kv : batch.selection_counts) {
        if (kv.second == 1) {
            unique++;
        } else {
            unique++;
            duplicates += (kv.second - 1);
        }
    }

    m_unique_experts.fetch_add(unique, std::memory_order_relaxed);
    m_duplicate_selections.fetch_add(duplicates, std::memory_order_relaxed);

    // Stage unique experts
    stage_unique_experts(batch);
}

void llama_expert_stager_group_impl::stage_unique_experts(group_batch_state & batch) {
    uint64_t transfers = 0;
    uint64_t avoided = 0;

    for (const auto & layer_kv : batch.layer_experts) {
        int layer = layer_kv.first;
        for (int expert : layer_kv.second) {
            group_layer_expert_key k{layer, expert};

            // Check if already staged in this batch
            if (batch.staged.count(k) > 0) {
                avoided++;
                continue;
            }

            // Check if we have source data for this expert
            std::lock_guard<std::mutex> src_lock(m_sources_mutex);
            auto src_it = m_sources.find(k);
            if (src_it == m_sources.end()) {
                // No source data available, skip
                continue;
            }

            const void * src = src_it->second.first;
            size_t bytes = src_it->second.second;

            // Perform staging
            if (m_underlying_stager) {
                // Use underlying stager for actual transfer via C API
                llama_expert_stager_slot_id slot_id = llama_expert_stager_acquire_slot(m_underlying_stager);
                if (slot_id >= 0) {
                    void * host_ptr = llama_expert_stager_get_host_ptr(m_underlying_stager, slot_id);
                    if (host_ptr) {
                        memcpy(host_ptr, src, bytes);
                        llama_expert_stager_submit_transfer(m_underlying_stager, slot_id, bytes, nullptr, nullptr);
                    } else {
                        llama_expert_stager_release_slot(m_underlying_stager, slot_id);
                    }
                }
            } else {
                // Use in-memory cache
                std::lock_guard<std::mutex> cache_lock(m_cache_mutex);
                auto & slot = m_cache[k];

                if (!slot.ready || slot.bytes != bytes) {
                    // Allocate and copy
                    if (slot.data) {
                        free(slot.data);
                    }
                    slot.data = malloc(bytes);
                    if (slot.data) {
                        memcpy(slot.data, src, bytes);
                        slot.bytes = bytes;
                        slot.ready = true;
                    }
                }
            }

            batch.staged.insert(k);
            transfers++;
        }
    }

    m_transfers_performed.fetch_add(transfers, std::memory_order_relaxed);
    m_transfers_avoided.fetch_add(avoided, std::memory_order_relaxed);
}

void llama_expert_stager_group_impl::set_underlying_stager(llama_expert_stager * stager) {
    m_underlying_stager = stager;
}

bool llama_expert_stager_group_impl::is_ready(int layer, int expert) {
    if (!m_initialized) {
        return false;
    }

    group_layer_expert_key k{layer, expert};
    if (!make_key(k)) {
        return false;
    }

    // Check in-memory cache
    std::lock_guard<std::mutex> lock(m_cache_mutex);
    auto it = m_cache.find(k);
    return it != m_cache.end() && it->second.ready;
}

void llama_expert_stager_group_impl::dump_stats() {
    fprintf(stderr,
        "group_expert_stager: "
        "total_selections %llu unique_experts %llu duplicates %llu "
        "transfers %llu avoided %llu below_threshold %llu batches %llu\n",
        (unsigned long long)m_total_selections.load(),
        (unsigned long long)m_unique_experts.load(),
        (unsigned long long)m_duplicate_selections.load(),
        (unsigned long long)m_transfers_performed.load(),
        (unsigned long long)m_transfers_avoided.load(),
        (unsigned long long)m_below_threshold.load(),
        (unsigned long long)m_batches_processed.load());
}

} // anonymous namespace

// Factory function: create a grouping layer with the given prefetch confidence threshold.
// Returns an opaque void pointer; cast to llama_expert_stager_group_impl * when using.
void * llama_expert_stager_create_group(int prefetch_confidence_threshold) {
    // Clamp threshold to valid range [0, 100]
    if (prefetch_confidence_threshold < 0) {
        prefetch_confidence_threshold = 0;
    }
    if (prefetch_confidence_threshold > 100) {
        prefetch_confidence_threshold = 100;
    }

    return new llama_expert_stager_group_impl(prefetch_confidence_threshold);
}

} // namespace llama_expert_tier
