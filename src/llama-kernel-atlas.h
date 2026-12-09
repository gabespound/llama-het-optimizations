#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>
#include <string>

namespace llama_kernel_atlas {

enum class phase {
    any,
    prefill,
    decode,
};

// Backend identity must come from the backend registry, not from the physical
// device description.  The same AMD GPU can be exposed simultaneously by HIP
// and Vulkan in a dynamic-backend build.
enum class backend_kind {
    unknown,
    cpu,
    cuda,
    hip,
    vulkan,
};

struct cost {
    double kernel_us = 0.0;
    double transfer_us = 0.0;
    double finish_us = 0.0;
    bool measured = false;
    std::string kernel;
};

// Generation-1 deterministic kernel cost atlas.  LLAMA_GEN1_KERNEL_ATLAS may
// point at a CSV with:
// device,phase,op,type,m,n,k,kernel_us,transfer_us,kernel
// Exact measurements win; nearest-shape measurements interpolate; hardware
// priors are used only when no applicable measured row exists.
void init();
bool enabled();

phase current_phase(bool prefill);

backend_kind backend_of(ggml_backend_dev_t dev);
const char * backend_name(backend_kind backend);
// Ordinal within the owning backend registry (CUDA0 -> 0, ROCm0 -> 0, ...).
// Returns -1 when the device cannot be resolved safely.
int backend_local_ordinal(ggml_backend_dev_t dev);

cost estimate_matmul(
        ggml_backend_dev_t dev,
        phase p,
        const char * op,
        enum ggml_type type,
        int64_t m,
        int64_t n,
        int64_t k,
        size_t weight_bytes);

cost estimate_cpu_matmul(
        phase p,
        const char * op,
        enum ggml_type type,
        int64_t m,
        int64_t n,
        int64_t k,
        size_t weight_bytes);

// Cost of making weight_bytes resident on dev from pinned/pageable host RAM.
double estimate_host_to_device_us(ggml_backend_dev_t dev, size_t weight_bytes);

// Append a measured row at runtime/offline.  This updates the in-memory atlas
// and, when LLAMA_GEN1_KERNEL_ATLAS_LOG is set, persists a CSV row.
void observe(
        const char * device,
        phase p,
        const char * op,
        enum ggml_type type,
        int64_t m,
        int64_t n,
        int64_t k,
        double kernel_us,
        double transfer_us,
        const char * kernel);

const char * phase_name(phase p);

} // namespace llama_kernel_atlas
