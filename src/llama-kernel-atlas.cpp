#include "llama-kernel-atlas.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

namespace llama_kernel_atlas {

namespace {

struct row {
    std::string device;
    phase p = phase::any;
    std::string op;
    std::string type;
    int64_t m = 0;
    int64_t n = 0;
    int64_t k = 0;
    double kernel_us = 0.0;
    double transfer_us = 0.0;
    std::string kernel;
};

static std::once_flag g_once;
static std::mutex g_mu;
static std::vector<row> g_rows;
static bool g_enabled = true;
static std::string g_log_path;

static double env_double(const char * key, double fallback) {
    const char * v = std::getenv(key);
    if (!v || !*v) return fallback;
    char * end = nullptr;
    const double x = std::strtod(v, &end);
    return end && *end == '\0' && std::isfinite(x) && x > 0.0 ? x : fallback;
}

static bool env_bool(const char * key, bool fallback) {
    const char * v = std::getenv(key);
    if (!v || !*v) return fallback;
    return std::atoi(v) != 0;
}

static std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return (char) std::tolower(c); });
    return s;
}

static std::string device_name(ggml_backend_dev_t dev) {
    if (!dev) return "CPU";
    const char * n = ggml_backend_dev_name(dev);
    return n && *n ? n : "unknown";
}

static backend_kind backend_of_impl(ggml_backend_dev_t dev) {
    if (!dev) return backend_kind::cpu;
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    const char * rn = reg ? ggml_backend_reg_name(reg) : nullptr;
    const std::string r = lower(rn ? rn : "");
    if (r.find("hip") != std::string::npos || r.find("rocm") != std::string::npos) return backend_kind::hip;
    if (r.find("cuda") != std::string::npos) return backend_kind::cuda;
    if (r.find("vulkan") != std::string::npos) return backend_kind::vulkan;
    if (r.find("cpu") != std::string::npos) return backend_kind::cpu;

    // Fallback for old/static registries with generic names.  Do not classify
    // a generic AMD description as Vulkan: it may be the HIP backend.
    const std::string n = lower(device_name(dev));
    if (n.find("hip") != std::string::npos || n.find("rocm") != std::string::npos) return backend_kind::hip;
    if (n.find("cuda") != std::string::npos) return backend_kind::cuda;
    if (n.find("vulkan") != std::string::npos) return backend_kind::vulkan;
    if (n.find("cpu") != std::string::npos) return backend_kind::cpu;
    return backend_kind::unknown;
}

static const char * backend_class_name(backend_kind bk) {
    switch (bk) {
        case backend_kind::cpu:    return "cpu";
        case backend_kind::cuda:   return "cuda";
        case backend_kind::hip:    return "hip";
        case backend_kind::vulkan: return "vulkan";
        default:                   return "unknown";
    }
}

static std::string device_lookup_key(ggml_backend_dev_t dev) {
    // Include backend identity in the atlas lookup key. The same physical AMD
    // GPU may be exposed as ROCm0 and Vulkan0, and some registries use the same
    // human-readable device description for both.
    return std::string(backend_class_name(backend_of_impl(dev))) + ":" + device_name(dev);
}

static std::string device_class(const std::string & raw) {
    const std::string s = lower(raw);
    // HIP/ROCm must be recognized before generic AMD.  An RX 9070 XT may be
    // exposed by both ROCm and Vulkan in the same process.
    if (s.find("hip") != std::string::npos || s.find("rocm") != std::string::npos) return "hip";
    if (s.find("cuda") != std::string::npos || s.find("nvidia") != std::string::npos ||
        s.find("3080") != std::string::npos || s.find("sm86") != std::string::npos) return "cuda";
    if (s.find("vulkan") != std::string::npos || s.rfind("vk", 0) == 0) return "vulkan";
    if (s.find("cpu") != std::string::npos || s.find("avx") != std::string::npos) return "cpu";
    return s;
}

static phase parse_phase(const std::string & s0) {
    const auto s = lower(s0);
    if (s == "prefill") return phase::prefill;
    if (s == "decode") return phase::decode;
    return phase::any;
}

static std::vector<std::string> split_csv(const std::string & line) {
    // Atlas fields intentionally disallow embedded commas.  Keep parser tiny
    // and deterministic; the kernel label may use spaces/slashes instead.
    std::vector<std::string> out;
    std::stringstream ss(line);
    std::string f;
    while (std::getline(ss, f, ',')) out.push_back(f);
    return out;
}

static void load_file(const char * path) {
    if (!path || !*path) return;
    std::ifstream in(path);
    if (!in) {
        std::fprintf(stderr, "gen1 atlas: %s not found; starting from hardware priors\n", path);
        return;
    }
    std::string line;
    size_t loaded = 0;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        auto f = split_csv(line);
        if (f.empty()) continue;
        if (lower(f[0]) == "device") continue;
        if (f.size() < 9) continue;
        try {
            row r;
            r.device = f[0];
            r.p = parse_phase(f[1]);
            r.op = f[2];
            r.type = f[3];
            r.m = std::stoll(f[4]);
            r.n = std::stoll(f[5]);
            r.k = std::stoll(f[6]);
            r.kernel_us = std::stod(f[7]);
            r.transfer_us = std::stod(f[8]);
            r.kernel = f.size() > 9 ? f[9] : "measured";
            if (r.kernel_us > 0.0) {
                g_rows.push_back(std::move(r));
                ++loaded;
            }
        } catch (...) {
            // Malformed rows are ignored so a partial benchmark run remains usable.
        }
    }
    std::fprintf(stderr, "gen1 atlas: loaded %zu measured kernel rows from %s\n", loaded, path);
}

static double log_distance(int64_t a, int64_t b) {
    if (a <= 0 || b <= 0) return a == b ? 0.0 : 4.0;
    return std::abs(std::log2((double) a / (double) b));
}

static const row * nearest(
        const std::string & dev,
        phase p,
        const char * op,
        const char * type,
        int64_t m,
        int64_t n,
        int64_t k) {
    const row * best = nullptr;
    double best_d = std::numeric_limits<double>::infinity();
    const std::string dc = device_class(dev);
    for (const row & r : g_rows) {
        if (device_class(r.device) != dc && lower(r.device) != lower(dev) && r.device != "*") continue;
        if (r.p != phase::any && r.p != p) continue;
        if (r.op != "*" && op && lower(r.op) != lower(op)) continue;
        if (r.type != "*" && lower(r.type) != lower(type ? type : "")) continue;
        // M matters most for GEMV->MMQ->GEMM crossover; N/K less so.
        const double d = 3.0*log_distance(r.m, m) + log_distance(r.n, n) + log_distance(r.k, k);
        if (d < best_d) {
            best_d = d;
            best = &r;
        }
    }
    // Do not extrapolate wildly from a single unrelated shape.
    return best_d <= 8.0 ? best : nullptr;
}

static double type_efficiency(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q4_K: return 0.92;
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q5_K: return 0.86;
        case GGML_TYPE_Q6_K: return 0.80;
        case GGML_TYPE_Q8_0: return 0.76;
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_NL: return 0.78;
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16: return 0.94;
        case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_F8_E5M2: return 0.90;
        default: return ggml_is_quantized(type) ? 0.70 : 0.85;
    }
}

static cost prior_cost(
        const std::string & dev,
        phase p,
        enum ggml_type type,
        int64_t m,
        int64_t n,
        int64_t k,
        size_t weight_bytes) {
    const std::string dc = device_class(dev);
    double bw_gbps = 55.0;
    double tflops = 1.0;
    double launch_us = 1.0;
    const char * kernel = "avx512-quant";

    if (dc == "cuda") {
        // Effective, not marketing, priors. Deployment profiles override these
        // after local atlas calibration on the RTX 3080.
        bw_gbps = env_double("LLAMA_GEN1_CUDA_BW_GBPS", 620.0);
        tflops = env_double("LLAMA_GEN1_CUDA_TFLOPS", 45.0);
        launch_us = env_double("LLAMA_GEN1_CUDA_LAUNCH_US", 6.0);
        kernel = m <= 4 ? "cuda-mmvq" : (m <= 32 ? "cuda-mmq" : "cuda-gemm");
    } else if (dc == "hip") {
        // RDNA4 quantized weights normally stay on the native MMQ path; current
        // upstream reports MMQ consistently beating dequant+hipBLAS on gfx1201.
        // These are only priors and are superseded by the local atlas.
        bw_gbps = env_double("LLAMA_GEN1_HIP_BW_GBPS", 560.0);
        tflops = env_double("LLAMA_GEN1_HIP_TFLOPS", 60.0);
        launch_us = env_double("LLAMA_GEN1_HIP_LAUNCH_US", 7.0);
        kernel = m <= 4 ? "hip-mmvq" : "hip-mmq";
    } else if (dc == "vulkan") {
        bw_gbps = env_double("LLAMA_GEN1_VULKAN_BW_GBPS", 520.0);
        tflops = env_double("LLAMA_GEN1_VULKAN_TFLOPS", 60.0);
        launch_us = env_double("LLAMA_GEN1_VULKAN_LAUNCH_US", 7.0);
        kernel = m <= 4 ? "vulkan-quant-gemv" : (m <= 32 ? "vulkan-fast-mm" : "vulkan-coopmat");
    } else {
        bw_gbps = env_double("LLAMA_GEN1_CPU_BW_GBPS", 55.0);
        tflops = env_double("LLAMA_GEN1_CPU_TFLOPS", 0.9);
        launch_us = env_double("LLAMA_GEN1_CPU_LAUNCH_US", 0.5);
        kernel = "avx512-quant";
    }

    const double eff = std::max(0.20, type_efficiency(type));
    bw_gbps *= eff;
    tflops *= eff;

    // Decode streams almost all weight bytes. Large-M work increasingly reuses
    // weights and becomes compute-bound. max() is a roofline lower bound with a
    // small dispatch penalty, intentionally conservative until measured rows exist.
    const double bytes = (double) weight_bytes + (double) std::max<int64_t>(1, m) * (double)(n + k) * 4.0;
    const double bw_us = bytes / (bw_gbps * 1.0e9) * 1.0e6;
    const double flops = 2.0 * (double) std::max<int64_t>(1, m) * (double) std::max<int64_t>(1, n) * (double) std::max<int64_t>(1, k);
    const double compute_us = flops / (tflops * 1.0e12) * 1.0e6;

    cost c;
    c.kernel_us = std::max(bw_us, compute_us) + launch_us;
    c.finish_us = c.kernel_us;
    c.kernel = kernel;
    c.measured = false;
    (void) p;
    return c;
}

static cost estimate_impl(
        const std::string & dev,
        phase p,
        const char * op,
        enum ggml_type type,
        int64_t m,
        int64_t n,
        int64_t k,
        size_t weight_bytes) {
    init();
    const char * tn = ggml_type_name(type);
    std::lock_guard<std::mutex> lock(g_mu);
    if (const row * r = nearest(dev, p, op, tn, m, n, k)) {
        cost c;
        // Scale a nearby measurement by a conservative roofline ratio in M.
        // Exact M has ratio 1; this only fills gaps between benchmark buckets.
        const double mscale = r->m > 0 && m > 0 ? std::max(0.35, std::min(3.0, (double)m/(double)r->m)) : 1.0;
        const double ratio = (r->m == m && r->n == n && r->k == k) ? 1.0 : std::sqrt(mscale);
        c.kernel_us = r->kernel_us * ratio;
        c.transfer_us = r->transfer_us;
        c.finish_us = c.kernel_us + c.transfer_us;
        c.kernel = r->kernel;
        c.measured = true;
        return c;
    }
    return prior_cost(dev, p, type, m, n, k, weight_bytes);
}

} // namespace

const char * phase_name(phase p) {
    switch (p) {
        case phase::prefill: return "prefill";
        case phase::decode: return "decode";
        default: return "any";
    }
}

void init() {
    std::call_once(g_once, [] {
        g_enabled = env_bool("LLAMA_GEN1", true);
        if (!g_enabled) return;
        if (const char * p = std::getenv("LLAMA_GEN1_KERNEL_ATLAS")) load_file(p);
        if (const char * p = std::getenv("LLAMA_GEN1_KERNEL_ATLAS_LOG")) g_log_path = p;
        std::fprintf(stderr, "gen1 atlas: enabled (measured rows override hardware priors)\n");
    });
}

bool enabled() {
    init();
    return g_enabled;
}

backend_kind backend_of(ggml_backend_dev_t dev) {
    return backend_of_impl(dev);
}

const char * backend_name(backend_kind backend) {
    switch (backend) {
        case backend_kind::cpu:    return "cpu";
        case backend_kind::cuda:   return "cuda";
        case backend_kind::hip:    return "hip";
        case backend_kind::vulkan: return "vulkan";
        default:                   return "unknown";
    }
}

int backend_local_ordinal(ggml_backend_dev_t dev) {
    if (!dev) return -1;
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (!reg) return -1;
    const size_t n = ggml_backend_reg_dev_count(reg);
    for (size_t i = 0; i < n; ++i) {
        if (ggml_backend_reg_dev_get(reg, i) == dev) return (int) i;
    }
    return -1;
}

phase current_phase(bool prefill) {
    return prefill ? phase::prefill : phase::decode;
}

cost estimate_matmul(
        ggml_backend_dev_t dev,
        phase p,
        const char * op,
        enum ggml_type type,
        int64_t m,
        int64_t n,
        int64_t k,
        size_t weight_bytes) {
    return estimate_impl(device_lookup_key(dev), p, op, type, m, n, k, weight_bytes);
}

cost estimate_cpu_matmul(
        phase p,
        const char * op,
        enum ggml_type type,
        int64_t m,
        int64_t n,
        int64_t k,
        size_t weight_bytes) {
    return estimate_impl("CPU-AVX512", p, op, type, m, n, k, weight_bytes);
}

double estimate_host_to_device_us(ggml_backend_dev_t dev, size_t weight_bytes) {
    init();
    const std::string dc = backend_class_name(backend_of_impl(dev));
    double gbps = 12.0;
    double fixed = 10.0;
    if (dc == "cuda") {
        gbps = env_double("LLAMA_GEN1_CUDA_PCIE_GBPS", 7.0);
        fixed = env_double("LLAMA_GEN1_CUDA_PCIE_FIXED_US", 12.0);
    } else if (dc == "hip") {
        gbps = env_double("LLAMA_GEN1_HIP_PCIE_GBPS", 20.0);
        fixed = env_double("LLAMA_GEN1_HIP_PCIE_FIXED_US", 10.0);
    } else if (dc == "vulkan") {
        gbps = env_double("LLAMA_GEN1_VULKAN_PCIE_GBPS", 20.0);
        fixed = env_double("LLAMA_GEN1_VULKAN_PCIE_FIXED_US", 10.0);
    }
    return fixed + (double) weight_bytes / (gbps * 1.0e9) * 1.0e6;
}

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
        const char * kernel) {
    if (kernel_us <= 0.0 || !std::isfinite(kernel_us)) return;
    init();
    row r;
    r.device = device ? device : "unknown";
    r.p = p;
    r.op = op ? op : "*";
    r.type = ggml_type_name(type);
    r.m = m; r.n = n; r.k = k;
    r.kernel_us = kernel_us;
    r.transfer_us = std::max(0.0, transfer_us);
    r.kernel = kernel ? kernel : "measured";
    {
        std::lock_guard<std::mutex> lock(g_mu);
        g_rows.push_back(r);
        if (!g_log_path.empty()) {
            FILE * f = std::fopen(g_log_path.c_str(), "a");
            if (f) {
                std::fprintf(f, "%s,%s,%s,%s,%lld,%lld,%lld,%.6f,%.6f,%s\n",
                        r.device.c_str(), phase_name(r.p), r.op.c_str(), r.type.c_str(),
                        (long long)r.m, (long long)r.n, (long long)r.k,
                        r.kernel_us, r.transfer_us, r.kernel.c_str());
                std::fclose(f);
            }
        }
    }
}

} // namespace llama_kernel_atlas
