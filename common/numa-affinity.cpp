// numa-affinity.cpp — NUMA topology detection, CPU thread pools, memory binding.
//
// Linux-specific implementation using:
//   - /sys topology files for NUMA/PCI discovery
//   - sched_setaffinity / pthread_setaffinity_np for CPU pinning
//   - mbind / set_mempolicy for NUMA memory binding
//   - Physical-core detection via /sys/devices/system/cpu/topology

#include "numa-affinity.h"

#include <sched.h>
#include <pthread.h>
#include <unistd.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <errno.h>
#include <sys/mman.h>
#if defined(LLAMA_HAVE_LIBNUMA)
#include <numa.h>
#include <numaif.h>
#endif
#include <vector>
#include <string>
#include <algorithm>
#include <fstream>
#include <sstream>
#include <iostream>
#include <thread>
#include <mutex>
#include <dirent.h>

// ---------------------------------------------------------------------------
// Internal helpers: file reading
// ---------------------------------------------------------------------------

static std::string read_sysfs(const std::string & path) {
    std::ifstream f(path);
    if (!f.is_open()) return "";
    std::string line;
    std::getline(f, line);
    return line;
}

static int read_sysfs_int(const char * path, int default_val = -1) {
    std::string s = read_sysfs(path);
    if (s.empty()) return default_val;
    // Trim whitespace
    size_t start = s.find_first_not_of(" \t\r\n");
    size_t end = s.find_last_not_of(" \t\r\n");
    if (start == std::string::npos || end == std::string::npos) return default_val;
    try {
        return std::stoi(s.substr(start, end - start + 1));
    } catch (...) {
        return default_val;
    }
}

// ---------------------------------------------------------------------------
// CPU mask utilities
// ---------------------------------------------------------------------------

void llama_cpu_mask_clear(llama_cpu_mask_t * mask) {
    memset(mask->bits, 0, sizeof(mask->bits));
}

void llama_cpu_mask_set(llama_cpu_mask_t * mask, int cpu) {
    if (cpu < 0 || cpu >= LLAMA_NUMA_MAX_CPUS) return;
    mask->bits[cpu / 64] |= (1ULL << (cpu % 64));
}

void llama_cpu_mask_clear_bit(llama_cpu_mask_t * mask, int cpu) {
    if (cpu < 0 || cpu >= LLAMA_NUMA_MAX_CPUS) return;
    mask->bits[cpu / 64] &= ~(1ULL << (cpu % 64));
}

bool llama_cpu_mask_test(const llama_cpu_mask_t * mask, int cpu) {
    if (cpu < 0 || cpu >= LLAMA_NUMA_MAX_CPUS) return false;
    return (mask->bits[cpu / 64] & (1ULL << (cpu % 64))) != 0;
}

void llama_cpu_mask_copy(llama_cpu_mask_t * dst, const llama_cpu_mask_t * src) {
    memcpy(dst->bits, src->bits, sizeof(dst->bits));
}

void llama_cpu_mask_and(llama_cpu_mask_t * dst, const llama_cpu_mask_t * src) {
    for (int i = 0; i < (int)(sizeof(dst->bits) / sizeof(dst->bits[0])); i++) {
        dst->bits[i] &= src->bits[i];
    }
}

int llama_cpu_mask_count(const llama_cpu_mask_t * mask) {
    int count = 0;
    for (int i = 0; i < LLAMA_NUMA_MAX_CPUS; i++) {
        if (llama_cpu_mask_test(mask, i)) count++;
    }
    return count;
}

int llama_cpu_mask_nth(const llama_cpu_mask_t * mask, int n) {
    int count = 0;
    for (int i = 0; i < LLAMA_NUMA_MAX_CPUS; i++) {
        if (llama_cpu_mask_test(mask, i)) {
            if (count == n) return i;
            count++;
        }
    }
    return -1;
}

void llama_cpu_mask_from_numa_node(llama_cpu_mask_t * mask, const llama_cpu_topology * topo, int node) {
    llama_cpu_mask_clear(mask);
    if (node < 0 || node >= topo->n_numa_nodes) return;
    llama_cpu_mask_copy(mask, &topo->node_cpus[node]);
}

// Detect physical cores by checking topology/core_id vs thread_siblings_list.
void llama_cpu_mask_physical_cores(llama_cpu_mask_t * mask, const llama_cpu_topology * topo) {
    llama_cpu_mask_clear(mask);
    // Build a set of (socket_id, core_id) and pick the first thread for each.
    std::vector<std::pair<int, int>> seen_cores;
    seen_cores.reserve(LLAMA_NUMA_MAX_CPUS);

    for (int cpu = 0; cpu < LLAMA_NUMA_MAX_CPUS; cpu++) {
        // Check if this CPU is in any node
        bool in_any = false;
        for (int n = 0; n < topo->n_numa_nodes; n++) {
            if (llama_cpu_mask_test(&topo->node_cpus[n], cpu)) {
                in_any = true;
                break;
            }
        }
        if (!in_any) continue;

        std::string path = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/core_id";
        int core_id = read_sysfs_int(path.c_str(), -1);
        path = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/physical_package_id";
        int socket_id = read_sysfs_int(path.c_str(), -1);
        if (core_id < 0 || socket_id < 0) continue;

        // Check if this (socket, core) was already seen
        bool seen = false;
        for (const auto & p : seen_cores) {
            if (p.first == socket_id && p.second == core_id) {
                seen = true;
                break;
            }
        }
        if (!seen) {
            seen_cores.push_back({socket_id, core_id});
            llama_cpu_mask_set(mask, cpu);
        }
    }
}

void llama_cpu_mask_for_pool(llama_cpu_mask_t * mask,
                             llama_cpu_pool_role role,
                             llama_cpu_policy policy,
                             const llama_cpu_topology * topo,
                             int n_threads,
                             int preferred_numa_node) {
    llama_cpu_mask_clear(mask);

    if (policy == LLAMA_CPU_POLICY_NONE) {
        // Leave empty; caller will use default affinity
        return;
    }

    // Start with all available CPUs
    llama_cpu_mask_t all_cpus;
    llama_cpu_mask_clear(&all_cpus);
    for (int n = 0; n < topo->n_numa_nodes; n++) {
        for (int cpu = 0; cpu < LLAMA_NUMA_MAX_CPUS; cpu++) {
            if (llama_cpu_mask_test(&topo->node_cpus[n], cpu)) {
                llama_cpu_mask_set(&all_cpus, cpu);
            }
        }
    }

    llama_cpu_mask_t candidate = all_cpus;

    // If physical-core policy, restrict to physical cores
    if (policy == LLAMA_CPU_POLICY_PHYSICAL) {
        llama_cpu_mask_physical_cores(&candidate, topo);
    }

    // If NUMA-local policy, restrict to preferred NUMA node
    if ((policy == LLAMA_CPU_POLICY_NUMA_LOCAL || policy == LLAMA_CPU_POLICY_NUMA_BIND)
        && preferred_numa_node >= 0 && preferred_numa_node < topo->n_numa_nodes) {
        llama_cpu_mask_from_numa_node(&candidate, topo, preferred_numa_node);
    }

    // Assign n_threads from candidate mask, spread evenly
    int assigned = 0;
    int stride = std::max(1, llama_cpu_mask_count(&candidate) / std::max(1, n_threads));
    for (int cpu = 0; cpu < LLAMA_NUMA_MAX_CPUS && assigned < n_threads; cpu++) {
        if (llama_cpu_mask_test(&candidate, cpu) && (assigned % stride == 0 || assigned == n_threads - 1)) {
            llama_cpu_mask_set(mask, cpu);
            assigned++;
        }
    }
    // Fill remaining if stride left gaps
    for (int cpu = 0; cpu < LLAMA_NUMA_MAX_CPUS && assigned < n_threads; cpu++) {
        if (llama_cpu_mask_test(&candidate, cpu) && !llama_cpu_mask_test(mask, cpu)) {
            llama_cpu_mask_set(mask, cpu);
            assigned++;
        }
    }
}

void llama_cpu_mask_to_cpuset(const llama_cpu_mask_t * mask, cpu_set_t * cpuset) {
    CPU_ZERO(cpuset);
    for (int cpu = 0; cpu < LLAMA_NUMA_MAX_CPUS && cpu < CPU_SETSIZE; cpu++) {
        if (llama_cpu_mask_test(mask, cpu)) {
            CPU_SET(cpu, cpuset);
        }
    }
}

void llama_cpu_mask_from_cpuset(llama_cpu_mask_t * mask, const cpu_set_t * cpuset) {
    llama_cpu_mask_clear(mask);
    for (int cpu = 0; cpu < LLAMA_NUMA_MAX_CPUS && cpu < CPU_SETSIZE; cpu++) {
        if (CPU_ISSET(cpu, cpuset)) {
            llama_cpu_mask_set(mask, cpu);
        }
    }
}

// ---------------------------------------------------------------------------
// Thread affinity
// ---------------------------------------------------------------------------

int llama_cpu_set_affinity_current(const llama_cpu_mask_t * mask) {
    cpu_set_t cpuset;
    llama_cpu_mask_to_cpuset(mask, &cpuset);
    return pthread_setaffinity_np(pthread_self(), sizeof(cpuset), &cpuset);
}

int llama_cpu_set_affinity_thread(pthread_t thread, const llama_cpu_mask_t * mask) {
    cpu_set_t cpuset;
    llama_cpu_mask_to_cpuset(mask, &cpuset);
    return pthread_setaffinity_np(thread, sizeof(cpuset), &cpuset);
}

int llama_cpu_set_affinity_process(const llama_cpu_mask_t * mask) {
    cpu_set_t cpuset;
    llama_cpu_mask_to_cpuset(mask, &cpuset);
    return sched_setaffinity(0, sizeof(cpuset), &cpuset);
}

// ---------------------------------------------------------------------------
// Memory binding
// ---------------------------------------------------------------------------

int llama_cpu_set_mempolicy_interleave(const int * nodes, size_t n_nodes) {
#if defined(LLAMA_HAVE_LIBNUMA)
    if (!nodes || n_nodes == 0) return -1;

    int highest_node = -1;
    for (size_t i = 0; i < n_nodes; ++i) {
        if (nodes[i] < 0) return -1;
        highest_node = std::max(highest_node, nodes[i]);
    }
    if (highest_node < 0) return -1;

    constexpr size_t BITS_PER_WORD = sizeof(unsigned long) * 8;
    const size_t n_words = (static_cast<size_t>(highest_node) + BITS_PER_WORD) / BITS_PER_WORD;
    std::vector<unsigned long> nodemask(n_words, 0);
    for (size_t i = 0; i < n_nodes; ++i) {
        const size_t node = static_cast<size_t>(nodes[i]);
        nodemask[node / BITS_PER_WORD] |= 1UL << (node % BITS_PER_WORD);
    }
    return set_mempolicy(MPOL_INTERLEAVE, nodemask.data(),
                         static_cast<unsigned long>(highest_node + 1));
#else
    (void) nodes; (void) n_nodes;
    errno = ENOSYS;
    return -1;
#endif
}

int llama_cpu_set_mempolicy_prefer(int numa_node) {
#if defined(LLAMA_HAVE_LIBNUMA)
    if (numa_node < 0) return -1;
    const size_t bits = sizeof(unsigned long) * 8;
    if (static_cast<size_t>(numa_node) >= bits) { errno = EINVAL; return -1; }
    unsigned long nodemask = (1UL << numa_node);
    return set_mempolicy(MPOL_PREFERRED, &nodemask, numa_node + 1);
#else
    (void) numa_node;
    errno = ENOSYS;
    return -1;
#endif
}

int llama_cpu_set_mempolicy_default(void) {
#if defined(LLAMA_HAVE_LIBNUMA)
    return set_mempolicy(MPOL_DEFAULT, NULL, 0);
#else
    return 0;
#endif
}

int llama_cpu_mbind(void * addr, size_t len, int numa_node) {
#if defined(LLAMA_HAVE_LIBNUMA)
    if (!addr || len == 0 || numa_node < 0) return -1;
    const size_t bits = sizeof(unsigned long) * 8;
    if (static_cast<size_t>(numa_node) >= bits) { errno = EINVAL; return -1; }
    unsigned long nodemask = (1UL << numa_node);
    return mbind(addr, len, MPOL_BIND, &nodemask, numa_node + 1, 0);
#else
    (void) addr; (void) len; (void) numa_node;
    errno = ENOSYS;
    return -1;
#endif
}

void * llama_cpu_alloc_numa(size_t size, int numa_node) {
    if (size == 0) return nullptr;
    const long ps = sysconf(_SC_PAGESIZE);
    const size_t page = ps > 0 ? static_cast<size_t>(ps) : 4096u;
    const size_t rounded = ((size + page - 1) / page) * page;
    void * ptr = nullptr;
    if (posix_memalign(&ptr, page, rounded) != 0) return nullptr;
#if defined(LLAMA_HAVE_LIBNUMA)
    if (numa_node >= 0 && llama_cpu_mbind(ptr, rounded, numa_node) != 0) {
        fprintf(stderr, "llama_cpu_alloc_numa: mbind failed for node %d: %s\n",
                numa_node, strerror(errno));
    }
#else
    (void) numa_node;
#endif
    return ptr;
}

void llama_cpu_free_numa(void * ptr) {
    free(ptr);
}

// ---------------------------------------------------------------------------
// Pre-touch
// ---------------------------------------------------------------------------

int llama_cpu_pretouch(void * addr, size_t len) {
    if (!addr || len == 0) return 0;
    char * p = (char *)addr;
    size_t page_size = sysconf(_SC_PAGESIZE);
    size_t touched = 0;
    while (touched < len) {
        size_t chunk = std::min(page_size, len - touched);
        volatile char * vp = (volatile char *)(p + touched);
        for (size_t i = 0; i < chunk; i++) {
            vp[i] = 0;
        }
        touched += chunk;
    }
    return 0;
}

int llama_cpu_pretouch_parallel(void * addr, size_t len, int n_threads) {
    if (!addr || len == 0 || n_threads <= 0) {
        return llama_cpu_pretouch(addr, len);
    }
    // Simple parallel pre-touch: split region among threads
    // Caller is expected to have set affinity before calling.
    size_t page_size = sysconf(_SC_PAGESIZE);
    size_t chunk_size = (len / n_threads + page_size - 1) & ~(page_size - 1);
    char * base = (char *)addr;

    std::vector<std::thread> threads;
    threads.reserve(n_threads);

    for (int t = 0; t < n_threads; t++) {
        size_t start = (size_t)t * chunk_size;
        size_t end = std::min(start + chunk_size, len);
        if (start >= len) break;
        threads.emplace_back([base, start, end, page_size]() {
            char * p = base + start;
            size_t touched = start;
            while (touched < end) {
                size_t chunk = std::min(page_size, end - touched);
                volatile char * vp = (volatile char *)(p + (touched - start));
                for (size_t i = 0; i < chunk; i++) {
                    vp[i] = 0;
                }
                touched += chunk;
            }
        });
    }

    for (auto & th : threads) {
        th.join();
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Topology detection
// ---------------------------------------------------------------------------

// Helper: parse cpulist string into a mask
static void parse_cpulist(const std::string & cpulist, llama_cpu_mask_t * mask) {
    llama_cpu_mask_clear(mask);
    std::istringstream iss(cpulist);
    std::string token;
    while (std::getline(iss, token, ',')) {
        size_t d = token.find('-');
        if (d != std::string::npos) {
            int cs = std::stoi(token.substr(0, d));
            int ce = std::stoi(token.substr(d + 1));
            for (int c = cs; c <= ce && c < LLAMA_NUMA_MAX_CPUS; c++) {
                llama_cpu_mask_set(mask, c);
            }
        } else {
            int c = std::stoi(token);
            if (c >= 0 && c < LLAMA_NUMA_MAX_CPUS) {
                llama_cpu_mask_set(mask, c);
            }
        }
    }
}

// Helper: sync flat-array layout from mask-based layout
static void sync_flat_layout(llama_cpu_topology * topo) {
    topo->n_nodes = topo->n_numa_nodes;
    topo->valid = topo->n_numa_nodes > 0;

    for (int n = 0; n < topo->n_numa_nodes; n++) {
        topo->cpus_per_node[n] = llama_cpu_mask_count(&topo->node_cpus[n]);
        topo->mem_per_node[n] = topo->node_mem[n];
        int idx = 0;
        for (int cpu = 0; cpu < LLAMA_NUMA_MAX_CPUS && idx < LLAMA_NUMA_MAX_CPUS; cpu++) {
            if (llama_cpu_mask_test(&topo->node_cpus[n], cpu)) {
                topo->cpu_ids[n][idx++] = cpu;
            }
        }
    }

    // Build GPU groupings per NUMA node
    for (int n = 0; n < topo->n_numa_nodes; n++) {
        topo->gpus[n].n_gpus = 0;
    }
    for (int g = 0; g < topo->n_gpus && topo->gpu_numa_node[g] >= 0; g++) {
        int node = topo->gpu_numa_node[g];
        if (node >= 0 && node < LLAMA_NUMA_MAX_NODES && topo->gpus[node].n_gpus < LLAMA_NUMA_MAX_NODES) {
            topo->gpus[node].gpu_ids[topo->gpus[node].n_gpus++] = g;
        }
    }
}

int llama_cpu_topology_detect(llama_cpu_topology * topo) {
    if (!topo) return -1;
    memset(topo, 0, sizeof(*topo));

    topo->n_logical_cpus = sysconf(_SC_NPROCESSORS_ONLN);
    if (topo->n_logical_cpus <= 0) {
        topo->n_logical_cpus = 1;
    }

    // Detect NUMA nodes from /sys/devices/system/node
    std::string node_dir = "/sys/devices/system/node";
    std::ifstream node_list(node_dir + "/node");
    topo->numa_available = false;

    if (node_list.is_open()) {
        std::string line;
        std::getline(node_list, line);
        // Parse "node 0-7" or similar
        std::istringstream iss(line);
        std::string token;
        while (iss >> token) {
            if (token == "node") {
                std::string range;
                iss >> range;
                size_t dash = range.find('-');
                if (dash != std::string::npos) {
                    int start = std::stoi(range.substr(0, dash));
                    int end = std::stoi(range.substr(dash + 1));
                    for (int n = start; n <= end && topo->n_numa_nodes < LLAMA_NUMA_MAX_NODES; n++) {
                        llama_cpu_mask_clear(&topo->node_cpus[n]);
                        topo->node_mem[n] = 0;

                        // Read CPUs for this node
                        std::string cpu_path = node_dir + "/node" + std::to_string(n) + "/cpulist";
                        std::string cpulist = read_sysfs(cpu_path.c_str());
                        parse_cpulist(cpulist, &topo->node_cpus[n]);

                        // Read memory info
                        std::string mem_path = node_dir + "/node" + std::to_string(n) + "/meminfo";
                        std::ifstream mem(mem_path);
                        if (mem.is_open()) {
                            std::string mline;
                            while (std::getline(mem, mline)) {
                                if (mline.find("MemTotal:") != std::string::npos) {
                                    size_t start = mline.find_first_of("0123456789");
                                    if (start != std::string::npos) {
                                        topo->node_mem[n] = std::stoull(mline.substr(start)) * 1024;
                                    }
                                }
                            }
                        }

                        topo->n_numa_nodes++;
                    }
                } else {
                    int n = std::stoi(range);
                    if (topo->n_numa_nodes < LLAMA_NUMA_MAX_NODES) {
                        llama_cpu_mask_clear(&topo->node_cpus[n]);
                        topo->node_mem[n] = 0;

                        std::string cpu_path = node_dir + "/node" + std::to_string(n) + "/cpulist";
                        std::string cpulist = read_sysfs(cpu_path.c_str());
                        parse_cpulist(cpulist, &topo->node_cpus[n]);

                        std::string mem_path = node_dir + "/node" + std::to_string(n) + "/meminfo";
                        std::ifstream mem(mem_path);
                        if (mem.is_open()) {
                            std::string mline;
                            while (std::getline(mem, mline)) {
                                if (mline.find("MemTotal:") != std::string::npos) {
                                    size_t start = mline.find_first_of("0123456789");
                                    if (start != std::string::npos) {
                                        topo->node_mem[n] = std::stoull(mline.substr(start)) * 1024;
                                    }
                                }
                            }
                        }

                        topo->n_numa_nodes++;
                    }
                }
            }
        }
        topo->numa_available = (topo->n_numa_nodes > 1);
    }

    // Fallback: single node with all CPUs
    if (topo->n_numa_nodes == 0) {
        topo->n_numa_nodes = 1;
        llama_cpu_mask_clear(&topo->node_cpus[0]);
        for (int cpu = 0; cpu < topo->n_logical_cpus && cpu < LLAMA_NUMA_MAX_CPUS; cpu++) {
            llama_cpu_mask_set(&topo->node_cpus[0], cpu);
        }
        topo->node_mem[0] = (size_t)sysconf(_SC_PHYS_PAGES) * (size_t)sysconf(_SC_PAGESIZE);
    }

    // Detect physical cores
    topo->n_physical_cores = 0;
    std::vector<std::pair<int, int>> seen_cores;
    for (int cpu = 0; cpu < topo->n_logical_cpus && cpu < LLAMA_NUMA_MAX_CPUS; cpu++) {
        std::string path = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/core_id";
        int core_id = read_sysfs_int(path.c_str(), -1);
        path = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/physical_package_id";
        int socket_id = read_sysfs_int(path.c_str(), -1);
        if (core_id < 0 || socket_id < 0) {
            topo->n_physical_cores = topo->n_logical_cpus;
            topo->is_hybrid = false;
            break;
        }
        bool seen = false;
        for (const auto & p : seen_cores) {
            if (p.first == socket_id && p.second == core_id) {
                seen = true;
                break;
            }
        }
        if (!seen) {
            seen_cores.push_back({socket_id, core_id});
            topo->n_physical_cores++;
        }
    }

    // Detect hybrid CPU (Intel P/E cores)
    topo->is_hybrid = false;
    std::string cpu_type = read_sysfs("/sys/devices/system/cpu/cpu0/topology/core_type");
    for (int cpu = 1; cpu < topo->n_logical_cpus && cpu < LLAMA_NUMA_MAX_CPUS; cpu++) {
        std::string other_type = read_sysfs("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/core_type");
        if (!other_type.empty() && cpu_type != other_type) {
            topo->is_hybrid = true;
            break;
        }
    }

    // Detect GPU-to-NUMA mapping via PCI topology (called separately via llama_cpu_detect_gpu_mapping)
    // Initialize to -1
    for (int g = 0; g < LLAMA_NUMA_MAX_NODES; g++) {
        topo->gpu_numa_node[g] = -1;
        topo->gpu_pci_path[g][0] = '\0';
    }
    topo->n_gpus = 0;

    // Sync flat-array layout
    sync_flat_layout(topo);

    return 0;
}

// Compatibility wrapper
int llama_cpu_detect_topology(llama_cpu_topology * topo) {
    return llama_cpu_topology_detect(topo);
}

// Detect GPU-to-NUMA mapping via PCI topology
int llama_cpu_detect_gpu_mapping(llama_cpu_topology * topo) {
    if (!topo) return -1;

    topo->n_gpus = 0;
    for (int g = 0; g < LLAMA_NUMA_MAX_NODES; g++) {
        topo->gpu_numa_node[g] = -1;
        topo->gpu_pci_path[g][0] = '\0';
    }

    // Scan /sys/bus/pci/devices for GPUs
    DIR * pci_dir = opendir("/sys/bus/pci/devices");
    if (!pci_dir) return -1;

    struct dirent * entry;
    while ((entry = readdir(pci_dir)) != NULL && topo->n_gpus < LLAMA_NUMA_MAX_NODES) {
        if (entry->d_name[0] == '.') continue;
        std::string dev_path = "/sys/bus/pci/devices/" + std::string(entry->d_name);

        std::string class_str = read_sysfs(dev_path + "/class");
        if (class_str.empty()) continue;
        int pci_class = std::stoi(class_str, nullptr, 16);
        if ((pci_class & 0xff00) != 0x0300) continue; // Not a display/3D controller

        // Get NUMA node
        int numa_node = read_sysfs_int((dev_path + "/numa_node").c_str(), -1);

        // Get PCI address
        char pci_addr[64];
        snprintf(pci_addr, sizeof(pci_addr), "%s", entry->d_name);

        if (topo->n_gpus < LLAMA_NUMA_MAX_NODES) {
            topo->gpu_numa_node[topo->n_gpus] = numa_node;
            strncpy(topo->gpu_pci_path[topo->n_gpus], pci_addr, sizeof(topo->gpu_pci_path[topo->n_gpus]) - 1);
            topo->n_gpus++;
        }
    }
    closedir(pci_dir);

    // Sync flat-array layout after GPU detection
    sync_flat_layout(topo);

    return 0;
}

bool llama_cpu_is_numa(const llama_cpu_topology * topo) {
    return topo && topo->numa_available && topo->n_numa_nodes > 1;
}

int llama_cpu_gpu_numa_node(const llama_cpu_topology * topo, int gpu_id) {
    if (!topo || gpu_id < 0 || gpu_id >= topo->n_gpus) return -1;
    return topo->gpu_numa_node[gpu_id];
}

int llama_cpu_current_numa_node(void) {
    int cpu = sched_getcpu();
    if (cpu < 0) return -1;
    // Read /sys/devices/system/cpu/cpuX/topology/numa_node
    std::string path = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/numa_node";
    return read_sysfs_int(path.c_str(), 0);
}

// ---------------------------------------------------------------------------
// CPU pool management
// ---------------------------------------------------------------------------

struct llama_cpu_pool {
    llama_cpu_pool_config cfg;
    llama_cpu_policy policy;
    std::vector<pthread_t> threads;
    bool owns_threads;
};

llama_cpu_pool_t * llama_cpu_pool_create(const llama_cpu_pool_config * cfg,
                                         llama_cpu_policy policy,
                                         const llama_cpu_topology * topo) {
    if (!cfg || !topo) return nullptr;

    llama_cpu_pool_t * pool = new llama_cpu_pool_t{};
    pool->cfg = *cfg;
    pool->policy = policy;
    pool->owns_threads = false;

    // Build mask if not already set
    if (!pool->cfg.mask_valid) {
        llama_cpu_mask_for_pool(&pool->cfg.mask,
                                pool->cfg.role,
                                policy,
                                topo,
                                pool->cfg.n_threads,
                                pool->cfg.numa_node);
        pool->cfg.mask_valid = true;
    }

    // If NUMA-local-bind policy, set memory policy for this pool's NUMA node
    if ((policy == LLAMA_CPU_POLICY_NUMA_BIND) && pool->cfg.numa_node >= 0) {
        llama_cpu_set_mempolicy_prefer(pool->cfg.numa_node);
    }

    return pool;
}

void llama_cpu_pool_destroy(llama_cpu_pool_t * pool) {
    if (!pool) return;
    if (pool->owns_threads) {
        for (auto & t : pool->threads) {
            pthread_cancel(t);
            pthread_join(t, nullptr);
        }
    }
    // Reset memory policy
    llama_cpu_set_mempolicy_default();
    delete pool;
}

int llama_cpu_pool_n_threads(const llama_cpu_pool_t * pool) {
    if (!pool) return 0;
    return pool->cfg.n_threads;
}

const llama_cpu_mask_t * llama_cpu_pool_mask(const llama_cpu_pool_t * pool) {
    if (!pool) return nullptr;
    return &pool->cfg.mask;
}

int llama_cpu_pool_numa_node(const llama_cpu_pool_t * pool) {
    if (!pool) return -1;
    return pool->cfg.numa_node;
}

// ---------------------------------------------------------------------------
// Configuration helpers
// ---------------------------------------------------------------------------

llama_cpu_policy llama_cpu_policy_from_str(const char * s) {
    if (!s) return LLAMA_CPU_POLICY_NONE;
    if (strcmp(s, "none") == 0) return LLAMA_CPU_POLICY_NONE;
    if (strcmp(s, "physical") == 0 || strcmp(s, "physical-core") == 0) return LLAMA_CPU_POLICY_PHYSICAL;
    if (strcmp(s, "numa-local") == 0) return LLAMA_CPU_POLICY_NUMA_LOCAL;
    if (strcmp(s, "numa-local-bind") == 0) return LLAMA_CPU_POLICY_NUMA_BIND;
    return LLAMA_CPU_POLICY_NONE;
}

const char * llama_cpu_policy_to_str(llama_cpu_policy policy) {
    switch (policy) {
        case LLAMA_CPU_POLICY_NONE: return "none";
        case LLAMA_CPU_POLICY_PHYSICAL: return "physical-core";
        case LLAMA_CPU_POLICY_NUMA_LOCAL: return "numa-local";
        case LLAMA_CPU_POLICY_NUMA_BIND: return "numa-local-bind";
        default: return "unknown";
    }
}

static int env_int(const char * name, int default_val) {
    const char * v = getenv(name);
    if (!v || !*v) return default_val;
    try {
        return std::stoi(v);
    } catch (...) {
        return default_val;
    }
}

void llama_cpu_load_env_config(llama_cpu_pool_config pools[LLAMA_CPU_POOL_COUNT]) {
    if (!pools) return;

    int n_logical = sysconf(_SC_NPROCESSORS_ONLN);
    if (n_logical <= 0) n_logical = 4;

    for (int i = 0; i < LLAMA_CPU_POOL_COUNT; i++) {
        pools[i].role = (llama_cpu_pool_role)i;
        pools[i].n_threads = n_logical / 2; // Default: half of available
        llama_cpu_mask_clear(&pools[i].mask);
        pools[i].mask_valid = false;
        pools[i].numa_node = -1;
    }

    // Per-pool thread counts from environment
    pools[LLAMA_CPU_POOL_DECODE_MOE].n_threads = env_int("LLAMA_CPU_THREADS_DECODE_MOE", n_logical / 4);
    pools[LLAMA_CPU_POOL_PREFILL_MOE].n_threads = env_int("LLAMA_CPU_THREADS_PREFILL_MOE", n_logical / 2);
    pools[LLAMA_CPU_POOL_H2D_STAGING].n_threads = env_int("LLAMA_CPU_THREADS_H2D", 2);
    pools[LLAMA_CPU_POOL_GENERAL].n_threads = env_int("LLAMA_CPU_THREADS_GENERAL", n_logical / 4);
}

void llama_cpu_topology_print(const llama_cpu_topology * topo) {
    if (!topo) return;

    fprintf(stderr, "=== CPU Topology ===\n");
    fprintf(stderr, "Logical CPUs: %d\n", topo->n_logical_cpus);
    fprintf(stderr, "Physical cores: %d\n", topo->n_physical_cores);
    fprintf(stderr, "NUMA nodes: %d (available: %s)\n", topo->n_numa_nodes,
            topo->numa_available ? "yes" : "no");
    fprintf(stderr, "Hybrid CPU: %s\n", topo->is_hybrid ? "yes" : "no");

    for (int n = 0; n < topo->n_numa_nodes; n++) {
        fprintf(stderr, "  Node %d: CPUs ", n);
        bool first = true;
        for (int cpu = 0; cpu < LLAMA_NUMA_MAX_CPUS; cpu++) {
            if (llama_cpu_mask_test(&topo->node_cpus[n], cpu)) {
                if (!first) fprintf(stderr, ",");
                fprintf(stderr, "%d", cpu);
                first = false;
            }
        }
        fprintf(stderr, " | Mem: %.0f GB\n",
                topo->node_mem[n] / (1024.0 * 1024.0 * 1024.0));
    }

    if (topo->n_gpus > 0) {
        fprintf(stderr, "GPU-NUMA mappings:\n");
        for (int g = 0; g < topo->n_gpus; g++) {
            fprintf(stderr, "  GPU %d (%s) -> NUMA node %d\n",
                    g,
                    topo->gpu_pci_path[g],
                    topo->gpu_numa_node[g]);
        }
    }
    fprintf(stderr, "===================\n");
}
