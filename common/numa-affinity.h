// numa-affinity.h — NUMA topology, CPU thread pools, and memory binding for mixed MoE inference.
//
// Provides:
//   - Distinct CPU thread pools: decode MoE, prefill MoE, H2D staging, general compute
//   - GPU-to-NUMA-node mapping from PCI topology (/sys/bus/pci/devices)
//   - Linux primitives: sched_setaffinity, pthread_setaffinity_np, mbind, set_mempolicy
//   - NUMA-local allocation helpers for CPU-resident expert pages
//   - Pre-touch / memory initialization utilities

#pragma once

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <string.h>
#include <sys/types.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <sched.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

// Maximum supported NUMA nodes and CPUs (tunable)
#define LLAMA_NUMA_MAX_NODES 16
#define LLAMA_NUMA_MAX_CPUS  512

// CPU pool roles for MoE workloads
typedef enum {
    LLAMA_CPU_POOL_DECODE_MOE = 0,   // Decode-phase CPU MoE execution
    LLAMA_CPU_POOL_PREFILL_MOE,      // Prefill-phase CPU MoE execution
    LLAMA_CPU_POOL_H2D_STAGING,      // Host-to-device staging / prefetch
    LLAMA_CPU_POOL_GENERAL,          // General llama compute (non-MoE)
    LLAMA_CPU_POOL_COUNT
} llama_cpu_pool_role;

// CPU affinity / topology policy (for benchmarking)
typedef enum {
    LLAMA_CPU_POLICY_NONE = 0,           // No affinity; inherit process default
    LLAMA_CPU_POLICY_PHYSICAL,           // Pin to physical cores only (no SMT sharing)
    LLAMA_CPU_POLICY_NUMA_LOCAL,         // NUMA-local affinity per pool
    LLAMA_CPU_POLICY_NUMA_BIND           // NUMA-local affinity + memory binding (mbind)
} llama_cpu_policy;

// Per-CPUs mask (bitmask style, like cpumask_t)
typedef struct {
    uint64_t bits[LLAMA_NUMA_MAX_CPUS / 64];
} llama_cpu_mask_t;

// Per-pool configuration
typedef struct {
    llama_cpu_pool_role role;
    int                 n_threads;
    llama_cpu_mask_t    mask;
    bool                mask_valid;
    int                 numa_node;   // Preferred NUMA node (-1 = any)
} llama_cpu_pool_config;

// GPU group on a NUMA node (for llama-expert-tier.cpp compatibility)
typedef struct {
    int n_gpus;
    int gpu_ids[LLAMA_NUMA_MAX_NODES];
} llama_cpu_node_gpus;

// Topology descriptor (dual layout: mask-based + flat arrays for compatibility)
typedef struct {
    // Mask-based layout (preferred API)
    int n_numa_nodes;
    llama_cpu_mask_t node_cpus[LLAMA_NUMA_MAX_NODES];  // CPUs per node
    size_t node_mem[LLAMA_NUMA_MAX_NODES];              // Memory per node
    int n_gpus;
    int gpu_numa_node[LLAMA_NUMA_MAX_NODES];            // NUMA node for each GPU
    char gpu_pci_path[LLAMA_NUMA_MAX_NODES][64];
    bool numa_available;
    bool is_hybrid;
    int n_physical_cores;
    int n_logical_cpus;

    // Flat-array layout (llama-expert-tier.cpp compatibility)
    int n_nodes;
    int cpus_per_node[LLAMA_NUMA_MAX_NODES];
    int cpu_ids[LLAMA_NUMA_MAX_NODES][LLAMA_NUMA_MAX_CPUS];
    size_t mem_per_node[LLAMA_NUMA_MAX_NODES];
    llama_cpu_node_gpus gpus[LLAMA_NUMA_MAX_NODES];
    bool valid;
} llama_cpu_topology;

// Pool handle (opaque)
typedef struct llama_cpu_pool llama_cpu_pool_t;

// ---------------------------------------------------------------------------
// Initialization / topology discovery
// ---------------------------------------------------------------------------

// Discover CPU topology: NUMA nodes, physical cores, GPU-NUMA mapping.
// Returns 0 on success, -1 on error.
int llama_cpu_topology_detect(llama_cpu_topology * topo);

// Compatibility wrapper for llama-expert-tier.cpp
int llama_cpu_detect_topology(llama_cpu_topology * topo);

// Detect GPU-to-NUMA mapping via PCI topology.
// Returns 0 on success, -1 on error.
int llama_cpu_detect_gpu_mapping(llama_cpu_topology * topo);

// Check if NUMA is available and meaningful (>1 node detected).
bool llama_cpu_is_numa(const llama_cpu_topology * topo);

// Get NUMA node for a given GPU index.
int llama_cpu_gpu_numa_node(const llama_cpu_topology * topo, int gpu_id);

// Get NUMA node for current thread.
int llama_cpu_current_numa_node(void);

// ---------------------------------------------------------------------------
// CPU mask utilities
// ---------------------------------------------------------------------------

// Initialize an empty mask.
void llama_cpu_mask_clear(llama_cpu_mask_t * mask);

// Set / clear / test bits.
void llama_cpu_mask_set(llama_cpu_mask_t * mask, int cpu);
void llama_cpu_mask_clear_bit(llama_cpu_mask_t * mask, int cpu);
bool llama_cpu_mask_test(const llama_cpu_mask_t * mask, int cpu);

// Copy mask.
void llama_cpu_mask_copy(llama_cpu_mask_t * dst, const llama_cpu_mask_t * src);

// Intersect mask with another mask.
void llama_cpu_mask_and(llama_cpu_mask_t * dst, const llama_cpu_mask_t * src);

// Count set bits.
int llama_cpu_mask_count(const llama_cpu_mask_t * mask);

// Get the nth set bit (0-based index among set bits).
int llama_cpu_mask_nth(const llama_cpu_mask_t * mask, int n);

// Build a mask from a NUMA node's CPUs.
void llama_cpu_mask_from_numa_node(llama_cpu_mask_t * mask, const llama_cpu_topology * topo, int node);

// Build a mask of physical cores only (skip SMT siblings).
void llama_cpu_mask_physical_cores(llama_cpu_mask_t * mask, const llama_cpu_topology * topo);

// Build a mask for a specific pool role, given policy and topology.
void llama_cpu_mask_for_pool(llama_cpu_mask_t * mask,
                             llama_cpu_pool_role role,
                             llama_cpu_policy policy,
                             const llama_cpu_topology * topo,
                             int n_threads,
                             int preferred_numa_node);

// Convert mask to Linux cpu_set_t.
void llama_cpu_mask_to_cpuset(const llama_cpu_mask_t * mask, cpu_set_t * cpuset);

// Convert Linux cpu_set_t to mask.
void llama_cpu_mask_from_cpuset(llama_cpu_mask_t * mask, const cpu_set_t * cpuset);

// ---------------------------------------------------------------------------
// Thread affinity helpers
// ---------------------------------------------------------------------------

// Set affinity of current thread to mask.
int llama_cpu_set_affinity_current(const llama_cpu_mask_t * mask);

// Set affinity of a specific thread.
int llama_cpu_set_affinity_thread(pthread_t thread, const llama_cpu_mask_t * mask);

// Set affinity of current process (affects all threads).
int llama_cpu_set_affinity_process(const llama_cpu_mask_t * mask);

// ---------------------------------------------------------------------------
// Memory binding helpers (mbind / set_mempolicy)
// ---------------------------------------------------------------------------

// Set memory policy for current thread: prefer NUMA node.
int llama_cpu_set_mempolicy_interleave(const int * nodes, size_t maxnode);
int llama_cpu_set_mempolicy_prefer(int numa_node);
int llama_cpu_set_mempolicy_default(void);

// Bind a memory region to a NUMA node (mbind).
int llama_cpu_mbind(void * addr, size_t len, int numa_node);

// Allocate memory bound to a specific NUMA node.
void * llama_cpu_alloc_numa(size_t size, int numa_node);

// Free NUMA-allocated memory (safe to use with regular malloc too).
void llama_cpu_free_numa(void * ptr);

// ---------------------------------------------------------------------------
// Pre-touch / memory initialization
// ---------------------------------------------------------------------------

// Pre-touch (write) a memory region to force page allocation on current NUMA node.
int llama_cpu_pretouch(void * addr, size_t len);

// Pre-touch in parallel using n_threads (caller sets affinity before calling).
int llama_cpu_pretouch_parallel(void * addr, size_t len, int n_threads);

// ---------------------------------------------------------------------------
// CPU pool management
// ---------------------------------------------------------------------------

// Create a CPU pool with given config and policy.
llama_cpu_pool_t * llama_cpu_pool_create(const llama_cpu_pool_config * cfg,
                                         llama_cpu_policy policy,
                                         const llama_cpu_topology * topo);

// Destroy a CPU pool.
void llama_cpu_pool_destroy(llama_cpu_pool_t * pool);

// Get the thread count for a pool.
int llama_cpu_pool_n_threads(const llama_cpu_pool_t * pool);

// Get the mask for a pool.
const llama_cpu_mask_t * llama_cpu_pool_mask(const llama_cpu_pool_t * pool);

// Get the preferred NUMA node for a pool.
int llama_cpu_pool_numa_node(const llama_cpu_pool_t * pool);

// ---------------------------------------------------------------------------
// Configuration from environment / policy
// ---------------------------------------------------------------------------

// Parse CPU policy from string ("none", "physical", "numa-local", "numa-local-bind").
llama_cpu_policy llama_cpu_policy_from_str(const char * s);

// Convert policy to string.
const char * llama_cpu_policy_to_str(llama_cpu_policy policy);

// Load CPU pool configuration from environment variables:
//   LLAMA_CPU_POLICY
//   LLAMA_CPU_THREADS_DECODE_MOE
//   LLAMA_CPU_THREADS_PREFILL_MOE
//   LLAMA_CPU_THREADS_H2D
//   LLAMA_CPU_THREADS_GENERAL
//   LLAMA_CPU_MASK_<ROLE>
void llama_cpu_load_env_config(llama_cpu_pool_config pools[LLAMA_CPU_POOL_COUNT]);

// Print topology summary to stderr.
void llama_cpu_topology_print(const llama_cpu_topology * topo);

#ifdef __cplusplus
}
#endif
