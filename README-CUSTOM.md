# llama.cpp - Heterogeneous Inference Runtime

Custom llama.cpp fork with expert tiering, multi-backend optimization, and streaming improvements for heterogeneous hardware inference.

## Overview

This fork extends llama.cpp with:
- **Expert tiering**: CPU/GPU expert weight distribution for MoE models
- **Multi-backend support**: Optimized CUDA, HIP, Vulkan, OpenCL kernels
- **Streaming optimizations**: Enhanced prefill/decode scheduling
- **NUMA affinity**: CPU thread pinning for multi-socket systems
- **DeepGemm integration**: Fast matrix multiplication for H200 GPUs

## Custom Components

### Core Additions
- `src/llama-expert-tier.{h,cpp}` - Expert weight tiering logic
- `src/llama-expert-stager.{h,cpp}` - Expert prefetch staging
- `src/llama-kernel-atlas.{h,cpp}` - Kernel selection atlas
- `common/numa-affinity.{h,cpp}` - NUMA-aware thread binding

### Backend Extensions
- `ggml/include/ggml-expert-cold.h` - Cold expert weight interface
- `ggml/src/ggml-cpu/arch/x86/zen3-wide.h` - Zen3 optimized kernels
- `ggml/src/ggml-cuda/deepgemm-*.{cu,h}` - DeepGemm integration
- `ggml/src/ggml-cuda/repack-gcn.{cu,cuh}` - GCN weight repacking
- `ggml/src/ggml-hip/deepgemm-stubs.cu` - HIP stubs

### Tools & Config
- `tools/deepgemm-adapter/` - DeepGemm adapter tools
- `tools/placement/` - Expert placement tools
- `tools/parser/` - Model parsing tools
- `config/` - Hardware profiles and configurations

## Key Features

### Expert Tiering
Distributes MoE expert weights across CPU and GPU based on:
- Memory bandwidth characteristics
- Expert activation frequency
- Hardware capabilities

Enable with `-cmoe` flag (on by default), disable with `-no-cmoe`.

### NUMA Affinity
Binds CPU threads to NUMA nodes for optimal memory access:
```bash
--numa bind  # Auto-detect and bind
--numa split # Split across nodes
```

### Streaming Optimization
- **ppboost**: Prefill-phase ubatch boosting
- **ubatchboost**: Decode-phase scheduling
- Adaptive batch sizing based on expert distribution

### DeepGemm (CUDA)
Fast matrix multiplication for H200 GPUs with FP8 support:
- Automatic weight promotion to DeepGemm format
- Fallback to standard kernels when unavailable

## Environment Variables

### Expert Tiering
- `LLAMA_EXPERT_ADAPT` - Enable adaptive tiering
- `LLAMA_EXPERT_TRACE` - CSV routing trace output
- `LLAMA_EXPERT_TRACE_BIN` - Binary trace (debug)
- `LLAMA_EXPERT_TRACE_DEBUG` - Debug trace output

### Performance
- `GGML_HET_CPU_CSV` - CPU profiling CSV output
- `GGML_ZEN3_WIDE` - Force Zen3 wide kernels (build-time)

### DeepGemm
- `GGML_CUDA_DEEPGEMM` - Enable DeepGemm kernels

## Build

Standard llama.cpp build with additional dependencies:
```bash
cmake -B build \
  -DGGML_CUDA=ON \
  -DGGML_HIP=OFF \
  -DLLAMA_CURL=ON

cmake --build build --config Release -j
```

For DeepGemm support (CUDA 12.x+):
```bash
cmake -B build -DGGML_CUDA=ON -DGGML_CUDA_DEEPGEMM=ON
```

## Configuration

Hardware profiles in `config/`:
- `cascade-7gpu-profiles.json` - Multi-GPU configurations
- `dense-affinity-matrix.json` - NUMA affinity settings
- `mixall-model-artifacts.json` - Model-specific tuning

## Performance Tuning

### MoE Models
```bash
# Enable expert tiering (default)
-cmoe

# Disable if all experts fit in GPU memory
-no-cmoe

# Tune expert distribution
-ncmoe 20  # Offload 20 experts to CPU
```

### NUMA Systems
```bash
# Bind threads to NUMA nodes
--numa bind

# Specify CPU map
--cpu-range 0-31  # First socket
--cpu-range 32-63 # Second socket
```

### Streaming
```bash
# Prefill boost (larger ubatch during prefill)
-ppboost 512

# Decode ubatch tuning
-ub 256
```

## Architecture

```
┌─────────────────────────────────────────┐
│         llama_model                     │
│  - Expert tiering decisions             │
│  - Weight placement                     │
│  - NUMA affinity                        │
└─────────────────────────────────────────┘
                  ↓
┌─────────────────────────────────────────┐
│      llama_expert_tier                  │
│  - Cold expert detection                │
│  - Prefetch scheduling                  │
│  - Adaptive tiering                     │
└─────────────────────────────────────────┘
                  ↓
┌─────────────────────────────────────────┐
│      Backend Kernels                    │
│  - CUDA (DeepGemm, repack-gcn)          │
│  - CPU (zen3-wide, cold experts)        │
│  - HIP, Vulkan, OpenCL                  │
└─────────────────────────────────────────┘
```

## Limitations

- Expert tiering requires mmap-backed weights
- DeepGemm requires CUDA 12.x+ and H200 GPUs
- NUMA affinity requires libnuma
- Some features are Linux-only

## License

Same as upstream llama.cpp (MIT License)

## Credits

Based on llama.cpp by Georgi Gerganov and contributors.
Custom extensions for heterogeneous inference optimization.
