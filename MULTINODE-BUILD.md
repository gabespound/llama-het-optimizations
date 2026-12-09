# llama-mixall multi-node build matrix

This archive is one source tree with **separate build directories per hardware class**. Do not copy a build directory between nodes. Build from the same source on each node so the CPU ISA, CUDA/HIP toolchain, and loader paths are native to that host.

## First gate on every node

```bash
cd /opt/llm_serve/llama-wackmall-mixed
python3 scripts/validate-multinode-source.py
```

The AMD7 node additionally requires:

```bash
python3 scripts/check-furnace-gfx906.py .
```

The Furnace checker is a source-capability gate only. It does not replace runtime correctness/performance testing on a real Radeon VII.

## H200

```bash
./scripts/build-node.sh h200
./scripts/smoke-node.sh h200
```

Default build: CUDA Hopper target, CUDA only, host-native CPU backend, no HIP/Vulkan/Furnace registration.

Override the CUDA architecture only when the installed toolchain/hardware requires it:

```bash
MIXALL_CUDA_ARCH=90 ./scripts/build-node.sh h200
```

## RTX Ada node

The `rtx4000ada` profile is the generic Ada/sm89 workstation profile; it is also suitable for another RTX Ada board on the node because the GPU ISA is the same class.

```bash
./scripts/build-node.sh rtx4000ada
./scripts/smoke-node.sh rtx4000ada
```

## Local RTX 3080 + RX 9070 XT

```bash
./scripts/build-node.sh desktop-3080-9070xt
./scripts/smoke-node.sh desktop-3080-9070xt
```

This intentionally uses CUDA for the RTX 3080 and Vulkan for the RX 9070 XT. HIP is disabled in this profile so the AMD card does not create a duplicate mixed-backend view and the earlier dynamic-backend registration problem cannot recur here.

## 4x Radeon VII + 3x RX 7900 XTX

```bash
./scripts/build-node.sh amd7
./scripts/smoke-node.sh amd7
```

Default HIP code objects:

```text
gfx906;gfx1100
```

Override only when needed:

```bash
MIXALL_HIP_TARGETS='gfx906;gfx1100' ./scripts/build-node.sh amd7
```

This profile builds HIP + Vulkan plus the dynamic CPU-variant set containing `zen3wide`. `zen3wide` is a Zen-3-tuned paired-AVX2/YMM backend, not literal AVX-512 emulation. Select it only after `scripts/bench-zen3-wide.py` shows a real win for the model/quant/thread count in use.

### Final Furnace gate on the AMD7 node

Pick a small known-good Q4_K and Q6_K GGUF that each fit a Radeon VII, then use the **actual** Radeon VII device string from `--list-devices`:

```bash
VEGA_DEVICE='ROCmN' \
Q4_MODEL=/path/control-Q4_K.gguf \
Q6_MODEL=/path/control-Q6_K.gguf \
BUILD_DIR=$PWD/build-amd7 \
./scripts/smoke-furnace-gfx906.sh
```

The script A/B tests the same binary with Furnace disabled (`GGML_CUDA_REPACK=0`) and enabled/default. Do not call Furnace production-ready until Q4_K and Q6_K correctness and PP/TG are verified on gfx906. Q2/IQ2 GLM expert banks remain on the canonical path.

## Build isolation

Every profile uses a different build directory. Always keep build-local GGML libraries first:

```bash
export LD_LIBRARY_PATH="$PWD/build-PROFILE/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

`scripts/smoke-node.sh` fails if the executable resolves a distro-installed `libggml` instead of the build-local copy.

## Useful overrides

```text
JOBS=N
BUILD_TYPE=Release|RelWithDebInfo
BUILD_DIR=/custom/path
MIXALL_CUDA_ARCH=...
MIXALL_HIP_TARGETS=...
```

## What was repaired in this package

- restored the fork-specific KV-cache family and common cache/build-info sources omitted from the damaged ZIP;
- restored CUDA/HIP files deleted by the broad Furnace import;
- kept the dense layer-affinity and Zen3-WIDE work;
- kept the registry-based CPU feature query so dynamic CPU variants do not require direct `ggml_cpu_has_*` linkage;
- preserved llama-mixall's extended `MUL_MAT_ID` helper ABI in the Furnace port;
- isolated Furnace from NVIDIA builds with non-HIP stubs;
- restored backend event-query compatibility removed by the broad upstream/Furnace sync;
- made libnuma optional while keeping NUMA policy when available;
- added this node-specific build/smoke matrix and a fail-closed structural validator.

## RTX 6000 Ada 48 GB explicit profile

The consolidated package adds an explicit `rtx6000ada` alias so deployment
scripts do not need to pretend the 48 GB card is an RTX 4000 Ada. It is still
SM89, uses CUDA FlashAttention + CUDA graphs, and keeps the host-native CPU
backend so AVX-512/VNNI/BF16 are used when exposed by the Xeon VM.

```bash
./scripts/build-node.sh rtx6000ada
./scripts/smoke-node.sh rtx6000ada
```

## Shared-context preservation gate

Before accepting any future upstream/Bee/ik/TurboQuant sync, run:

```bash
python3 scripts/check-shared-context-groups.py
python3 scripts/validate-multinode-source.py
```

The first gate specifically protects dynamic named shared-context pools,
hidden anchor sequences, request opt-in/opt-out, and anchor-to-lane sequence
copying. A source sync that silently falls back to one global shared prefix is
rejected.
