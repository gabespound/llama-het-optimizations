# Repair summary

The damaged archive mixed three incompatible states: the local llama-mixall fork, a newer Furnace/upstream CUDA snapshot, and an incomplete copied source tree. The repair intentionally does **not** rebase the whole project.

## Repaired invariants

1. The custom llama-mixall model/KV/expert APIs remain authoritative.
2. Furnace is a surgical HIP/gfx906 extension, not a replacement CUDA tree.
3. NVIDIA H200/Ada/Ampere builds see Furnace symbols only as no-op stubs.
4. The AMD7 build keeps both gfx906 and gfx1100 code objects.
5. `zen3wide` remains a dynamic CPU variant and does not force itself onto other nodes.
6. Build-local GGML libraries are used during smoke testing.
7. Node builds are separate artifacts from one common source tree.

## Locally validated in the repair environment

A clean CPU/shared-library/dynamic-backend configuration successfully linked:

- `llama-server`
- `llama-cli`
- `llama-bench`
- `llama-quantize`
- `llama-imatrix`
- `llama-perplexity`
- `test-backend-ops`

A separate CPU-all-variants configuration successfully linked `libggml-cpu-zen3wide.so`.

CUDA, HIP and Vulkan hardware compilation/runtime must be executed by the included node scripts on the actual nodes because the repair sandbox does not provide those GPU toolchains/devices.
