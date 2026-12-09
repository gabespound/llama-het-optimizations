# H200 GLM-5.2 production engine — unified patch

This patch is the post-calibration H200 runtime rewrite for the existing GLM-5.2 hybrid GGUF. It is based on the source state after the final calibration measurement patch.

## Production paths implemented

### Prefill

- GPU `mm_ids_helper` routing/compaction. Successful DeepGEMM dispatch does not copy the full top-k ID matrix to CPU and does not CPU-sort it.
- Masked SM90 M-grouped DeepGEMM using exact per-expert counts/bounds.
- Quantized routed weights are processed in bounded contiguous expert tiles (`GGML_CUDA_DEEPGEMM_TILE_GROUPS`, default 32), never by whole-bank promotion.
- Direct CUDA conversion for the GLM hybrid routed formats used by this model: `Q2_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ2_S`, `IQ3_S`, `IQ4_XS` -> raw E4M3 + FP32 128x128 scales. There is no full BF16/FP32 weight intermediate.
- Reusable raw CUDA activation pack/quant/output workspaces in the DeepGEMM adapter. Torch tensors are zero-copy descriptors around preallocated CUDA buffers; the previous `zeros`/`empty`/`index_copy`/`index_select` per-dispatch construction is removed.
- Cold experts use the same bounded masked-DG path during prompt batches: CUDA deduplicates misses, only a compact O(n_expert) miss/count mailbox crosses to the host, host-backed compressed experts enter a two-bank pinned H2D pipeline, route rows are compacted on GPU, DG runs gate/up/down, and results scatter back to their original route slots.
- A rejected DG shape fails over to exact native CUDA quantized math; it does not drop expert output.

### Decode

- Hot routed experts stay compressed in HBM and use native Hopper MMVQ/MMQ.
- Calibrated IQ2_S/IQ3_S/Q2_K MMVQ fusion is enabled on Hopper unless explicitly disabled.
- Cold route IDs are deduplicated on GPU. The full `[token, top-k]` route matrix never crosses D2H and is never host-sorted.
- Only the compact cold expert list/count vector crosses D2H so mmap/host-backed compressed weight addresses can be selected.
- Cold weights use two pinned host/device banks and an independent nonblocking copy stream. DMA for the next tile overlaps CUDA compute for the current tile.
- CPU performs no routed expert GEMM. `LLAMA_EXPERT_CPU_COLD_STRICT=1` makes any historical CPU-cold fallback abort immediately during validation.
- No per-token `cudaMalloc`/`cudaFree` in the steady-state GPU-cold path; workspaces grow to the observed high-water mark and are reused.

### Memory / residency

- Expert H2D staging slots are sized from the maximum *single-layer* expert payload rather than the sum of expert slices across every layer.
- Expert HBM residency is sized from actual free device memory after the normal model/context allocations, with explicit runtime headroom. H100/H200 defaults to at least 24 GiB runtime reserve; `LLAMA_EXPERT_RUNTIME_RESERVE_MB` can override it.
- Destination-bound adaptive promotions copy directly into the selected hot slot and publish residency only after the async transfer completes.
- Decode high cold pressure can request one bounded promotion per layer/graph instead of waiting for the old long warmup/interval.
- Prefill/decode usage counters remain phase-separated so a long prompt does not train the decode cache as if it were decode traffic.

### Dense/shared FP8

- DeepGEMM promotion has peak-memory admission control, so the v1c BF16-temp + persistent-FP8 OOM pattern rejects cleanly.
- Dense FP8/BF16 DeepGEMM remains bounded by the configured persistent promotion budget. GGML F8 storage is never passed to DeepGEMM as if it were raw E4M3.

## Important physical boundary

This patch makes the existing hybrid model's cold expert **execution** GPU-native, but it does not change the bytes stored in the GGUF. The calibration showed that the present routed bank still imposes a PCIe bandwidth ceiling at high decode rates. JLENS-guided routed-down requantization is a separate model-artifact step and is still required for the 100+ tok/s decode target. Runtime code cannot make 1+ GiB/token of compulsory PCIe traffic disappear.

Likewise, GLM-5.2 block-78 MTP/NextN remains a later throughput layer after the base forward path; it is intentionally not used to hide an unresolved expert-bandwidth problem.

## H200 production validation settings

Recommended first validation environment:

```bash
export LLAMA_EXPERT_CPU_COLD_STRICT=1
export LLAMA_EXPERT_GPU_COLD=1
export LLAMA_EXPERT_GPU_COLD_STATS=1
export LLAMA_EXPERT_GPU_COLD_TILE=32
export LLAMA_EXPERT_RUNTIME_RESERVE_MB=24576

export GGML_CUDA_GEMM_BACKEND=deepgemm
export GGML_CUDA_DEEPGEMM_LIBRARY=/opt/llm_serve/llama-wackmall-mixed/build-deepgemm-adapter-h200/libggml-deepgemm.so
export GGML_CUDA_DEEPGEMM_LOG_REJECTS=1
export GGML_CUDA_DEEPGEMM_MOE_PREFILL_MIN_TOKENS=32
export GGML_CUDA_DEEPGEMM_TILE_GROUPS=32
export GGML_CUDA_DEEPGEMM_TILE_MAX_MB=2048
export GGML_CUDA_DEEPGEMM_GROUPED_TRANSIENT=1
export GGML_CUDA_MMVQ_FUSION=1
```

The old `--deepgemm-promote fp8` CLI setting can remain for dense/always-used tensors. Quantized routed prefill is intercepted by the bounded transient tile path and does not perform whole-bank expert promotion.

## Expected validation evidence

A correct H200 run should show:

- `H200 GPU-cold registered ...`
- `DeepGEMM MoE prefill routing active ...`
- DeepGEMM adapter activation/announcement and masked grouped hits
- `H200 GPU-cold stats: ... h2d_mib=...`
- no `CPU-cold execution path is active`
- no `LLAMA_EXPERT_CPU_COLD_STRICT` abort
- no CUDA OOM during routed prefill

For a validation run, keep `GGML_CUDA_DEEPGEMM_LOG_REJECTS=1`; once stable it can be disabled.

## Build contract

The patch was generated against the authoritative source snapshot *after* `h200-calibration-measurement.patch` had been applied. Apply it with `patch -p1` from `/opt/llm_serve/llama-wackmall-mixed` only after a dry run. Then use the existing H200 build profile (`/opt/llm_serve/scripts/build-custom-llama.sh h200`), which preserves the exact CUDA/DeepGEMM/Torch integration already used by the successful calibration build.
