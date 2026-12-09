# DeepGEMM / FP8 / BF16 integration

This fork contains an optional CUDA DeepGEMM dispatch layer designed for H200/H100-class Hopper deployments while preserving the existing CUDA MMQ, HIP/Furnace, Vulkan, CPU, expert-tier, recurrent-state, and physical shared-context implementations.

## Design invariants

1. DeepGEMM never owns model state, KV state, recurrent state, slots, or shared-context anchors. It is a GEMM execution backend only.
2. All DeepGEMM calls are optional. Missing libraries, unsupported shapes, unsupported dtypes, CUDA graph capture, or memory-budget rejection fall back to the existing ggml CUDA path.
3. Named shared-context groups continue to share physical KV/recurrent state exactly as before. The promoted-weight cache is process-global because model weights are immutable; every lane and every context group reuses the same promoted weight.
4. Quantized GGUF storage remains compact. Q4/Q5/Q6/IQ/MXFP4/NVFP4 weights may be promoted to BF16 or block-scaled E4M3 only after repeated eligible use. No request-local weight duplication is performed.
5. FP8 promotion uses per-128-K scales with the explicit convention `real_weight = fp8_value * scale`. FP8 activation quantization is delegated only to a plugin that advertises `GGML_DG_CAP_FP8_INPUT_QUANT`.
6. Decode-sized matvecs remain on existing low-latency quantized kernels unless runtime thresholds explicitly make them eligible.

## Build

Enable the bridge in the CUDA build:

```bash
cmake -S . -B build-h200 \
  -DGGML_CUDA=ON \
  -DGGML_CUDA_DEEPGEMM=ON \
  -DCMAKE_CUDA_ARCHITECTURES=90 \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-h200 -j"$(nproc)"
```

`GGML_CUDA_DEEPGEMM_LIBRARY=/absolute/path/libggml-deepgemm.so` may be supplied at configure time as a default. Runtime `--deepgemm-library` / `GGML_CUDA_DEEPGEMM_LIBRARY` wins.

The bridge intentionally uses a versioned C ABI (`deepgemm-plugin.h`) rather than linking llama directly to Python/libtorch. An adapter must export `ggml_deepgemm_get_api()` and translate descriptors to the installed DeepGEMM version. This isolates DeepGEMM JIT/API churn from the rest of ggml.

## Runtime

Native BF16/FP8 path:

```bash
./build-h200/bin/llama-server \
  -m MODEL.gguf -ngl all -fa on \
  --cuda-gemm-backend deepgemm \
  --deepgemm-library /opt/deepgemm/libggml-deepgemm.so
```

Compressed backing storage with hot promotion:

```bash
./build-h200/bin/llama-server \
  -m MODEL-Q4_K_M.gguf -ngl all -fa on \
  --cuda-gemm-backend auto \
  --deepgemm-library /opt/deepgemm/libggml-deepgemm.so \
  --deepgemm-promote auto \
  --deepgemm-promote-budget 32768 \
  --deepgemm-promote-after 2 \
  --deepgemm-promote-min-m 8 \
  --deepgemm-promote-jlens /scratch/models/jlens/Model/layer-scores-20prompt.json \
  --deepgemm-promote-jlens-top-k 24
```

To allow auto-promotion to E4M3 on Hopper rather than BF16:

```bash
--deepgemm-promote auto --deepgemm-promote-fp8
```

or force it:

```bash
--deepgemm-promote fp8
```

Recommended initial H200 policy is BF16 promotion for correctness validation, then FP8 promotion after adapter accuracy tests pass.

## Environment equivalents

- `GGML_CUDA_GEMM_BACKEND=auto|native|cublas|deepgemm`
- `GGML_CUDA_DEEPGEMM_LIBRARY=/path/libggml-deepgemm.so`
- `GGML_CUDA_DEEPGEMM_CACHE_DIR=/scratch/deepgemm-cache`
- `GGML_CUDA_DEEPGEMM_SMS=N`
- `GGML_CUDA_DEEPGEMM_TC_UTIL=F`
- `GGML_CUDA_DEEPGEMM_PDL=-1|0|1`
- `GGML_CUDA_DEEPGEMM_MIN_M=N`
- `GGML_CUDA_DEEPGEMM_MIN_N=N`
- `GGML_CUDA_DEEPGEMM_MIN_K=N`
- `GGML_CUDA_DEEPGEMM_PROMOTE=off|auto|bf16|fp8`
- `GGML_CUDA_DEEPGEMM_PROMOTE_BUDGET_MB=MiB`
- `GGML_CUDA_DEEPGEMM_PROMOTE_AFTER=N`
- `GGML_CUDA_DEEPGEMM_PROMOTE_MIN_M=N`
- `GGML_CUDA_DEEPGEMM_PROMOTE_FP8=0|1`
- `GGML_CUDA_DEEPGEMM_PROMOTE_JLENS=/path/layer-scores.json`
- `GGML_CUDA_DEEPGEMM_PROMOTE_JLENS_TOP_K=N`
- `GGML_CUDA_DEEPGEMM_LOG_REJECTS=0|1`

## Promotion behavior

The promotion cache is bounded and append-only for the process lifetime. This is deliberate: evicting a persistent CUDA weight while another server lane can still have an in-flight DeepGEMM kernel would require stream-aware lifetime tracking. Refusing a new promotion when the budget is full is safe and deterministic. Restarting the server clears the cache through CUDA process teardown.

Promotion is skipped while CUDA graph capture is active. Warm the desired shapes before graph capture if persistent promoted weights should be used by captured graphs.

### Dense models

For `M ~= 1`, compact Q4/Q5/Q6 matvec kernels often remain bandwidth-optimal. Promotion is intended primarily for prefill, continuous batching, and multi-lane workloads where M is large enough to amortize Tensor Core GEMM.

### MoE models

`MUL_MAT_ID` sorts tokens by expert as before. DeepGEMM receives the same sorted contiguous layout and host `tokens_per_expert` counts. If the expert tensor is compressed, the entire immutable `[experts,N,K]` tensor can be promoted once and reused by grouped GEMMs. Routing/scatter semantics are unchanged.

## FP8 GGUF types

The fork adds one-byte `GGML_TYPE_F8_E4M3` and `GGML_TYPE_F8_E5M2`, including scalar CPU reference conversion, CUDA conversion support, Python GGUF constants/quants, model-loader ftype reporting, and HF converter output choices.

These raw one-byte types represent the numerical FP8 value itself. Model formats that use external block/tensor scale tensors must preserve those scale tensors and connect them through model-specific graph/loading logic; the loader must never silently assume an omitted external scale is 1. The Qx->FP8 promotion path avoids that ambiguity by generating its own explicit per-128-K scales.

## Validation gates

Before production use, compare against the ordinary CUDA path on the exact deployed model:

- deterministic small GEMM tests for BF16 and E4M3;
- Q4_K/Q5_K/Q6_K promotion vs dequantized BF16 reference;
- dense M = 1,2,4,8,16,32,128,512;
- MoE grouped M distributions representative of decode and prefill;
- prompt/decode logits within expected BF16/FP8 error;
- CUDA graph warm/capture/replay;
- 1/2/4/8 concurrent server lanes;
- one and multiple named physical shared-context groups;
- cache budget exhaustion (must fall back, never OOM intentionally);
- plugin absent / wrong ABI / unsupported device (must fall back).


## JLens-directed Qx promotion

The compressed-weight promotion cache can consume the existing `layer-scores-*.json` output directly. `--deepgemm-promote-jlens-top-k N` whitelists transformer blocks whose layer IDs occur in the first N entries of `ranked_layers`. Non-block tensors (embedding/output/router/global projection tensors) remain eligible because they are shared, immutable, and few. This prevents an append-only safe cache from being filled by low-priority middle layers before high-Jacobian early/late layers become hot. The gate affects only promoted immutable weights; it never changes model semantics, expert routing, KV/recurrent state, named shared-context anchors, or lane-private context.
