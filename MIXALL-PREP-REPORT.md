# llama-mixall artifact/build preparation report

## Scope of this pass

This pass prepares one llama-mixall branch for:

- Desktop: i7-12700KF with exposed AVX-512, RX 9070 XT 16 GiB through Vulkan, RTX 3080 10 GiB through CUDA, 62 GiB usable RAM.
- Cluster: 4x Vega20/Radeon VII, 3x RX 7900 XTX, 1x RTX 5070 Ti; role profiles include weight-balanced, Vega-lane, and future Vega-KV modes.
- Artifact/JLens planning for Qwen3.6-35B-A3B, Qwen3-Coder-Next, Qwen3.5-122B-A10B, DeepSeek-V4-Flash-0731, plus GLM-5.2 on the cluster.

It does NOT claim that true one-copy shared KV/COW or independently placeable KV/recurrent state is implemented yet. Those remain runtime work.

## Important audit findings

1. The branch already contains AVX-512/VNNI/VBMI/BF16 CPU capability code and runtime CPU-kernel logging. The main need is a host-native build plus fail-closed verification.
2. The current desktop binary shown by the operator exposes the RTX 3080 only as Vulkan, not CUDA. The new desktop build script rejects that state.
3. The old host probe had topology/flag/device-ID bugs relevant to this exact desktop: physical-core counting, Linux AVX512_BF16 spelling, AMD PCI enumeration, RX 9070 XT PCI ID, and NVIDIA BDF normalization. These are corrected.
4. Existing backend-specific expert-stager translation units exported overlapping generic symbols and the HIP source was not a trustworthy independent HIP implementation. More importantly, the staging scratch buffer was not the actual graph-consumed hot tensor. The production expert-tier path is therefore left on its existing correct promotion path; transport staging is fail-closed/test-only until destination-bound async promotion is implemented.
5. FULL_RESIDENT expert logic already exists and is preserved.
6. The runtime source already contains explicit QWEN3NEXT, QWEN35/QWEN35MOE and DEEPSEEK4 architecture paths, including DeepSeek-V4-specific cache code.
7. JLens is not actually fitted inside llama.cpp today. This pass treats fitting as an exact-checkpoint external job and makes llama-mixall consume layer/tensor-bank sensitivity plans.
8. Current GGUF MoE expert stacks are 3-D banks. Regex tensor-type plans cannot assign a different bit width to individual experts inside one bank. JLens-guided quantization is therefore layer/bank granular until expert-bank splitting is implemented; runtime residency remains per expert.

## Added/changed pieces

- `scripts/build-desktop-native.sh`
  - requires the exposed AVX-512/VNNI/BF16 feature set;
  - builds host-native CPU + CUDA sm_86 + Vulkan;
  - disables dynamic backend loading for deterministic mixed linkage;
  - fails unless 3080 is CUDA and 9070 XT is Vulkan.
- `scripts/build-server-native.sh`
  - same source branch, server-native CUDA+Vulkan+HIP build;
  - validates stable physical topology via the host probe rather than counting duplicate backend views.
- `scripts/probe-mixed-host.py`
  - corrected CPU topology/ISA probing and stable physical GPU de-duplication.
- `config/mixall-model-artifacts.json`
  - authoritative source/JLens/quant targets.
- `scripts/generate-mixall-quant-plan.py`
  - generates dry-run-first tensor-type plans for desktop/cluster artifacts.
- `config/jlens-fit-jobs.json`, `scripts/prepare-jlens-fit.py`
  - exact source/lens fit jobs; no borrowed-model lenses.
- `config/mixall-platforms.json`
  - one-branch platform/role matrix including Vega weight, lane, and future KV roles.
- `scripts/check-mixall-readiness.py`
  - fail-explicit source/lens/backend readiness audit.
- desktop/server profile corrections.
- expert-stager source/link cleanup; unsafe staging promotion is not advertised as production-ready.

## Quant targets encoded

Desktop:

- Qwen3.6-35B-A3B: 22-23 GiB, Q4_K_M-class base, Q6 always-active core, Q8 router/embed/output.
- Qwen3-Coder-Next: 44-47 GiB, IQ4_XS base, Q6 core/shared, JLens-sensitive routed-expert banks may promote to Q5_K.
- Qwen3.5-122B-A10B: 73-77 GiB, Q4_K_M base, Q6 core/shared, JLens-sensitive routed-expert banks may promote to Q5_K.
- DeepSeek-V4-Flash-0731: 103-107 GiB, IQ2_M-class routed base, Q4/Q6 protected core; GPU + RAM + NVMe cold capacity.

Cluster:

- Qwen-family portable starting artifact: Q6_K base; device-owned core promotions follow measured 8-GPU placement.
- DeepSeek-V4-Flash: start at ~105 GiB class full-resident and preserve state/KV headroom before sweeping quality upward.
- GLM-5.2: memory-biased Q2 routed / Q4 core starting recipe; Furnace only where its checker and benchmarks prove support.

## Validation performed in this review environment

- Python scripts compile with `py_compile`.
- All edited JSON profiles parse successfully.
- `src/llama-expert-stager.cpp` passes standalone C++ syntax checking against the supplied ggml headers.
- `src/llama-expert-tier.cpp` passes standalone C++ syntax checking against the supplied headers.
- A complete CMake link/build could not be performed because the uploaded review archive omits files that the live tree listing says exist, including `cmake/build-info.cmake`, `common/build-info.cpp.in`, `vendor/cpp-httplib`, `tests/`, `pocs/`, and `app/`.
- The review archive also omits the live tree's `conversion/` directory and `convert_hf_to_gguf.py`, so exact HF->GGUF conversion for these checkpoints is not certified in this pass.

## First commands on the desktop

```bash
cd /path/to/llama-wackmall-mixed
bash scripts/build-desktop-native.sh
python3 scripts/probe-mixed-host.py --output host-desktop.json --brief
python3 scripts/check-mixall-readiness.py \
  --platform desktop \
  --llama-server build-desktop-native/bin/llama-server
```

The build is accepted only if `--list-devices` includes both the RX 9070 XT through Vulkan and the RTX 3080 through CUDA.

## Artifact plan example

After an exact high-precision GGUF exists:

```bash
python3 scripts/generate-mixall-quant-plan.py \
  --model qwen3_coder_next \
  --platform desktop \
  --input /home/gabe/models/work/Qwen3-Coder-Next-BF16.gguf \
  --output /home/gabe/models/serve/Qwen3-Coder-Next-HETERO.gguf \
  --out-plan /home/gabe/models/plans/qwen3-coder-next-desktop.types \
  --jlens-layer-scores /home/gabe/models/jlens/Qwen3-Coder-Next/layer-scores.json
```

The generator prints a `llama-quantize --dry-run` command. Review tensor matches and predicted size before removing `--dry-run`.

