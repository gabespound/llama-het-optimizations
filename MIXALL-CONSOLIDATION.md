# MIXALL consolidation policy (2026-08-18)

This tree intentionally remains a MIXALL/ik-derived runtime rather than being
replaced wholesale by upstream llama.cpp.

## Kept from this fork

- dynamic named shared-context pools with hidden anchor sequences and per-request opt-in/out;
- dense whole-layer affinity and tensor overrides;
- MoE expert tiering, async promotion/staging and CPU-MoE;
- tensor split / mixed backend placement;
- gfx906 Furnace repack path and Zen3-WIDE CPU variant;
- JLENS-directed heterogeneous quant planning;
- PPBoost and backend-resident MTP handoff work.

## Consolidated upstream-class optimizations

The source already contains modern Qwen3.5-family hybrid/recurrent support,
MTP/DFlash controls, CUDA graphs, CUDA FlashAttention/MMA kernels, NVFP4/MXFP4 types, tensor split, and
`--spec-draft-p-min`. Node builds enable these where relevant. The source gate
now permits newer upstream Hopper WMMA translation units when they are ported,
while continuing to require Furnace to remain HIP-only.

## Deliberately not imported wholesale

BeeLlama KVarN/precision-tail and TurboQuant KV formats are not copied into the
shared-context memory implementation in this patch. Both alter durable KV
storage semantics. MIXALL anchors depend on `seq_cp`/`seq_rm` being exact and
backend-independent, so a KV overlay/descriptor format must first implement and
test anchor copy, group checkpoint/restore, rollback, draft-context behavior,
and mixed-backend placement. Standard q4/q5/q8/IQ4 KV remains the safe path.

Likewise, no global fast-math change is enabled on HIP: speculative/MTP greedy
correctness must remain byte-stable unless a profile explicitly opts into a
measured relaxation.
