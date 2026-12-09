# Destination-bound async expert promotion

## Ownership contract

`llama_expert_stager` owns only transport:

- per-device pinned/host-visible staging slots
- a dedicated GGML backend/stream for H2D
- destination-bound async writes into the real `w_hot` tensor offsets
- backend event record/query/completion

`llama-expert-tier` owns residency:

- victim/candidate selection
- demoting the victim before overwrite
- keeping the destination slot unreachable while COPY is in flight
- publishing `lut_host`, backend LUT tensors, masks, `slot_expert`, dwell/state
- recycling RAM-pool copies only after completion

A DMA completion never makes an expert resident by itself.

## Correctness state machine

```
RESIDENT(old)
  -> DEMOTED / SLOT UNMAPPED
  -> H2D COPYING into real w_hot[slot]
  -> READY (stager event complete)
  -> PUBLISHED(new) by expert-tier
```

`llama_context` synchronizes the previous compute graph before calling
`llama_expert_tier::update()`. Therefore the victim slot is no longer in use
when update demotes it and starts the async overwrite. The following graph sees
both old and new experts cold and can execute through the CPU cold path while
H2D overlaps that graph. Publication happens only in a later update after a
nonblocking event query reports completion.

## Backend ABI note

This patch extends `ggml_backend_device_i` with a nonblocking `event_query` entry and bumps `GGML_BACKEND_API_VERSION` from 2 to 3. Rebuild **all** backend libraries/plugins from the same source tree. A dynamically loaded backend built against the old ABI will be rejected instead of being used with a mismatched device interface.

## Backend portability

The production stager is backend-neutral and uses the actual `ggml_backend_dev_t`
that owns each hot tier. It does not assume device ordinal meanings.

- CUDA: nonblocking `cudaEventQuery`; covers RTX 3080, RTX 5070 Ti, H200.
- HIP/ROCm: the same `ggml-cuda` source is HIP-compiled; event query aliases to
  `hipEventQuery`; covers Vega 20 and RX 7900 XTX.
- Vulkan: completion uses the existing per-event timeline semaphore counter.

The stager validates each destination tensor's buffer device against its own
physical `ggml_backend_dev_t` before any H2D is queued.

## Environment controls

- `LLAMA_EXPERT_ADAPT=0`: static hot tier; no repinning.
- `LLAMA_EXPERT_ADAPT=1`: online adaptation.
- `LLAMA_EXPERT_ASYNC_PROMOTE=1`: destination-bound async promotion (default).
- `LLAMA_EXPERT_ASYNC_PROMOTE=0`: old synchronous promotion for A/B fallback.
- Existing warmup/interval/dwell/ratio controls remain in force.

## Acceptance criteria

1. Static path retains existing output correctness/performance.
2. Synchronous adaptive fallback still functions.
3. Async adaptive produces valid output with no NaN/assert/backend errors.
4. `expert_async: submit > 0`, `publish > 0`, `submit_fail = 0`.
5. No candidate is published before H2D completion.
6. `submit - publish` remains bounded by active in-flight slots during runtime
   and converges at idle/shutdown checkpoints.
7. Destination validation prevents cross-device promotion on heterogeneous hosts.
