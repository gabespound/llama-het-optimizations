# Placement profiling / replay pipeline

This directory is deliberately **offline-first**.  It measures and replays the
current deployment before any expert-residency policy is allowed to change
inference.

1. `profile-topology.py` records this node only and, when CUDA/HIP tooling is
   present, measures pinned host↔GPU copy latency/bandwidth across several sizes.
2. `profile-kernels.py` benchmarks the exact custom `llama-bench`, exact GGUF and
   exact backend environment separately for prefill and decode.  Preserve the raw
   stderr: DeepGEMM rejection/fallback messages are evidence.
3. Request-correlated `llama-server` perf traces are stored by llm_serve under
   each perf sample's `semantic/` directory.  The `moe` category contains exact
   selected expert IDs/weights tied to slot, token and position.
4. `replay.py` consumes those real routes plus measured topology and scores a
   candidate resident set.  On H200, a miss is **host backing → H2D staging → CUDA
   compute**.  CPU expert GEMM is intentionally not an allowed production action.
5. Only after replay shows a material mean/p95/p99 win should runtime residency,
   prefetch or expert-group execution be changed.

Example:

```bash
python3 tools/placement/profile-topology.py -o /scratch/profiles/h200-topology.json
python3 tools/placement/profile-kernels.py \
  --bench build-h200/bin/llama-bench --model /scratch/models/model.gguf \
  --label h200-native -o /scratch/profiles/h200-kernels.json
python3 tools/placement/replay.py /var/lib/llm-serve/perf-traces \
  --topology /scratch/profiles/h200-topology.json \
  --expert-bytes 44236800 --optimize-hbm-bytes 120000000000 \
  --reserved-hbm-bytes 40000000000 -o /scratch/profiles/placement.json
```

The expert byte value must be measured from the exact GGUF/qtype.  Do not reuse
an FP8 expert size for IQ3 or vice versa.

### JLENS

JLENS/J-space is a quality/sensitivity signal, not a same-quant placement speed
signal.  Keep it correlated by model fingerprint/request/sample, but use it when
choosing **precision** (for example IQ3 vs FP8 promotion), then replay residency
again.  Do not add JLENS to a placement score merely to make the score richer.

### H200 DeepGEMM

The current contiguous grouped DeepGEMM adapter is a prefill-oriented candidate.
Tiny decode remains gated because its 128-row group padding and Torch-side layout
construction are unsuitable for low-latency decode.  The intended decode endpoint
is a masked-grouped, allocation-free GPU-resident dispatch path suitable for CUDA
graph capture.
