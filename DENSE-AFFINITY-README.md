# Dense heterogeneous device affinity

Dense checkpoints do not have hot routed experts: every token normally executes every transformer block. The analogous optimization in this fork is therefore **measured layer/device affinity** with a penalty for cross-device boundaries.

## Runtime override

For dense models only (`n_expert == 0`), `LLAMA_DENSE_LAYER_MAP` may contain one backend-device ordinal per repeating transformer layer. Example for 8 layers across two devices:

```bash
LLAMA_DENSE_LAYER_MAP=0,0,0,1,1,1,0,0 ./build/bin/llama-server ...
```

Input embeddings follow layer 0 and the output projection follows the final transformer layer. MoE models ignore the override so expert tiering remains independent.

The device ordinals are positions in llama's active `--device` list / backend device vector, not PCI enumeration numbers. Keep `--device` ordering stable between calibration and serving.

## Tune an unknown host/model combination

```bash
python3 scripts/bench-dense-affinity.py \
  --model /path/to/dense.gguf \
  --llama ./build/bin/llama-server \
  --profile config/dense-profiles/desktop-9070xt-3080.json
```

The tuner fingerprints CPU/GPU topology, hashes the model and placement profile, generates capacity-preserving contiguous CUDA-island candidates, measures prompt processing and token generation end-to-end, and writes the winner under `config/performance/<host-signature>/`.

It deliberately does not infer that NVIDIA is faster. CUDA front/middle/back layer islands are hypotheses; the winner comes from measured PP/TG including PCIe/synchronization cost. By default the tuner preserves the baseline per-device layer counts so a candidate cannot silently consume extra VRAM. Set `allow_layer_count_shift: true` only when the profile has verified memory headroom.

Useful profile controls include `tensor_split`, `cuda_island_fractions`, `max_layer_transitions`, `score_tg_weight`, `ctx_size`, `ubatch_size`, `threads`, `threads_batch`, `affinity_weight_hypotheses`, and `extra_args`.

## Fill missing hardware/config results

Create a host-local matrix from `config/dense-affinity-matrix.example.json`, point each job at a real dense GGUF and a profile describing the exact device subset/order, then run:

```bash
python3 scripts/run-missing-dense-affinity.py \
  --matrix /path/to/my-dense-matrix.json \
  --llama ./build/bin/llama-server
```

Existing measured host/model/placement signatures are skipped. Use `--force` to retune after kernel, driver, quant, clock/power, or topology changes. Use `--quick` only for smoke testing; full calibration should be used before saving production launch JSON.

## Why layer islands instead of per-op bouncing

Putting attention on CUDA and FFN on another GPU inside every transformer block can create two PCIe crossings per layer. This implementation starts with whole-layer islands because it gives FlashAttention/CUDA GEMM kernels a chance to win while keeping synchronization/transfer boundaries explicit and measurable. Tensor/submodule placement can be layered on later once per-op backend timing and independent tensor residency are available.

### Second-review safeguards

The tuner now treats `--list-devices` as authoritative, refuses an occupied
benchmark port, writes server logs to a temporary file instead of an undrained
pipe, and verifies candidates against per-layer serialized GGUF byte sizes when
available. The byte-size check is relative to the baseline (default maximum 10%
per-device layer-byte growth; set `max_layer_bytes_growth_pct` or
`allow_layer_memory_growth` in a profile to tune this). CUDA island candidates
are generated only for devices actually selected through CUDA, not NVIDIA cards
running through Vulkan. Coarse island positions include quarter-depth points and
capacity compensation is chosen to minimize added layer transitions.
