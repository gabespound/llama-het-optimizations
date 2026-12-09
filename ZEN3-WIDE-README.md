# Zen3-WIDE CPU backend

`zen3wide` is a Zen-3-tuned CPU backend for llama-mixed. It is **not** an AVX-512
instruction emulator. It preserves the useful "logical 512-bit" idea by keeping two
independent AVX2/YMM accumulator groups live in hot quantized dot kernels while compiling
the entire backend with `-march=znver3 -mtune=znver3`.

## Dispatch

With `GGML_CPU_ALL_VARIANTS=ON`, the build produces `ggml-cpu-zen3wide`. Its loader score
requires AMD family 19h, AVX2/FMA/BMI2, and **absence of AVX-512F**. Therefore Zen 4/5 and
real AVX-512 Intel machines stay on native AVX-512 variants, while Zen 2 and Intel AVX2
machines do not select this backend.

The first specialized kernels are decode-critical `Q4_K x Q8_K` and `Q6_K x Q8_K` dot
products. They split block accumulation across two independent 256-bit chains and combine
only at reduction, reducing dependency-chain pressure on Zen 3. More kernels should only
be added after target-host measurements.

## Build

```bash
cmake -S . -B build -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON -DGGML_NATIVE=OFF
cmake --build build -j
```

## Tune on the 5965WX (and other Zen 3 hosts)

```bash
python3 scripts/bench-zen3-wide.py \
  --bench ./build/bin/llama-bench \
  --model /path/model.gguf \
  --threads 24 \
  --reps 5 \
  --min-win-pct 1.0
```

The result is persisted under `config/performance/cpu/<cpu-signature>/`. Do not enable the
backend from theoretical ISA width: keep it only when measured PP/TG beats the ordinary
AVX2 backend for the actual model/quant/thread count.

Recommended 5965WX sweeps: threads 12/16/20/24/32/48; NUMA local/interleave policies; Q4_K,
Q6_K and IQ4_XS models; CPU-resident expert counts used by the mixed-GPU server. Pair this
with `perf stat`/AMD uProf to identify DRAM- vs frontend/execution-bound cases.

### Dispatch safety

`zen3wide` is **measurement-gated**. It does not auto-replace the stock AVX2
backend merely because CPUID looks like Zen 3. `bench-zen3-wide.py` forces each
backend during A/B testing and writes the winning `GGML_CPU_BACKEND` plus thread
count. Launchers should consume that measured result. For deliberate experiments,
`GGML_ZEN3_WIDE_AUTO=1` enables score-based automatic selection on eligible Zen 3.
This prevents a losing experimental kernel from becoming the default before it has
been measured on that model/quant/thread configuration.
