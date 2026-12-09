#pragma once

// Zen3-WIDE is deliberately a kernel abstraction, not an AVX-512 instruction emulator.
// A logical 512-bit value is represented as two independent 256-bit halves. Hot kernels
// can keep both halves live to create two dependency chains and let Zen 3's OoO scheduler
// overlap loads, unpack/dequant work and arithmetic.

#if defined(GGML_ZEN3_WIDE) && defined(__AVX2__)
#include <immintrin.h>

typedef struct { __m256 lo, hi; } ggml_zen3_v512f;
typedef struct { __m256i lo, hi; } ggml_zen3_v512i;

static inline ggml_zen3_v512f ggml_zen3_v512f_zero(void) {
    ggml_zen3_v512f r = { _mm256_setzero_ps(), _mm256_setzero_ps() };
    return r;
}

static inline ggml_zen3_v512i ggml_zen3_v512i_zero(void) {
    ggml_zen3_v512i r = { _mm256_setzero_si256(), _mm256_setzero_si256() };
    return r;
}

static inline ggml_zen3_v512f ggml_zen3_v512f_fmadd(
        ggml_zen3_v512f a, ggml_zen3_v512f b, ggml_zen3_v512f c) {
    ggml_zen3_v512f r = {
        _mm256_fmadd_ps(a.lo, b.lo, c.lo),
        _mm256_fmadd_ps(a.hi, b.hi, c.hi),
    };
    return r;
}

static inline ggml_zen3_v512i ggml_zen3_v512i_add(ggml_zen3_v512i a, ggml_zen3_v512i b) {
    ggml_zen3_v512i r = { _mm256_add_epi32(a.lo, b.lo), _mm256_add_epi32(a.hi, b.hi) };
    return r;
}
#endif
