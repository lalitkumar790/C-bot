#ifndef TERNARY_SIMD_H
#define TERNARY_SIMD_H

#include "ternary_matvec.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Return the active compiled SIMD backend name (e.g. "AVX2 (multiply-free)",
 * "ARM NEON", "ESP32-S3 PIE hook", or "Portable 4-row LUT"). */
const char *ternary_simd_backend_name(void);

/* 4-row register-blocked portable LUT kernels (work on ALL MCUs including
 * ESP32-WROOM, ESP32-CAM, RP2350, Cortex-M — reuse x_q across 4 rows). */
void matvec_ternary_2bit_lut4(
    const uint8_t *w_packed,
    const int8_t *x_q,
    float scale_w,
    float scale_x,
    float *y,
    size_t rows,
    size_t cols
);

void matvec_ternary_base3_lut4(
    const uint8_t *w_packed,
    const int8_t *x_q,
    float scale_w,
    float scale_x,
    float *y,
    size_t rows,
    size_t cols
);

/* Best compiled fast-path for 2-bit ternary (AVX2 multiply-free on x86_64,
 * NEON on ARM, PIE hook on ESP32-S3 when enabled, else 4-row LUT fallback). */
void matvec_ternary_2bit_simd(
    const uint8_t *w_packed,
    const int8_t *x_q,
    float scale_w,
    float scale_x,
    float *y,
    size_t rows,
    size_t cols
);

/* Best compiled fast-path for base-3 dense ternary (1.60 bpw). */
void matvec_ternary_base3_simd(
    const uint8_t *w_packed,
    const int8_t *x_q,
    float scale_w,
    float scale_x,
    float *y,
    size_t rows,
    size_t cols
);

#ifdef __cplusplus
}
#endif

#endif /* TERNARY_SIMD_H */
