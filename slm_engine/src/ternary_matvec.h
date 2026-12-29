#ifndef TERNARY_MATVEC_H
#define TERNARY_MATVEC_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Weight packing formats supported by nano-ternary-lm.
 *
 * All ternary formats encode weights in {-1, 0, +1} and run pure integer
 * int32 accumulation with zero multiplications inside the inner dot product.
 */
typedef enum {
    TWEIGHT_FP32 = 0,         /* 32.00 bits/weight (baseline)                */
    TWEIGHT_INT8 = 1,         /*  8.00 bits/weight (symmetric INT8 baseline) */
    TWEIGHT_TERNARY_2BIT = 2, /*  2.00 bits/weight (4 trits/byte, bitwise)   */
    TWEIGHT_TERNARY_BASE3 = 3 /*  1.60 bits/weight (5 trits/byte, 3^5=243)   */
} TernaryFormat;

/* Return exact packed byte count for a row of `cols` weights. */
size_t ternary_row_bytes(size_t cols, TernaryFormat fmt);

/* Return exact packed byte count for a matrix of `rows x cols` weights. */
size_t ternary_matrix_bytes(size_t rows, size_t cols, TernaryFormat fmt);

/* Quantize a float32 input vector to symmetric INT8 in [-127, 127].
 * Returns the dequantization scale (max(|x|) / 127.0f). */
float quantize_vec_int8(const float *x, int8_t *x_q, size_t n);

/* Quantize a float32 weight matrix to ternary {-1, 0, +1} using BitNet b1.58
 * absmean scaling: gamma = mean(|W|), w_q = clip(round(W / gamma), -1, 1).
 * Outputs packed bytes into `dst` (must be sized via ternary_matrix_bytes) and
 * returns `gamma` (the global matrix scale). */
float ternary_pack_absmean(
    const float *src,
    size_t rows,
    size_t cols,
    TernaryFormat fmt,
    uint8_t *dst
);

/* Pack already-quantized trits in {-1, 0, +1} directly. */
void ternary_pack_trits(
    const int8_t *trits,
    size_t rows,
    size_t cols,
    TernaryFormat fmt,
    uint8_t *dst
);

/* Unpack a single row into int8 trits in {-1, 0, +1} (for tests/debugging). */
void ternary_unpack_row(
    const uint8_t *src_row,
    size_t cols,
    TernaryFormat fmt,
    int8_t *dst_trits
);

/* Initialize static decode LUTs (safe to call multiple times).
 * LUT memory cost in .rodata/RAM:
 *   - 2-bit LUT:  256 * 4 bytes = 1,024 bytes (1.0 KB)
 *   - base-3 LUT: 243 * 5 bytes = 1,215 bytes (1.2 KB) */
void ternary_init_luts(void);

/* --- Matrix-vector kernels: y[rows] = (W * x) * (scale_w * scale_x) --- */

/* Naive float32 baseline (for comparison). */
void matvec_fp32(
    const float *w,
    const float *x,
    float *y,
    size_t rows,
    size_t cols
);

/* Symmetric INT8 baseline: pure int32 accumulation, one scale per output row. */
void matvec_int8(
    const int8_t *w_q,
    const int8_t *x_q,
    float scale_w,
    float scale_x,
    float *y,
    size_t rows,
    size_t cols
);

/* 2-bit ternary, pure branchless bit ops (zero LUT, zero multiply). */
void matvec_ternary_2bit_scalar(
    const uint8_t *w_packed,
    const int8_t *x_q,
    float scale_w,
    float scale_x,
    float *y,
    size_t rows,
    size_t cols
);

/* 2-bit ternary using 1 KB decode LUT (zero multiply, fast on MCU/CPU). */
void matvec_ternary_2bit_lut(
    const uint8_t *w_packed,
    const int8_t *x_q,
    float scale_w,
    float scale_x,
    float *y,
    size_t rows,
    size_t cols
);

/* Base-3 dense ternary (5 trits/byte = 1.60 bits/weight) using 1.2 KB LUT. */
void matvec_ternary_base3_lut(
    const uint8_t *w_packed,
    const int8_t *x_q,
    float scale_w,
    float scale_x,
    float *y,
    size_t rows,
    size_t cols
);

/*
 * Simulated MCU flash/PSRAM tiled streaming matvec.
 *
 * Reads weight rows from `w_packed` in chunks that fit inside `sram_tile`
 * (size `sram_tile_bytes`), simulating an ESP32-S3 loading compressed weights
 * from Flash/PSRAM into a tiny internal SRAM buffer before computing.
 */
void matvec_ternary_tiled(
    const uint8_t *w_packed,
    const int8_t *x_q,
    float scale_w,
    float scale_x,
    float *y,
    size_t rows,
    size_t cols,
    TernaryFormat fmt,
    uint8_t *sram_tile,
    size_t sram_tile_bytes
);

/* Optional: integer-only accumulator version (returns raw int32 sums). */
void matvec_ternary_raw_i32(
    const uint8_t *w_packed,
    const int8_t *x_q,
    int32_t *acc_out,
    size_t rows,
    size_t cols,
    TernaryFormat fmt
);

const char *ternary_format_name(TernaryFormat fmt);

#ifdef __cplusplus
}
#endif

#endif /* TERNARY_MATVEC_H */
