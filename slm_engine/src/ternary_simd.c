#include "ternary_simd.h"

#include <string.h>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#endif

/* Local decode tables matching src/ternary_matvec.c (keep self-contained so
 * SIMD kernels don't introduce cross-TU pointer aliasing or call overhead). */
static int8_t g_s_lut_2bit[256][4];
static int8_t g_s_lut_base3[243][5];
static int g_s_luts_ready = 0;

static void init_simd_luts(void) {
    if (g_s_luts_ready) return;
    for (int b = 0; b < 256; ++b) {
        for (int k = 0; k < 4; ++k) {
            int code = (b >> (k * 2)) & 0x3;
            g_s_lut_2bit[b][k] = (int8_t)((code & 1) - ((code >> 1) & 1));
        }
    }
    for (int b = 0; b < 243; ++b) {
        int v = b;
        for (int k = 0; k < 5; ++k) {
            g_s_lut_base3[b][k] = (int8_t)((v % 3) - 1);
            v /= 3;
        }
    }
    g_s_luts_ready = 1;
}

const char *ternary_simd_backend_name(void) {
#if defined(__AVX2__)
    return "AVX2 (multiply-free sign8 + 4-row base3 LUT)";
#elif defined(TLM_USE_ESP32S3_PIE)
    return "ESP32-S3 Xtensa PIE (target-compiled)";
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
    return "ARM NEON (table-unpack + sign8)";
#else
    return "Portable 4-row register-blocked LUT";
#endif
}

/* ---- Portable 4-row register-blocked LUT kernels (MCU & host fallback) ---- */

void matvec_ternary_2bit_lut4(
    const uint8_t *w_packed,
    const int8_t *x_q,
    float scale_w,
    float scale_x,
    float *y,
    size_t rows,
    size_t cols
) {
    init_simd_luts();
    size_t rb = ternary_row_bytes(cols, TWEIGHT_TERNARY_2BIT);
    size_t full_bytes = cols / 4U;
    float scale = scale_w * scale_x;

    size_t r = 0;
    for (; r + 4U <= rows; r += 4U) {
        const uint8_t *r0 = w_packed + (r + 0U) * rb;
        const uint8_t *r1 = w_packed + (r + 1U) * rb;
        const uint8_t *r2 = w_packed + (r + 2U) * rb;
        const uint8_t *r3 = w_packed + (r + 3U) * rb;
        int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        size_t c = 0;

        for (size_t b = 0; b < full_bytes; ++b) {
            int32_t x0 = x_q[c + 0], x1 = x_q[c + 1], x2 = x_q[c + 2], x3 = x_q[c + 3];
            const int8_t *t0 = g_s_lut_2bit[r0[b]];
            const int8_t *t1 = g_s_lut_2bit[r1[b]];
            const int8_t *t2 = g_s_lut_2bit[r2[b]];
            const int8_t *t3 = g_s_lut_2bit[r3[b]];
            a0 += t0[0]*x0 + t0[1]*x1 + t0[2]*x2 + t0[3]*x3;
            a1 += t1[0]*x0 + t1[1]*x1 + t1[2]*x2 + t1[3]*x3;
            a2 += t2[0]*x0 + t2[1]*x1 + t2[2]*x2 + t2[3]*x3;
            a3 += t3[0]*x0 + t3[1]*x1 + t3[2]*x2 + t3[3]*x3;
            c += 4U;
        }
        if (c < cols) {
            const int8_t *t0 = g_s_lut_2bit[r0[full_bytes]];
            const int8_t *t1 = g_s_lut_2bit[r1[full_bytes]];
            const int8_t *t2 = g_s_lut_2bit[r2[full_bytes]];
            const int8_t *t3 = g_s_lut_2bit[r3[full_bytes]];
            for (int k = 0; c < cols; ++k, ++c) {
                int32_t xv = x_q[c];
                a0 += t0[k] * xv;
                a1 += t1[k] * xv;
                a2 += t2[k] * xv;
                a3 += t3[k] * xv;
            }
        }
        y[r + 0U] = (float)a0 * scale;
        y[r + 1U] = (float)a1 * scale;
        y[r + 2U] = (float)a2 * scale;
        y[r + 3U] = (float)a3 * scale;
    }

    for (; r < rows; ++r) {
        const uint8_t *rr = w_packed + r * rb;
        int32_t acc = 0;
        size_t c = 0;
        for (size_t b = 0; b < full_bytes; ++b) {
            const int8_t *t = g_s_lut_2bit[rr[b]];
            acc += t[0]*x_q[c+0] + t[1]*x_q[c+1] + t[2]*x_q[c+2] + t[3]*x_q[c+3];
            c += 4U;
        }
        if (c < cols) {
            const int8_t *t = g_s_lut_2bit[rr[full_bytes]];
            for (int k = 0; c < cols; ++k, ++c) acc += t[k] * x_q[c];
        }
        y[r] = (float)acc * scale;
    }
}

void matvec_ternary_base3_lut4(
    const uint8_t *w_packed,
    const int8_t *x_q,
    float scale_w,
    float scale_x,
    float *y,
    size_t rows,
    size_t cols
) {
    init_simd_luts();
    size_t rb = ternary_row_bytes(cols, TWEIGHT_TERNARY_BASE3);
    size_t full_bytes = cols / 5U;
    float scale = scale_w * scale_x;

    size_t r = 0;
    for (; r + 4U <= rows; r += 4U) {
        const uint8_t *r0 = w_packed + (r + 0U) * rb;
        const uint8_t *r1 = w_packed + (r + 1U) * rb;
        const uint8_t *r2 = w_packed + (r + 2U) * rb;
        const uint8_t *r3 = w_packed + (r + 3U) * rb;
        int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        size_t c = 0;

        for (size_t b = 0; b < full_bytes; ++b) {
            int32_t x0 = x_q[c+0], x1 = x_q[c+1], x2 = x_q[c+2], x3 = x_q[c+3], x4 = x_q[c+4];
            const int8_t *t0 = g_s_lut_base3[r0[b]];
            const int8_t *t1 = g_s_lut_base3[r1[b]];
            const int8_t *t2 = g_s_lut_base3[r2[b]];
            const int8_t *t3 = g_s_lut_base3[r3[b]];
            a0 += t0[0]*x0 + t0[1]*x1 + t0[2]*x2 + t0[3]*x3 + t0[4]*x4;
            a1 += t1[0]*x0 + t1[1]*x1 + t1[2]*x2 + t1[3]*x3 + t1[4]*x4;
            a2 += t2[0]*x0 + t2[1]*x1 + t2[2]*x2 + t2[3]*x3 + t2[4]*x4;
            a3 += t3[0]*x0 + t3[1]*x1 + t3[2]*x2 + t3[3]*x3 + t3[4]*x4;
            c += 5U;
        }
        if (c < cols) {
            const int8_t *t0 = g_s_lut_base3[r0[full_bytes]];
            const int8_t *t1 = g_s_lut_base3[r1[full_bytes]];
            const int8_t *t2 = g_s_lut_base3[r2[full_bytes]];
            const int8_t *t3 = g_s_lut_base3[r3[full_bytes]];
            for (int k = 0; c < cols; ++k, ++c) {
                int32_t xv = x_q[c];
                a0 += t0[k] * xv;
                a1 += t1[k] * xv;
                a2 += t2[k] * xv;
                a3 += t3[k] * xv;
            }
        }
        y[r + 0U] = (float)a0 * scale;
        y[r + 1U] = (float)a1 * scale;
        y[r + 2U] = (float)a2 * scale;
        y[r + 3U] = (float)a3 * scale;
    }

    for (; r < rows; ++r) {
        const uint8_t *rr = w_packed + r * rb;
        int32_t acc = 0;
        size_t c = 0;
        for (size_t b = 0; b < full_bytes; ++b) {
            const int8_t *t = g_s_lut_base3[rr[b]];
            acc += t[0]*x_q[c+0] + t[1]*x_q[c+1] + t[2]*x_q[c+2] + t[3]*x_q[c+3] + t[4]*x_q[c+4];
            c += 5U;
        }
        if (c < cols) {
            const int8_t *t = g_s_lut_base3[rr[full_bytes]];
            for (int k = 0; c < cols; ++k, ++c) acc += t[k] * x_q[c];
        }
        y[r] = (float)acc * scale;
    }
}

/* ---- AVX2 Multiply-Free 2-Bit Ternary Kernel (32 trits / step) ---- */
#if defined(__AVX2__)

static inline int32_t hsum_epi32_avx2(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s  = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
    return _mm_cvtsi128_si32(s);
}

/* Unpack 8 packed bytes (32 2-bit trits in exact memory order) -> __m256i of {-1, 0, +1}. */
static inline __m256i unpack_32_trits_avx2(const uint8_t *p, __m256i lut, __m256i mask3) {
    /* Load 8 bytes (64 bits) and broadcast each byte into 4 consecutive lanes. */
    uint64_t raw;
    memcpy(&raw, p, sizeof(raw));
    __m128i b64 = _mm_cvtsi64_si128((long long)raw);
    __m256i b256 = _mm256_broadcastq_epi64(b64);
    /* Shuffle so lane (4*i + k) holds byte i, shifted by 2*k bits. */
    const __m256i idx = _mm256_setr_epi8(
        0, 0, 0, 0,  1, 1, 1, 1,  2, 2, 2, 2,  3, 3, 3, 3,
        4, 4, 4, 4,  5, 5, 5, 5,  6, 6, 6, 6,  7, 7, 7, 7
    );
    __m256i dup = _mm256_shuffle_epi8(b256, idx);
    /* Shift each 4-lane group right by {0, 2, 4, 6} using multiply-by-shift-factor trick
     * via masking each slot inside 16-bit/32-bit lanes, or clean per-lane extract: */
    __m256i s0 = _mm256_and_si256(dup, mask3);
    __m256i s1 = _mm256_and_si256(_mm256_srli_epi16(dup, 2), mask3);
    __m256i s2 = _mm256_and_si256(_mm256_srli_epi16(dup, 4), mask3);
    __m256i s3 = _mm256_and_si256(_mm256_srli_epi16(dup, 6), mask3);

    /* Combine lanes: slot k==0 from s0, k==1 from s1, k==2 from s2, k==3 from s3. */
    const __m256i sel0 = _mm256_set1_epi32(0x000000FF);
    const __m256i sel1 = _mm256_set1_epi32(0x0000FF00);
    const __m256i sel2 = _mm256_set1_epi32(0x00FF0000);
    const __m256i sel3 = _mm256_set1_epi32((int)0xFF000000U);

    __m256i codes = _mm256_or_si256(
        _mm256_or_si256(_mm256_and_si256(s0, sel0), _mm256_and_si256(s1, sel1)),
        _mm256_or_si256(_mm256_and_si256(s2, sel2), _mm256_and_si256(s3, sel3))
    );
    return _mm256_shuffle_epi8(lut, codes);
}

static inline int32_t dot_row_2bit_avx2(const uint8_t *row, const int8_t *x_q, size_t cols) {
    /* 16-byte LUT repeated in both 128-bit lanes: code 0->0, 1->+1, 2->-1, 3->0 */
    const __m256i lut = _mm256_setr_epi8(
        0, 1, -1, 0,  0, 0, 0, 0,  0, 0, 0, 0,  0, 0, 0, 0,
        0, 1, -1, 0,  0, 0, 0, 0,  0, 0, 0, 0,  0, 0, 0, 0
    );
    const __m256i mask3 = _mm256_set1_epi8(0x03);
    const __m256i ones16 = _mm256_set1_epi16(1);

    __m256i acc32 = _mm256_setzero_si256();
    size_t c = 0;
    size_t b = 0;

    for (; c + 32U <= cols; c += 32U, b += 8U) {
        __m256i w = unpack_32_trits_avx2(row + b, lut, mask3);
        __m256i x = _mm256_loadu_si256((const __m256i *)(x_q + c));
        /* Multiply-free ternary dot: +x if w=+1, -x if w=-1, 0 if w=0.
         * Safe against overflow because quantize_vec_int8 clamps x_q to [-127, 127]. */
        __m256i signed_x = _mm256_sign_epi8(x, w);
        __m256i lo16 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(signed_x));
        __m256i hi16 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(signed_x, 1));
        acc32 = _mm256_add_epi32(acc32, _mm256_madd_epi16(_mm256_add_epi16(lo16, hi16), ones16));
    }

    int32_t acc = hsum_epi32_avx2(acc32);
    /* Tail handling (<32 remaining weights) */
    for (; c + 4U <= cols; c += 4U, b += 1U) {
        const int8_t *t = g_s_lut_2bit[row[b]];
        acc += t[0]*x_q[c+0] + t[1]*x_q[c+1] + t[2]*x_q[c+2] + t[3]*x_q[c+3];
    }
    if (c < cols) {
        const int8_t *t = g_s_lut_2bit[row[b]];
        for (int k = 0; c < cols; ++k, ++c) acc += t[k] * x_q[c];
    }
    return acc;
}

#endif /* __AVX2__ */

/* ---- ARM NEON 2-Bit Ternary Kernel (16 trits / step) ---- */
#if defined(__ARM_NEON) || defined(__ARM_NEON__)

static inline int32_t dot_row_2bit_neon(const uint8_t *row, const int8_t *x_q, size_t cols) {
    static const int8_t lut_arr[16] = { 0, 1, -1, 0, 0,0,0,0, 0,0,0,0, 0,0,0,0 };
    static const uint8_t idx_arr[16] = { 0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3 };
    static const int8_t shf_arr[16] = { 0,-2,-4,-6, 0,-2,-4,-6, 0,-2,-4,-6, 0,-2,-4,-6 };
    const int8x16_t lut = vld1q_s8(lut_arr);
    const uint8x16_t idx = vld1q_u8(idx_arr);
    const int8x16_t shf = vld1q_s8(shf_arr);
    const uint8x16_t mask3 = vdupq_n_u8(0x03);

    int32x4_t acc = vdupq_n_s32(0);
    size_t c = 0, b = 0;
    for (; c + 16U <= cols; c += 16U, b += 4U) {
        uint32_t raw;
        memcpy(&raw, row + b, sizeof(raw));
        uint8x8_t b8 = vreinterpret_u8_u32(vdup_n_u32(raw));
        uint8x16_t dup = vcombine_u8(vtbl1_u8(b8, vget_low_u8(idx)),
                                     vtbl1_u8(b8, vget_high_u8(idx)));
        uint8x16_t codes = vandq_u8(vshlq_u8(dup, shf), mask3);
        int8x16_t w = vqtbl1q_s8(lut, codes);
        int8x16_t x = vld1q_s8(x_q + c);
        int16x8_t p0 = vmull_s8(vget_low_s8(w), vget_low_s8(x));
        int16x8_t p1 = vmull_s8(vget_high_s8(w), vget_high_s8(x));
        acc = vpadalq_s16(acc, vaddq_s16(p0, p1));
    }
    int32_t sum = vaddvq_s32(acc);
    for (; c + 4U <= cols; c += 4U, b += 1U) {
        const int8_t *t = g_s_lut_2bit[row[b]];
        sum += t[0]*x_q[c+0] + t[1]*x_q[c+1] + t[2]*x_q[c+2] + t[3]*x_q[c+3];
    }
    if (c < cols) {
        const int8_t *t = g_s_lut_2bit[row[b]];
        for (int k = 0; c < cols; ++k, ++c) sum += t[k] * x_q[c];
    }
    return sum;
}

#endif /* __ARM_NEON */

void matvec_ternary_2bit_simd(
    const uint8_t *w_packed,
    const int8_t *x_q,
    float scale_w,
    float scale_x,
    float *y,
    size_t rows,
    size_t cols
) {
    init_simd_luts();
#if defined(__AVX2__)
    size_t rb = ternary_row_bytes(cols, TWEIGHT_TERNARY_2BIT);
    float scale = scale_w * scale_x;
    for (size_t r = 0; r < rows; ++r) {
        y[r] = (float)dot_row_2bit_avx2(w_packed + r * rb, x_q, cols) * scale;
    }
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
    size_t rb = ternary_row_bytes(cols, TWEIGHT_TERNARY_2BIT);
    float scale = scale_w * scale_x;
    for (size_t r = 0; r < rows; ++r) {
        y[r] = (float)dot_row_2bit_neon(w_packed + r * rb, x_q, cols) * scale;
    }
#elif defined(TLM_USE_ESP32S3_PIE)
    /* ESP32-S3 PIE hook: when building with ESP-IDF + esp-dsp, unpack into
     * 16-byte aligned scratch lines and dispatch dsps_dotprod_s8_aes3().
     * Falls back to 4-row register-blocked LUT until ESP-DSP is linked. */
    matvec_ternary_2bit_lut4(w_packed, x_q, scale_w, scale_x, y, rows, cols);
#else
    matvec_ternary_2bit_lut4(w_packed, x_q, scale_w, scale_x, y, rows, cols);
#endif
}

void matvec_ternary_base3_simd(
    const uint8_t *w_packed,
    const int8_t *x_q,
    float scale_w,
    float scale_x,
    float *y,
    size_t rows,
    size_t cols
) {
    /* Base-3 dense (5 trits/byte) benefits most from 4-row register blocking
     * so each activation byte is reused across 4 output rows simultaneously. */
    matvec_ternary_base3_lut4(w_packed, x_q, scale_w, scale_x, y, rows, cols);
}
