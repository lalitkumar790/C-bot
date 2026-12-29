#include "ternary_matvec.h"

#include <math.h>
#include <string.h>

/*
 * 2-bit slot encoding:
 *   0 ->  0
 *   1 -> +1
 *   2 -> -1
 *   3 ->  0 (reserved / unused)
 *
 * Base-3 dense encoding (5 trits per byte, 3^5 = 243 <= 256):
 *   digit d in {0, 1, 2} maps to trit (d - 1) in {-1, 0, +1}.
 *   byte = d0 + 3*d1 + 9*d2 + 27*d3 + 81*d4
 */

static int8_t g_lut_2bit[256][4];
static int8_t g_lut_base3[243][5];
static int g_luts_ready = 0;

void ternary_init_luts(void) {
    if (g_luts_ready) {
        return;
    }

    for (int b = 0; b < 256; ++b) {
        for (int k = 0; k < 4; ++k) {
            int code = (b >> (k * 2)) & 0x3;
            g_lut_2bit[b][k] = (int8_t)((code & 1) - ((code >> 1) & 1));
        }
    }

    for (int b = 0; b < 243; ++b) {
        int v = b;
        for (int k = 0; k < 5; ++k) {
            int digit = v % 3;
            v /= 3;
            g_lut_base3[b][k] = (int8_t)(digit - 1);
        }
    }

    g_luts_ready = 1;
}

const char *ternary_format_name(TernaryFormat fmt) {
    switch (fmt) {
        case TWEIGHT_FP32:          return "fp32 (32.00 bpw)";
        case TWEIGHT_INT8:          return "int8 (8.00 bpw)";
        case TWEIGHT_TERNARY_2BIT:  return "ternary-2bit (2.00 bpw)";
        case TWEIGHT_TERNARY_BASE3: return "ternary-base3 (1.60 bpw)";
        default:                    return "unknown";
    }
}

size_t ternary_row_bytes(size_t cols, TernaryFormat fmt) {
    switch (fmt) {
        case TWEIGHT_FP32:          return cols * sizeof(float);
        case TWEIGHT_INT8:          return cols * sizeof(int8_t);
        case TWEIGHT_TERNARY_2BIT:  return (cols + 3U) / 4U;
        case TWEIGHT_TERNARY_BASE3: return (cols + 4U) / 5U;
        default:                    return 0;
    }
}

size_t ternary_matrix_bytes(size_t rows, size_t cols, TernaryFormat fmt) {
    return rows * ternary_row_bytes(cols, fmt);
}

float quantize_vec_int8(const float *x, int8_t *x_q, size_t n) {
    float max_abs = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        float a = fabsf(x[i]);
        if (a > max_abs) {
            max_abs = a;
        }
    }
    if (max_abs < 1e-12f) {
        memset(x_q, 0, n);
        return 0.0f;
    }

    float scale = max_abs / 127.0f;
    float inv_scale = 127.0f / max_abs;
    for (size_t i = 0; i < n; ++i) {
        int q = (int)lrintf(x[i] * inv_scale);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        x_q[i] = (int8_t)q;
    }
    return scale;
}

static inline uint8_t encode_trit_2bit(int8_t t) {
    if (t > 0) return 1U;
    if (t < 0) return 2U;
    return 0U;
}

void ternary_pack_trits(
    const int8_t *trits,
    size_t rows,
    size_t cols,
    TernaryFormat fmt,
    uint8_t *dst
) {
    size_t rb = ternary_row_bytes(cols, fmt);
    if (fmt == TWEIGHT_TERNARY_2BIT) {
        for (size_t r = 0; r < rows; ++r) {
            const int8_t *row_in = trits + r * cols;
            uint8_t *row_out = dst + r * rb;
            size_t c = 0;
            for (size_t b = 0; b < rb; ++b) {
                uint8_t byte = 0;
                for (int k = 0; k < 4 && c < cols; ++k, ++c) {
                    byte |= (uint8_t)(encode_trit_2bit(row_in[c]) << (k * 2));
                }
                row_out[b] = byte;
            }
        }
    } else if (fmt == TWEIGHT_TERNARY_BASE3) {
        static const uint8_t pow3[5] = {1, 3, 9, 27, 81};
        for (size_t r = 0; r < rows; ++r) {
            const int8_t *row_in = trits + r * cols;
            uint8_t *row_out = dst + r * rb;
            size_t c = 0;
            for (size_t b = 0; b < rb; ++b) {
                uint8_t byte = 0;
                for (int k = 0; k < 5; ++k) {
                    int digit = 1; /* default 0 trit for tail padding */
                    if (c < cols) {
                        int8_t t = row_in[c++];
                        digit = (t > 0) ? 2 : ((t < 0) ? 0 : 1);
                    }
                    byte = (uint8_t)(byte + digit * pow3[k]);
                }
                row_out[b] = byte;
            }
        }
    }
}

float ternary_pack_absmean(
    const float *src,
    size_t rows,
    size_t cols,
    TernaryFormat fmt,
    uint8_t *dst
) {
    size_t total = rows * cols;
    if (total == 0) {
        return 0.0f;
    }

    double sum_abs = 0.0;
    for (size_t i = 0; i < total; ++i) {
        sum_abs += (double)fabsf(src[i]);
    }
    float gamma = (float)(sum_abs / (double)total);
    if (gamma < 1e-12f) {
        memset(dst, 0, ternary_matrix_bytes(rows, cols, fmt));
        return 0.0f;
    }

    float inv_gamma = 1.0f / gamma;
    size_t rb = ternary_row_bytes(cols, fmt);

    if (fmt == TWEIGHT_FP32) {
        memcpy(dst, src, total * sizeof(float));
        return 1.0f;
    } else if (fmt == TWEIGHT_INT8) {
        float max_abs = 0.0f;
        for (size_t i = 0; i < total; ++i) {
            float a = fabsf(src[i]);
            if (a > max_abs) max_abs = a;
        }
        float scale = (max_abs < 1e-12f) ? 0.0f : (max_abs / 127.0f);
        float inv_s = (max_abs < 1e-12f) ? 0.0f : (127.0f / max_abs);
        int8_t *out = (int8_t *)dst;
        for (size_t i = 0; i < total; ++i) {
            int q = (int)lrintf(src[i] * inv_s);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            out[i] = (int8_t)q;
        }
        return scale;
    } else if (fmt == TWEIGHT_TERNARY_2BIT) {
        for (size_t r = 0; r < rows; ++r) {
            const float *row_in = src + r * cols;
            uint8_t *row_out = dst + r * rb;
            size_t c = 0;
            for (size_t b = 0; b < rb; ++b) {
                uint8_t byte = 0;
                for (int k = 0; k < 4 && c < cols; ++k, ++c) {
                    int q = (int)lrintf(row_in[c] * inv_gamma);
                    if (q > 1) q = 1;
                    if (q < -1) q = -1;
                    byte |= (uint8_t)(encode_trit_2bit((int8_t)q) << (k * 2));
                }
                row_out[b] = byte;
            }
        }
        return gamma;
    } else if (fmt == TWEIGHT_TERNARY_BASE3) {
        static const uint8_t pow3[5] = {1, 3, 9, 27, 81};
        for (size_t r = 0; r < rows; ++r) {
            const float *row_in = src + r * cols;
            uint8_t *row_out = dst + r * rb;
            size_t c = 0;
            for (size_t b = 0; b < rb; ++b) {
                uint8_t byte = 0;
                for (int k = 0; k < 5; ++k) {
                    int digit = 1;
                    if (c < cols) {
                        int q = (int)lrintf(row_in[c++] * inv_gamma);
                        if (q > 1) q = 1;
                        if (q < -1) q = -1;
                        digit = q + 1;
                    }
                    byte = (uint8_t)(byte + digit * pow3[k]);
                }
                row_out[b] = byte;
            }
        }
        return gamma;
    }

    return 0.0f;
}

void ternary_unpack_row(
    const uint8_t *src_row,
    size_t cols,
    TernaryFormat fmt,
    int8_t *dst_trits
) {
    ternary_init_luts();
    if (fmt == TWEIGHT_TERNARY_2BIT) {
        size_t full_bytes = cols / 4U;
        size_t c = 0;
        for (size_t b = 0; b < full_bytes; ++b) {
            const int8_t *t = g_lut_2bit[src_row[b]];
            dst_trits[c++] = t[0];
            dst_trits[c++] = t[1];
            dst_trits[c++] = t[2];
            dst_trits[c++] = t[3];
        }
        if (c < cols) {
            const int8_t *t = g_lut_2bit[src_row[full_bytes]];
            for (int k = 0; c < cols; ++k, ++c) {
                dst_trits[c] = t[k];
            }
        }
    } else if (fmt == TWEIGHT_TERNARY_BASE3) {
        size_t full_bytes = cols / 5U;
        size_t c = 0;
        for (size_t b = 0; b < full_bytes; ++b) {
            const int8_t *t = g_lut_base3[src_row[b]];
            dst_trits[c++] = t[0];
            dst_trits[c++] = t[1];
            dst_trits[c++] = t[2];
            dst_trits[c++] = t[3];
            dst_trits[c++] = t[4];
        }
        if (c < cols) {
            const int8_t *t = g_lut_base3[src_row[full_bytes]];
            for (int k = 0; c < cols; ++k, ++c) {
                dst_trits[c] = t[k];
            }
        }
    }
}

void matvec_fp32(
    const float *w,
    const float *x,
    float *y,
    size_t rows,
    size_t cols
) {
    for (size_t r = 0; r < rows; ++r) {
        const float *row = w + r * cols;
        float acc = 0.0f;
        for (size_t c = 0; c < cols; ++c) {
            acc += row[c] * x[c];
        }
        y[r] = acc;
    }
}

void matvec_int8(
    const int8_t *w_q,
    const int8_t *x_q,
    float scale_w,
    float scale_x,
    float *y,
    size_t rows,
    size_t cols
) {
    float scale = scale_w * scale_x;
#if !defined(__AVX2__)
    size_t r = 0;

    /* 4-row register blocking for scalar MCUs (e.g. ESP32 Xtensa LX6):
     * reuse loaded x_q[c..c+3] across 4 output rows. Big win on large INT8
     * LM heads (e.g. 2048x128 = 64% of Flash bytes). */
    for (; r + 4U <= rows; r += 4U) {
        const int8_t *r0 = w_q + (r + 0U) * cols;
        const int8_t *r1 = w_q + (r + 1U) * cols;
        const int8_t *r2 = w_q + (r + 2U) * cols;
        const int8_t *r3 = w_q + (r + 3U) * cols;
        int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        size_t c = 0;

        for (; c + 4U <= cols; c += 4U) {
            int32_t x0 = x_q[c + 0], x1 = x_q[c + 1];
            int32_t x2 = x_q[c + 2], x3 = x_q[c + 3];
            a0 += (int32_t)r0[c+0]*x0 + (int32_t)r0[c+1]*x1 + (int32_t)r0[c+2]*x2 + (int32_t)r0[c+3]*x3;
            a1 += (int32_t)r1[c+0]*x0 + (int32_t)r1[c+1]*x1 + (int32_t)r1[c+2]*x2 + (int32_t)r1[c+3]*x3;
            a2 += (int32_t)r2[c+0]*x0 + (int32_t)r2[c+1]*x1 + (int32_t)r2[c+2]*x2 + (int32_t)r2[c+3]*x3;
            a3 += (int32_t)r3[c+0]*x0 + (int32_t)r3[c+1]*x1 + (int32_t)r3[c+2]*x2 + (int32_t)r3[c+3]*x3;
        }
        for (; c < cols; ++c) {
            int32_t xv = (int32_t)x_q[c];
            a0 += (int32_t)r0[c] * xv;
            a1 += (int32_t)r1[c] * xv;
            a2 += (int32_t)r2[c] * xv;
            a3 += (int32_t)r3[c] * xv;
        }
        y[r + 0U] = (float)a0 * scale;
        y[r + 1U] = (float)a1 * scale;
        y[r + 2U] = (float)a2 * scale;
        y[r + 3U] = (float)a3 * scale;
    }

    for (; r < rows; ++r) {
        const int8_t *row = w_q + r * cols;
        int32_t acc = 0;
        for (size_t c = 0; c < cols; ++c) {
            acc += (int32_t)row[c] * (int32_t)x_q[c];
        }
        y[r] = (float)acc * scale;
    }
#else
    /* Simple 1-row loop auto-vectorizes cleanly to AVX2 on x86_64. */
    for (size_t r = 0; r < rows; ++r) {
        const int8_t *row = w_q + r * cols;
        int32_t acc = 0;
        for (size_t c = 0; c < cols; ++c) {
            acc += (int32_t)row[c] * (int32_t)x_q[c];
        }
        y[r] = (float)acc * scale;
    }
#endif
}

static inline int32_t dot_row_2bit_scalar(
    const uint8_t *row,
    const int8_t *x_q,
    size_t cols
) {
    int32_t acc = 0;
    size_t full_bytes = cols / 4U;
    size_t c = 0;

    for (size_t b = 0; b < full_bytes; ++b) {
        uint8_t byte = row[b];
        int32_t c0 = byte & 0x3U;
        int32_t c1 = (byte >> 2) & 0x3U;
        int32_t c2 = (byte >> 4) & 0x3U;
        int32_t c3 = (byte >> 6) & 0x3U;

        /* Branchless, multiply-free add/sub:
         *   code=1 (+1) -> +x; code=2 (-1) -> -x; code=0/3 -> 0 */
        int32_t x0 = (int32_t)x_q[c + 0];
        int32_t x1 = (int32_t)x_q[c + 1];
        int32_t x2 = (int32_t)x_q[c + 2];
        int32_t x3 = (int32_t)x_q[c + 3];

        acc += (c0 == 1 ? x0 : 0) - (c0 == 2 ? x0 : 0);
        acc += (c1 == 1 ? x1 : 0) - (c1 == 2 ? x1 : 0);
        acc += (c2 == 1 ? x2 : 0) - (c2 == 2 ? x2 : 0);
        acc += (c3 == 1 ? x3 : 0) - (c3 == 2 ? x3 : 0);
        c += 4U;
    }

    if (c < cols) {
        uint8_t byte = row[full_bytes];
        for (int k = 0; c < cols; ++k, ++c) {
            int32_t code = (byte >> (k * 2)) & 0x3U;
            int32_t xv = (int32_t)x_q[c];
            acc += (code == 1 ? xv : 0) - (code == 2 ? xv : 0);
        }
    }
    return acc;
}

static inline int32_t dot_row_2bit_lut(
    const uint8_t *row,
    const int8_t *x_q,
    size_t cols
) {
    int32_t acc = 0;
    size_t full_bytes = cols / 4U;
    size_t c = 0;

    for (size_t b = 0; b < full_bytes; ++b) {
        const int8_t *t = g_lut_2bit[row[b]];
        acc += (int32_t)t[0] * (int32_t)x_q[c + 0];
        acc += (int32_t)t[1] * (int32_t)x_q[c + 1];
        acc += (int32_t)t[2] * (int32_t)x_q[c + 2];
        acc += (int32_t)t[3] * (int32_t)x_q[c + 3];
        c += 4U;
    }

    if (c < cols) {
        const int8_t *t = g_lut_2bit[row[full_bytes]];
        for (int k = 0; c < cols; ++k, ++c) {
            acc += (int32_t)t[k] * (int32_t)x_q[c];
        }
    }
    return acc;
}

static inline int32_t dot_row_base3_lut(
    const uint8_t *row,
    const int8_t *x_q,
    size_t cols
) {
    int32_t acc = 0;
    size_t full_bytes = cols / 5U;
    size_t c = 0;

    for (size_t b = 0; b < full_bytes; ++b) {
        const int8_t *t = g_lut_base3[row[b]];
        acc += (int32_t)t[0] * (int32_t)x_q[c + 0];
        acc += (int32_t)t[1] * (int32_t)x_q[c + 1];
        acc += (int32_t)t[2] * (int32_t)x_q[c + 2];
        acc += (int32_t)t[3] * (int32_t)x_q[c + 3];
        acc += (int32_t)t[4] * (int32_t)x_q[c + 4];
        c += 5U;
    }

    if (c < cols) {
        const int8_t *t = g_lut_base3[row[full_bytes]];
        for (int k = 0; c < cols; ++k, ++c) {
            acc += (int32_t)t[k] * (int32_t)x_q[c];
        }
    }
    return acc;
}

void matvec_ternary_2bit_scalar(
    const uint8_t *w_packed,
    const int8_t *x_q,
    float scale_w,
    float scale_x,
    float *y,
    size_t rows,
    size_t cols
) {
    size_t rb = ternary_row_bytes(cols, TWEIGHT_TERNARY_2BIT);
    float scale = scale_w * scale_x;
    for (size_t r = 0; r < rows; ++r) {
        int32_t acc = dot_row_2bit_scalar(w_packed + r * rb, x_q, cols);
        y[r] = (float)acc * scale;
    }
}

void matvec_ternary_2bit_lut(
    const uint8_t *w_packed,
    const int8_t *x_q,
    float scale_w,
    float scale_x,
    float *y,
    size_t rows,
    size_t cols
) {
    ternary_init_luts();
    size_t rb = ternary_row_bytes(cols, TWEIGHT_TERNARY_2BIT);
    float scale = scale_w * scale_x;
    for (size_t r = 0; r < rows; ++r) {
        int32_t acc = dot_row_2bit_lut(w_packed + r * rb, x_q, cols);
        y[r] = (float)acc * scale;
    }
}

void matvec_ternary_base3_lut(
    const uint8_t *w_packed,
    const int8_t *x_q,
    float scale_w,
    float scale_x,
    float *y,
    size_t rows,
    size_t cols
) {
    ternary_init_luts();
    size_t rb = ternary_row_bytes(cols, TWEIGHT_TERNARY_BASE3);
    float scale = scale_w * scale_x;
    for (size_t r = 0; r < rows; ++r) {
        int32_t acc = dot_row_base3_lut(w_packed + r * rb, x_q, cols);
        y[r] = (float)acc * scale;
    }
}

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
) {
    ternary_init_luts();
    size_t rb = ternary_row_bytes(cols, fmt);
    if (rb == 0 || sram_tile_bytes < rb) {
        /* Fallback directly if caller tile is smaller than a single row. */
        if (fmt == TWEIGHT_TERNARY_2BIT) {
            matvec_ternary_2bit_lut(w_packed, x_q, scale_w, scale_x, y, rows, cols);
        } else {
            matvec_ternary_base3_lut(w_packed, x_q, scale_w, scale_x, y, rows, cols);
        }
        return;
    }

    float scale = scale_w * scale_x;
    size_t rows_per_tile = sram_tile_bytes / rb;

    for (size_t r0 = 0; r0 < rows; r0 += rows_per_tile) {
        size_t chunk_rows = rows - r0;
        if (chunk_rows > rows_per_tile) {
            chunk_rows = rows_per_tile;
        }
        /* Simulate DMA / Flash / PSRAM burst copy into tight internal SRAM. */
        memcpy(sram_tile, w_packed + r0 * rb, chunk_rows * rb);

        size_t i = 0;
        if (fmt == TWEIGHT_TERNARY_BASE3) {
            size_t full_bytes = cols / 5U;
            for (; i + 4U <= chunk_rows; i += 4U) {
                const uint8_t *rp0 = sram_tile + (i + 0U) * rb;
                const uint8_t *rp1 = sram_tile + (i + 1U) * rb;
                const uint8_t *rp2 = sram_tile + (i + 2U) * rb;
                const uint8_t *rp3 = sram_tile + (i + 3U) * rb;
                int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                size_t c = 0;
                for (size_t b = 0; b < full_bytes; ++b) {
                    int32_t x0 = x_q[c+0], x1 = x_q[c+1], x2 = x_q[c+2], x3 = x_q[c+3], x4 = x_q[c+4];
                    const int8_t *t0 = g_lut_base3[rp0[b]];
                    const int8_t *t1 = g_lut_base3[rp1[b]];
                    const int8_t *t2 = g_lut_base3[rp2[b]];
                    const int8_t *t3 = g_lut_base3[rp3[b]];
                    a0 += t0[0]*x0 + t0[1]*x1 + t0[2]*x2 + t0[3]*x3 + t0[4]*x4;
                    a1 += t1[0]*x0 + t1[1]*x1 + t1[2]*x2 + t1[3]*x3 + t1[4]*x4;
                    a2 += t2[0]*x0 + t2[1]*x1 + t2[2]*x2 + t2[3]*x3 + t2[4]*x4;
                    a3 += t3[0]*x0 + t3[1]*x1 + t3[2]*x2 + t3[3]*x3 + t3[4]*x4;
                    c += 5U;
                }
                if (c < cols) {
                    const int8_t *t0 = g_lut_base3[rp0[full_bytes]];
                    const int8_t *t1 = g_lut_base3[rp1[full_bytes]];
                    const int8_t *t2 = g_lut_base3[rp2[full_bytes]];
                    const int8_t *t3 = g_lut_base3[rp3[full_bytes]];
                    for (int k = 0; c < cols; ++k, ++c) {
                        int32_t xv = x_q[c];
                        a0 += t0[k]*xv; a1 += t1[k]*xv; a2 += t2[k]*xv; a3 += t3[k]*xv;
                    }
                }
                y[r0 + i + 0U] = (float)a0 * scale;
                y[r0 + i + 1U] = (float)a1 * scale;
                y[r0 + i + 2U] = (float)a2 * scale;
                y[r0 + i + 3U] = (float)a3 * scale;
            }
        } else {
            size_t full_bytes = cols / 4U;
            for (; i + 4U <= chunk_rows; i += 4U) {
                const uint8_t *rp0 = sram_tile + (i + 0U) * rb;
                const uint8_t *rp1 = sram_tile + (i + 1U) * rb;
                const uint8_t *rp2 = sram_tile + (i + 2U) * rb;
                const uint8_t *rp3 = sram_tile + (i + 3U) * rb;
                int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                size_t c = 0;
                for (size_t b = 0; b < full_bytes; ++b) {
                    int32_t x0 = x_q[c+0], x1 = x_q[c+1], x2 = x_q[c+2], x3 = x_q[c+3];
                    const int8_t *t0 = g_lut_2bit[rp0[b]];
                    const int8_t *t1 = g_lut_2bit[rp1[b]];
                    const int8_t *t2 = g_lut_2bit[rp2[b]];
                    const int8_t *t3 = g_lut_2bit[rp3[b]];
                    a0 += t0[0]*x0 + t0[1]*x1 + t0[2]*x2 + t0[3]*x3;
                    a1 += t1[0]*x0 + t1[1]*x1 + t1[2]*x2 + t1[3]*x3;
                    a2 += t2[0]*x0 + t2[1]*x1 + t2[2]*x2 + t2[3]*x3;
                    a3 += t3[0]*x0 + t3[1]*x1 + t3[2]*x2 + t3[3]*x3;
                    c += 4U;
                }
                if (c < cols) {
                    const int8_t *t0 = g_lut_2bit[rp0[full_bytes]];
                    const int8_t *t1 = g_lut_2bit[rp1[full_bytes]];
                    const int8_t *t2 = g_lut_2bit[rp2[full_bytes]];
                    const int8_t *t3 = g_lut_2bit[rp3[full_bytes]];
                    for (int k = 0; c < cols; ++k, ++c) {
                        int32_t xv = x_q[c];
                        a0 += t0[k]*xv; a1 += t1[k]*xv; a2 += t2[k]*xv; a3 += t3[k]*xv;
                    }
                }
                y[r0 + i + 0U] = (float)a0 * scale;
                y[r0 + i + 1U] = (float)a1 * scale;
                y[r0 + i + 2U] = (float)a2 * scale;
                y[r0 + i + 3U] = (float)a3 * scale;
            }
        }

        for (; i < chunk_rows; ++i) {
            const uint8_t *row_ptr = sram_tile + i * rb;
            int32_t acc = (fmt == TWEIGHT_TERNARY_BASE3)
                              ? dot_row_base3_lut(row_ptr, x_q, cols)
                              : dot_row_2bit_lut(row_ptr, x_q, cols);
            y[r0 + i] = (float)acc * scale;
        }
    }
}

void matvec_ternary_raw_i32(
    const uint8_t *w_packed,
    const int8_t *x_q,
    int32_t *acc_out,
    size_t rows,
    size_t cols,
    TernaryFormat fmt
) {
    ternary_init_luts();
    size_t rb = ternary_row_bytes(cols, fmt);
    for (size_t r = 0; r < rows; ++r) {
        const uint8_t *row_ptr = w_packed + r * rb;
        acc_out[r] = (fmt == TWEIGHT_TERNARY_BASE3)
                         ? dot_row_base3_lut(row_ptr, x_q, cols)
                         : dot_row_2bit_lut(row_ptr, x_q, cols);
    }
}
