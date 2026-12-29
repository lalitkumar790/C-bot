#include "tiny_transformer.h"
#include "ternary_simd.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(TLM_DUAL_CORE_ESP32)
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#endif

/* IEEE-754 float32 -> binary16 (round-to-nearest-even), strict-aliasing safe. */
uint16_t tlm_f32_to_f16(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));

    uint32_t sign = (bits >> 16) & 0x8000U;
    uint32_t exp  = (bits >> 23) & 0xFFU;
    uint32_t mant = bits & 0x7FFFFFU;

    if (exp == 0xFFU) {
        /* Inf or NaN */
        if (mant != 0) {
            return (uint16_t)(sign | 0x7E00U); /* Quiet NaN */
        }
        return (uint16_t)(sign | 0x7C00U);     /* Inf */
    }

    int32_t new_exp = (int32_t)exp - 127 + 15;
    if (new_exp >= 31) {
        /* Overflow -> Inf */
        return (uint16_t)(sign | 0x7C00U);
    }

    if (new_exp <= 0) {
        /* Subnormal or underflow */
        if (new_exp < -10) {
            return (uint16_t)sign;
        }
        mant |= 0x800000U;
        uint32_t shift = (uint32_t)(14 - new_exp);
        uint32_t round_bit = 1U << (shift - 1U);
        uint32_t half_mant = mant >> shift;
        uint32_t rem = mant & ((1U << shift) - 1U);
        if (rem > round_bit || (rem == round_bit && (half_mant & 1U))) {
            half_mant++;
        }
        return (uint16_t)(sign | half_mant);
    }

    /* Normal binary16 value with round-to-nearest-even */
    uint32_t half_mant = mant >> 13;
    uint32_t rem = mant & 0x1FFFU;
    if (rem > 0x1000U || (rem == 0x1000U && (half_mant & 1U))) {
        half_mant++;
        if (half_mant == 0x400U) {
            half_mant = 0;
            new_exp++;
            if (new_exp >= 31) {
                return (uint16_t)(sign | 0x7C00U);
            }
        }
    }

    return (uint16_t)(sign | ((uint32_t)new_exp << 10) | half_mant);
}

/* IEEE-754 binary16 -> float32, strict-aliasing safe. */
float tlm_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000U)) << 16;
    uint32_t exp  = (h >> 10) & 0x1FU;
    uint32_t mant = h & 0x3FFU;
    uint32_t out;

    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            /* Normalize subnormal binary16 value */
            exp = 1;
            while ((mant & 0x400U) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x3FFU;
            out = sign | ((exp + (127U - 15U)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000U | (mant << 13);
    } else {
        out = sign | ((exp + (127U - 15U)) << 23) | (mant << 13);
    }

    float res;
    memcpy(&res, &out, sizeof(res));
    return res;
}

static uint32_t xorshift32(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static size_t align16(size_t n) {
    return (n + 15U) & ~((size_t)15U);
}

static size_t resolve_kv_heads(const TlmConfig *cfg) {
    return (cfg->n_kv_heads == 0) ? cfg->n_heads : cfg->n_kv_heads;
}

TlmBudget tlm_calc_budget(const TlmConfig *cfg) {
    TlmBudget b;
    memset(&b, 0, sizeof(b));

    size_t d = cfg->dim;
    size_t h = cfg->hidden_dim;
    size_t L = cfg->n_layers;
    size_t V = cfg->vocab_size;
    size_t S = cfg->max_seq_len;
    size_t H = cfg->n_heads;
    size_t H_kv = resolve_kv_heads(cfg);
    size_t head_dim = (H > 0) ? (d / H) : 0;
    size_t kv_dim = H_kv * head_dim;

    b.n_kv_heads = H_kv;
    b.kv_dim = kv_dim;

    /* Q and O stay [d x d]; K and V shrink to [kv_dim x d] under GQA */
    size_t per_layer_linear = (2U * d * d) + (2U * kv_dim * d) + (3U * d * h);
    b.linear_params = L * per_layer_linear;
    b.embed_params = V * d; /* Weight-tied LM head */
    b.total_params = b.linear_params + b.embed_params;

    /* Embeddings stored in INT8 for ternary/INT8 modes, FP32 for FP32 mode */
    b.weight_bytes_fp32 = b.total_params * sizeof(float);
    b.weight_bytes_int8 = b.total_params * sizeof(int8_t);

    size_t mat_attn_2bit = 2U * ternary_matrix_bytes(d, d, TWEIGHT_TERNARY_2BIT) +
                           2U * ternary_matrix_bytes(kv_dim, d, TWEIGHT_TERNARY_2BIT);
    size_t mat_ffn_2bit = 2U * ternary_matrix_bytes(h, d, TWEIGHT_TERNARY_2BIT) +
                          ternary_matrix_bytes(d, h, TWEIGHT_TERNARY_2BIT);
    b.weight_bytes_2bit = b.embed_params + L * (mat_attn_2bit + mat_ffn_2bit);

    size_t mat_attn_b3 = 2U * ternary_matrix_bytes(d, d, TWEIGHT_TERNARY_BASE3) +
                         2U * ternary_matrix_bytes(kv_dim, d, TWEIGHT_TERNARY_BASE3);
    size_t mat_ffn_b3 = 2U * ternary_matrix_bytes(h, d, TWEIGHT_TERNARY_BASE3) +
                        ternary_matrix_bytes(d, h, TWEIGHT_TERNARY_BASE3);
    b.weight_bytes_base3 = b.embed_params + L * (mat_attn_b3 + mat_ffn_b3);

    switch (cfg->weight_fmt) {
        case TWEIGHT_FP32:          b.weight_bytes_active = b.weight_bytes_fp32; break;
        case TWEIGHT_INT8:          b.weight_bytes_active = b.weight_bytes_int8; break;
        case TWEIGHT_TERNARY_2BIT:  b.weight_bytes_active = b.weight_bytes_2bit; break;
        case TWEIGHT_TERNARY_BASE3: b.weight_bytes_active = b.weight_bytes_base3; break;
    }

    b.scale_bytes = (L * 7U + 1U) * sizeof(float);
    b.norm_bytes = (L * 2U + 1U) * d * sizeof(float);

    size_t kv_elems = 2U * L * S * kv_dim;
    size_t kv_scales = 2U * L * S * H_kv;
    b.kv_bytes_fp32 = kv_elems * sizeof(float);
    b.kv_bytes_int8_f32s = kv_elems * sizeof(int8_t) + kv_scales * sizeof(float);
    b.kv_bytes_int8_f16s = kv_elems * sizeof(int8_t) + kv_scales * sizeof(uint16_t);

    if (!cfg->kv_int8) {
        b.kv_bytes_active = b.kv_bytes_fp32;
    } else if (cfg->kv_scale_fp16) {
        b.kv_bytes_active = b.kv_bytes_int8_f16s;
    } else {
        b.kv_bytes_active = b.kv_bytes_int8_f32s;
    }

    size_t max_q_in = (d > h) ? d : h;
    size_t scratch = 0;
    scratch += align16(d * sizeof(float));         /* x */
    scratch += align16(d * sizeof(float));         /* xb */
    scratch += align16(d * sizeof(float));         /* xb2 */
    scratch += align16(h * sizeof(float));         /* hb */
    scratch += align16(h * sizeof(float));         /* hb2 */
    scratch += align16(d * sizeof(float));         /* q */
    scratch += align16(kv_dim * sizeof(float));    /* k */
    scratch += align16(kv_dim * sizeof(float));    /* v */
    scratch += align16(H * S * sizeof(float));     /* att */
    scratch += align16(V * sizeof(float));         /* logits */
    scratch += align16(max_q_in * sizeof(int8_t)); /* x_q */
    b.scratch_bytes = scratch;

    if (cfg->kv_in_psram) {
        b.total_sram_bytes = b.scratch_bytes + cfg->sram_tile_bytes;
        b.total_psram_bytes = b.weight_bytes_active + b.kv_bytes_active;
    } else {
        b.total_sram_bytes = b.scratch_bytes + b.kv_bytes_active + cfg->sram_tile_bytes;
        b.total_psram_bytes = b.weight_bytes_active;
    }
    return b;
}

static uint8_t *alloc_bump(uint8_t **ptr, size_t nbytes) {
    uint8_t *out = *ptr;
    *ptr += align16(nbytes);
    return out;
}

static void fill_random_weights(
    uint8_t *dst,
    size_t rows,
    size_t cols,
    TernaryFormat fmt,
    uint32_t *rng
) {
    size_t nbytes = ternary_matrix_bytes(rows, cols, fmt);
    if (fmt == TWEIGHT_FP32) {
        float *f = (float *)dst;
        size_t total = rows * cols;
        for (size_t i = 0; i < total; ++i) {
            f[i] = ((float)(xorshift32(rng) & 0xFFFFU) / 32768.0f - 1.0f) * 0.05f;
        }
    } else if (fmt == TWEIGHT_INT8) {
        int8_t *q = (int8_t *)dst;
        size_t total = rows * cols;
        for (size_t i = 0; i < total; ++i) {
            q[i] = (int8_t)((int32_t)(xorshift32(rng) % 255U) - 127);
        }
    } else if (fmt == TWEIGHT_TERNARY_2BIT) {
        for (size_t i = 0; i < nbytes; ++i) {
            uint32_t r = xorshift32(rng);
            uint8_t byte = 0;
            for (int k = 0; k < 4; ++k) {
                uint8_t code = (uint8_t)((r >> (k * 8)) % 3U);
                byte |= (uint8_t)(code << (k * 2));
            }
            dst[i] = byte;
        }
    } else if (fmt == TWEIGHT_TERNARY_BASE3) {
        for (size_t i = 0; i < nbytes; ++i) {
            dst[i] = (uint8_t)(xorshift32(rng) % 243U);
        }
    }
}

int tlm_init_synthetic(TlmModel *m, const TlmConfig *cfg, uint32_t seed) {
    memset(m, 0, sizeof(*m));
    if (!cfg || cfg->dim == 0 || cfg->n_heads == 0 || (cfg->dim % cfg->n_heads) != 0) {
        return -1;
    }

    size_t H_kv = resolve_kv_heads(cfg);
    if (H_kv == 0 || (cfg->n_heads % H_kv) != 0) {
        return -1;
    }

    ternary_init_luts();
    m->cfg = *cfg;
    m->n_kv_heads = H_kv;
    size_t head_dim = cfg->dim / cfg->n_heads;
    m->kv_dim = H_kv * head_dim;

    TlmBudget b = tlm_calc_budget(cfg);

    size_t d = cfg->dim;
    size_t kv_dim = m->kv_dim;
    size_t h = cfg->hidden_dim;
    size_t L = cfg->n_layers;
    size_t V = cfg->vocab_size;
    size_t S = cfg->max_seq_len;

    /* Compute aligned weight blob size */
    size_t w_total = align16(V * d * sizeof(int8_t)) + align16(d * sizeof(float));
    w_total += align16(L * sizeof(TlmLayerWeights));
    size_t sz_dd   = align16(ternary_matrix_bytes(d, d, cfg->weight_fmt));
    size_t sz_kvd  = align16(ternary_matrix_bytes(kv_dim, d, cfg->weight_fmt));
    size_t sz_hd   = align16(ternary_matrix_bytes(h, d, cfg->weight_fmt));
    size_t sz_dh   = align16(ternary_matrix_bytes(d, h, cfg->weight_fmt));
    w_total += L * (2U * sz_dd + 2U * sz_kvd + 2U * sz_hd + sz_dh + 2U * align16(d * sizeof(float)));

    size_t sram_arena_bytes = b.scratch_bytes + cfg->sram_tile_bytes + 512U;
    size_t kv_arena_bytes = b.kv_bytes_active + 256U;
    if (!cfg->kv_in_psram) {
        sram_arena_bytes += kv_arena_bytes;
    }

    m->owned_weights = (uint8_t *)calloc(1, w_total);
    m->owned_arena = (uint8_t *)calloc(1, sram_arena_bytes);
    if (cfg->kv_in_psram) {
        m->owned_kv_psram = (uint8_t *)calloc(1, kv_arena_bytes);
    }
    if (!m->owned_weights || !m->owned_arena || (cfg->kv_in_psram && !m->owned_kv_psram)) {
        tlm_free(m);
        return -2;
    }

    uint32_t rng = seed ? seed : 0x13579BDFU;
    uint8_t *wp = m->owned_weights;

    int8_t *emb = (int8_t *)alloc_bump(&wp, V * d * sizeof(int8_t));
    for (size_t i = 0; i < V * d; ++i) {
        emb[i] = (int8_t)((int32_t)(xorshift32(&rng) % 255U) - 127);
    }
    m->tok_embed_q = emb;
    m->tok_embed_scale = 0.02f / 127.0f;

    float *nf = (float *)alloc_bump(&wp, d * sizeof(float));
    for (size_t i = 0; i < d; ++i) nf[i] = 1.0f;
    m->norm_final = nf;

    m->layers = (TlmLayerWeights *)alloc_bump(&wp, L * sizeof(TlmLayerWeights));
    for (size_t l = 0; l < L; ++l) {
        TlmLayerWeights *lw = &m->layers[l];
        uint8_t *p;

        p = alloc_bump(&wp, sz_dd);  fill_random_weights(p, d, d, cfg->weight_fmt, &rng);      lw->wq = p;
        p = alloc_bump(&wp, sz_kvd); fill_random_weights(p, kv_dim, d, cfg->weight_fmt, &rng); lw->wk = p;
        p = alloc_bump(&wp, sz_kvd); fill_random_weights(p, kv_dim, d, cfg->weight_fmt, &rng); lw->wv = p;
        p = alloc_bump(&wp, sz_dd);  fill_random_weights(p, d, d, cfg->weight_fmt, &rng);      lw->wo = p;

        p = alloc_bump(&wp, sz_hd); fill_random_weights(p, h, d, cfg->weight_fmt, &rng); lw->w_gate = p;
        p = alloc_bump(&wp, sz_hd); fill_random_weights(p, h, d, cfg->weight_fmt, &rng); lw->w_up = p;
        p = alloc_bump(&wp, sz_dh); fill_random_weights(p, d, h, cfg->weight_fmt, &rng); lw->w_down = p;

        lw->s_q = lw->s_k = lw->s_v = lw->s_o = 0.02f;
        lw->s_gate = lw->s_up = lw->s_down = 0.02f;

        float *na = (float *)alloc_bump(&wp, d * sizeof(float));
        float *nb = (float *)alloc_bump(&wp, d * sizeof(float));
        for (size_t i = 0; i < d; ++i) { na[i] = 1.0f; nb[i] = 1.0f; }
        lw->norm_attn = na;
        lw->norm_ffn = nb;
    }

    uint8_t *ap = m->owned_arena;
    size_t max_q_in = (d > h) ? d : h;
    m->x      = (float *)alloc_bump(&ap, d * sizeof(float));
    m->xb     = (float *)alloc_bump(&ap, d * sizeof(float));
    m->xb2    = (float *)alloc_bump(&ap, d * sizeof(float));
    m->hb     = (float *)alloc_bump(&ap, h * sizeof(float));
    m->hb2    = (float *)alloc_bump(&ap, h * sizeof(float));
    m->q      = (float *)alloc_bump(&ap, d * sizeof(float));
    m->k      = (float *)alloc_bump(&ap, kv_dim * sizeof(float));
    m->v      = (float *)alloc_bump(&ap, kv_dim * sizeof(float));
    m->att    = (float *)alloc_bump(&ap, cfg->n_heads * S * sizeof(float));
    m->logits = (float *)alloc_bump(&ap, V * sizeof(float));
    m->x_q    = (int8_t *)alloc_bump(&ap, max_q_in * sizeof(int8_t));
    if (cfg->sram_tile_bytes > 0) {
        m->sram_tile = alloc_bump(&ap, cfg->sram_tile_bytes);
    }

    uint8_t *kvp = cfg->kv_in_psram ? m->owned_kv_psram : ap;
    size_t kv_elems = L * S * kv_dim;
    size_t kv_scales = L * S * H_kv;
    if (cfg->kv_int8) {
        m->k_cache_i8 = (int8_t *)alloc_bump(&kvp, kv_elems * sizeof(int8_t));
        m->v_cache_i8 = (int8_t *)alloc_bump(&kvp, kv_elems * sizeof(int8_t));
        if (cfg->kv_scale_fp16) {
            m->k_scale_f16 = (uint16_t *)alloc_bump(&kvp, kv_scales * sizeof(uint16_t));
            m->v_scale_f16 = (uint16_t *)alloc_bump(&kvp, kv_scales * sizeof(uint16_t));
        } else {
            m->k_scale_f32 = (float *)alloc_bump(&kvp, kv_scales * sizeof(float));
            m->v_scale_f32 = (float *)alloc_bump(&kvp, kv_scales * sizeof(float));
        }
    } else {
        m->k_cache_f32 = (float *)alloc_bump(&kvp, kv_elems * sizeof(float));
        m->v_cache_f32 = (float *)alloc_bump(&kvp, kv_elems * sizeof(float));
    }

    return 0;
}

void tlm_free(TlmModel *m) {
    if (!m) return;
    free(m->owned_weights);
    free(m->owned_arena);
    free(m->owned_kv_psram);
    free(m->owned_kv_v);
    memset(m, 0, sizeof(*m));
}

static void rmsnorm(float *out, const float *x, const float *weight, size_t n) {
    float ss = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        ss += x[i] * x[i];
    }
    float inv = 1.0f / sqrtf(ss / (float)n + 1e-5f);
    for (size_t i = 0; i < n; ++i) {
        out[i] = weight[i] * (inv * x[i]);
    }
}

static void softmax(float *x, size_t n) {
    float max_val = x[0];
    for (size_t i = 1; i < n; ++i) {
        if (x[i] > max_val) max_val = x[i];
    }
    float sum = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }
    float inv = 1.0f / sum;
    for (size_t i = 0; i < n; ++i) {
        x[i] *= inv;
    }
}

#define TLM_ROPE_CACHE_MAX_PAIRS 128U

typedef struct {
    size_t head_dim;
    size_t n_pairs;
    float cos_tab[TLM_ROPE_CACHE_MAX_PAIRS];
    float sin_tab[TLM_ROPE_CACHE_MAX_PAIRS];
    int valid;
} TlmRopeCache;

static void prepare_rope_cache(TlmRopeCache *rc, size_t head_dim, size_t pos) {
    size_t n_pairs = head_dim / 2U;
    rc->head_dim = head_dim;
    rc->n_pairs = n_pairs;
    if (n_pairs > TLM_ROPE_CACHE_MAX_PAIRS || head_dim == 0) {
        rc->valid = 0;
        return;
    }
    /* One powf + head_dim/2 sin/cos per token instead of per layer & per head. */
    float step = powf(10000.0f, -2.0f / (float)head_dim);
    float freq = 1.0f;
    float fpos = (float)pos;
    for (size_t k = 0; k < n_pairs; ++k) {
        float angle = fpos * freq;
        rc->cos_tab[k] = cosf(angle);
        rc->sin_tab[k] = sinf(angle);
        freq *= step;
    }
    rc->valid = 1;
}

static void apply_rope_vec(
    float *vec,
    size_t vec_dim,
    size_t head_dim,
    size_t pos,
    const TlmRopeCache *rc
) {
    if (rc && rc->valid && rc->head_dim == head_dim) {
        size_t n_pairs = rc->n_pairs;
        for (size_t h_off = 0; h_off < vec_dim; h_off += head_dim) {
            float *hv = vec + h_off;
            for (size_t k = 0; k < n_pairs; ++k) {
                float fcr = rc->cos_tab[k];
                float fci = rc->sin_tab[k];
                float v0 = hv[2U * k];
                float v1 = hv[2U * k + 1U];
                hv[2U * k]      = v0 * fcr - v1 * fci;
                hv[2U * k + 1U] = v0 * fci + v1 * fcr;
            }
        }
        return;
    }
    /* Fallback for head_dim > 256 (still avoids per-pair powf). */
    float step = powf(10000.0f, -2.0f / (float)head_dim);
    float fpos = (float)pos;
    for (size_t h_off = 0; h_off < vec_dim; h_off += head_dim) {
        float *hv = vec + h_off;
        float freq = 1.0f;
        for (size_t i = 0; i < head_dim; i += 2U) {
            float angle = fpos * freq;
            float fcr = cosf(angle);
            float fci = sinf(angle);
            float v0 = hv[i], v1 = hv[i + 1U];
            hv[i]      = v0 * fcr - v1 * fci;
            hv[i + 1U] = v0 * fci + v1 * fcr;
            freq *= step;
        }
    }
}

static void run_quantized_slice(
    TernaryFormat fmt,
    const uint8_t *w,
    const int8_t *x_q,
    float scale_w,
    float scale_x,
    float *y,
    size_t row_start,
    size_t row_end,
    size_t cols
) {
    size_t n_rows = row_end - row_start;
    if (n_rows == 0) return;
    if (fmt == TWEIGHT_INT8) {
        const int8_t *wi = (const int8_t *)w + row_start * cols;
        matvec_int8(wi, x_q, scale_w, scale_x, y + row_start, n_rows, cols);
    } else if (fmt == TWEIGHT_TERNARY_BASE3) {
        size_t rb = ternary_row_bytes(cols, TWEIGHT_TERNARY_BASE3);
        matvec_ternary_base3_simd(
            w + row_start * rb, x_q, scale_w, scale_x, y + row_start, n_rows, cols
        );
    } else {
        size_t rb = ternary_row_bytes(cols, TWEIGHT_TERNARY_2BIT);
        matvec_ternary_2bit_simd(
            w + row_start * rb, x_q, scale_w, scale_x, y + row_start, n_rows, cols
        );
    }
}

#if defined(TLM_DUAL_CORE_ESP32)
typedef struct {
    TernaryFormat fmt;
    const uint8_t *w;
    const int8_t *x_q;
    float scale_w;
    float scale_x;
    float *y;
    size_t row_start;
    size_t row_end;
    size_t cols;
    TaskHandle_t caller;
    int done;
} TlmDcJob;

static TaskHandle_t g_dc_worker = NULL;
static volatile TlmDcJob g_dc_job;
static volatile int g_dc_active = 0;

static void tlm_dc_worker_task(void *arg) {
    (void)arg;
    for (;;) {
        /* Sleep until caller assigns a row slice so IDLE0 feeds the TWDT. */
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
        TernaryFormat fmt = g_dc_job.fmt;
        const uint8_t *w = g_dc_job.w;
        const int8_t *x_q = g_dc_job.x_q;
        float scale_w = g_dc_job.scale_w;
        float scale_x = g_dc_job.scale_x;
        float *y = g_dc_job.y;
        size_t row_start = g_dc_job.row_start;
        size_t row_end = g_dc_job.row_end;
        size_t cols = g_dc_job.cols;
        TaskHandle_t caller = g_dc_job.caller;

        run_quantized_slice(fmt, w, x_q, scale_w, scale_x, y, row_start, row_end, cols);
        __sync_synchronize();
        g_dc_job.done = 1;
        xTaskNotifyGive(caller);
    }
}

int tlm_dualcore_init(void) {
    if (g_dc_active && g_dc_worker != NULL) {
        return 1;
    }
#if defined(portNUM_PROCESSORS) && (portNUM_PROCESSORS > 1)
    /* Pre-initialize decode LUTs before starting worker to avoid init race. */
    ternary_init_luts();
    {
        uint8_t dw = 0;
        int8_t dx = 0;
        float dy = 0.0f;
        matvec_ternary_base3_simd(&dw, &dx, 1.0f, 1.0f, &dy, 0, 1);
    }
    BaseType_t ok = xTaskCreatePinnedToCore(
        tlm_dc_worker_task,
        "tlm_dc_w",
        4096,
        NULL,
        1,
        &g_dc_worker,
        0
    );
    if (ok == pdPASS && g_dc_worker != NULL) {
        g_dc_active = 1;
        return 1;
    }
    g_dc_worker = NULL;
#endif
    g_dc_active = 0;
    return 0;
}

int tlm_dualcore_enabled(void) {
    return g_dc_active;
}
#endif /* TLM_DUAL_CORE_ESP32 */

static void quantized_linear_dispatch(
    TernaryFormat fmt,
    const uint8_t *w,
    const int8_t *x_q,
    float scale_w,
    float scale_x,
    float *y,
    size_t rows,
    size_t cols
) {
#if defined(TLM_DUAL_CORE_ESP32)
    /* Split rows across Core 1 (caller) and Core 0 (worker), aligned to 4 rows
     * to match 4-row register blocking. Skip tiny projections to avoid IPC overhead. */
    if (g_dc_active && rows >= 64U && xPortGetCoreID() != 0) {
        size_t mid = (rows / 2U) & ~(size_t)3U;
        if (mid > 0 && mid < rows) {
            g_dc_job.fmt = fmt;
            g_dc_job.w = w;
            g_dc_job.x_q = x_q;
            g_dc_job.scale_w = scale_w;
            g_dc_job.scale_x = scale_x;
            g_dc_job.y = y;
            g_dc_job.row_start = mid;
            g_dc_job.row_end = rows;
            g_dc_job.cols = cols;
            g_dc_job.caller = xTaskGetCurrentTaskHandle();
            g_dc_job.done = 0;
            __sync_synchronize();
            xTaskNotifyGive(g_dc_worker);

            run_quantized_slice(fmt, w, x_q, scale_w, scale_x, y, 0, mid, cols);

            while (!g_dc_job.done) {
                ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
            }
            __sync_synchronize();
            return;
        }
    }
#endif
    run_quantized_slice(fmt, w, x_q, scale_w, scale_x, y, 0, rows, cols);
}

static void linear_dispatch(
    const TlmModel *m,
    const uint8_t *w,
    float scale_w,
    const float *x_f32,
    float scale_x_q,
    float *y,
    size_t rows,
    size_t cols
) {
    TernaryFormat fmt = m->cfg.weight_fmt;
    if (fmt == TWEIGHT_FP32) {
        matvec_fp32((const float *)w, x_f32, y, rows, cols);
    } else if (fmt == TWEIGHT_INT8) {
        quantized_linear_dispatch(TWEIGHT_INT8, w, m->x_q, scale_w, scale_x_q, y, rows, cols);
    } else if (m->cfg.sram_tile_bytes > 0) {
        matvec_ternary_tiled(
            w, m->x_q, scale_w, scale_x_q, y, rows, cols, fmt,
            m->sram_tile, m->cfg.sram_tile_bytes
        );
    } else {
        quantized_linear_dispatch(fmt, w, m->x_q, scale_w, scale_x_q, y, rows, cols);
    }
}

const float *tlm_forward(TlmModel *m, size_t token, size_t pos) {
    size_t d = m->cfg.dim;
    size_t kv_dim = m->kv_dim;
    size_t h = m->cfg.hidden_dim;
    size_t L = m->cfg.n_layers;
    size_t V = m->cfg.vocab_size;
    size_t S = m->cfg.max_seq_len;
    size_t H = m->cfg.n_heads;
    size_t H_kv = m->n_kv_heads;
    size_t group_size = H / H_kv;
    size_t head_dim = d / H;
    float inv_sqrt_hd = 1.0f / sqrtf((float)head_dim);

    if (token >= V) token = 0;
    if (pos >= S) pos = S - 1U;

    TlmRopeCache rope_cache;
    prepare_rope_cache(&rope_cache, head_dim, pos);

    /* 1. Token embedding lookup (dequantize INT8 row into m->x) */
    const int8_t *emb_row = m->tok_embed_q + token * d;
    for (size_t i = 0; i < d; ++i) {
        m->x[i] = (float)emb_row[i] * m->tok_embed_scale;
    }

    /* 2. Transformer layers */
    for (size_t l = 0; l < L; ++l) {
        const TlmLayerWeights *lw = &m->layers[l];
        rmsnorm(m->xb, m->x, lw->norm_attn, d);

        float sx = 0.0f;
        if (m->cfg.weight_fmt != TWEIGHT_FP32) {
            sx = quantize_vec_int8(m->xb, m->x_q, d);
        }

        linear_dispatch(m, lw->wq, lw->s_q, m->xb, sx, m->q, d, d);
        linear_dispatch(m, lw->wk, lw->s_k, m->xb, sx, m->k, kv_dim, d);
        linear_dispatch(m, lw->wv, lw->s_v, m->xb, sx, m->v, kv_dim, d);

        apply_rope_vec(m->q, d, head_dim, pos, &rope_cache);
        apply_rope_vec(m->k, kv_dim, head_dim, pos, &rope_cache);

        /* Store K, V into cache (SRAM or PSRAM) */
        size_t kv_base = (l * S + pos) * kv_dim;
        if (m->cfg.kv_int8) {
            for (size_t kvh = 0; kvh < H_kv; ++kvh) {
                size_t s_idx = (l * S + pos) * H_kv + kvh;
                float ks = quantize_vec_int8(
                    m->k + kvh * head_dim, m->k_cache_i8 + kv_base + kvh * head_dim, head_dim
                );
                float vs = quantize_vec_int8(
                    m->v + kvh * head_dim, m->v_cache_i8 + kv_base + kvh * head_dim, head_dim
                );
                if (m->cfg.kv_scale_fp16) {
                    m->k_scale_f16[s_idx] = tlm_f32_to_f16(ks);
                    m->v_scale_f16[s_idx] = tlm_f32_to_f16(vs);
                } else {
                    m->k_scale_f32[s_idx] = ks;
                    m->v_scale_f32[s_idx] = vs;
                }
            }
        } else {
            memcpy(m->k_cache_f32 + kv_base, m->k, kv_dim * sizeof(float));
            memcpy(m->v_cache_f32 + kv_base, m->v, kv_dim * sizeof(float));
        }

        /* Causal Grouped-Query Attention (GQA) */
        for (size_t hd = 0; hd < H; ++hd) {
            size_t kvh = hd / group_size;
            const float *qh = m->q + hd * head_dim;
            float *att_h = m->att + hd * S;
            for (size_t t = 0; t <= pos; ++t) {
                size_t t_base = (l * S + t) * kv_dim + kvh * head_dim;
                float score = 0.0f;
                if (m->cfg.kv_int8) {
                    const int8_t *kh = m->k_cache_i8 + t_base;
                    size_t s_idx = (l * S + t) * H_kv + kvh;
                    float ks = m->cfg.kv_scale_fp16
                                   ? tlm_f16_to_f32(m->k_scale_f16[s_idx])
                                   : m->k_scale_f32[s_idx];
                    for (size_t i = 0; i < head_dim; ++i) {
                        score += qh[i] * ((float)kh[i] * ks);
                    }
                } else {
                    const float *kh = m->k_cache_f32 + t_base;
                    for (size_t i = 0; i < head_dim; ++i) {
                        score += qh[i] * kh[i];
                    }
                }
                att_h[t] = score * inv_sqrt_hd;
            }
            softmax(att_h, pos + 1U);

            float *out_h = m->xb + hd * head_dim;
            memset(out_h, 0, head_dim * sizeof(float));
            for (size_t t = 0; t <= pos; ++t) {
                float a = att_h[t];
                size_t t_base = (l * S + t) * kv_dim + kvh * head_dim;
                if (m->cfg.kv_int8) {
                    const int8_t *vh = m->v_cache_i8 + t_base;
                    size_t s_idx = (l * S + t) * H_kv + kvh;
                    float vs = (m->cfg.kv_scale_fp16
                                    ? tlm_f16_to_f32(m->v_scale_f16[s_idx])
                                    : m->v_scale_f32[s_idx]) * a;
                    for (size_t i = 0; i < head_dim; ++i) {
                        out_h[i] += vs * (float)vh[i];
                    }
                } else {
                    const float *vh = m->v_cache_f32 + t_base;
                    for (size_t i = 0; i < head_dim; ++i) {
                        out_h[i] += a * vh[i];
                    }
                }
            }
        }

        if (m->cfg.weight_fmt != TWEIGHT_FP32) {
            sx = quantize_vec_int8(m->xb, m->x_q, d);
        }
        linear_dispatch(m, lw->wo, lw->s_o, m->xb, sx, m->xb2, d, d);
        for (size_t i = 0; i < d; ++i) {
            m->x[i] += m->xb2[i];
        }

        /* SwiGLU FFN */
        rmsnorm(m->xb, m->x, lw->norm_ffn, d);
        if (m->cfg.weight_fmt != TWEIGHT_FP32) {
            sx = quantize_vec_int8(m->xb, m->x_q, d);
        }
        linear_dispatch(m, lw->w_gate, lw->s_gate, m->xb, sx, m->hb, h, d);
        linear_dispatch(m, lw->w_up, lw->s_up, m->xb, sx, m->hb2, h, d);
        for (size_t i = 0; i < h; ++i) {
            float g = m->hb[i];
            float silu = g / (1.0f + expf(-g));
            m->hb[i] = silu * m->hb2[i];
        }

        if (m->cfg.weight_fmt != TWEIGHT_FP32) {
            sx = quantize_vec_int8(m->hb, m->x_q, h);
        }
        linear_dispatch(m, lw->w_down, lw->s_down, m->hb, sx, m->xb, d, h);
        for (size_t i = 0; i < d; ++i) {
            m->x[i] += m->xb[i];
        }
    }

    /* 3. Final norm + weight-tied INT8 LM head */
    rmsnorm(m->x, m->x, m->norm_final, d);
    float sx_lm = quantize_vec_int8(m->x, m->x_q, d);
    quantized_linear_dispatch(
        TWEIGHT_INT8, (const uint8_t *)m->tok_embed_q, m->x_q,
        m->tok_embed_scale, sx_lm, m->logits, V, d
    );
    return m->logits;
}

static const char *fit_mark_psram(
    size_t sram_bytes, size_t psram_bytes,
    size_t sram_lim, size_t psram_lim
) {
    return (sram_bytes <= sram_lim && psram_bytes <= psram_lim) ? "FIT" : "NO ";
}

void tlm_print_budget(const char *label, const TlmConfig *cfg) {
    TlmBudget b = tlm_calc_budget(cfg);
    double mparams = (double)b.total_params / 1e6;
    double mb_b3   = (double)b.weight_bytes_base3 / (1024.0 * 1024.0);
    double kb_kv32 = (double)b.kv_bytes_fp32 / 1024.0;
    double kb_kv8  = (double)b.kv_bytes_int8_f16s / 1024.0;
    double kb_sram = (double)b.total_sram_bytes / 1024.0;
    double mb_ext  = (double)b.total_psram_bytes / (1024.0 * 1024.0);

    /* WROOM: 0 MB PSRAM, ~2.5 MB usable Flash weights partition (4 MB Flash), 320 KB usable SRAM */
    const char *wroom = (!cfg->kv_in_psram &&
                         b.weight_bytes_active <= (2560U * 1024U) &&
                         b.total_sram_bytes <= (320U * 1024U))
                            ? "FIT"
                            : "NO ";
    const char *cam = fit_mark_psram(b.total_sram_bytes, b.total_psram_bytes, 320U * 1024U, 4U * 1024U * 1024U);
    const char *s3  = fit_mark_psram(b.total_sram_bytes, b.total_psram_bytes, 320U * 1024U, 8U * 1024U * 1024U);
    const char *p4  = fit_mark_psram(b.total_sram_bytes, b.total_psram_bytes, 768U * 1024U, 32U * 1024U * 1024U);

    printf(
        "%-17s | %5.2fM | %zu/%-2zu | %5.2f MB | %4.0f/%-4.0f KB | %5.0f KB | %5.2f MB | %s | %s | %s | %s\n",
        label,
        mparams,
        cfg->n_heads, b.n_kv_heads,
        mb_b3,
        kb_kv32, kb_kv8,
        kb_sram,
        mb_ext,
        wroom, cam, s3, p4
    );
}
