#define _POSIX_C_SOURCE 199309L

#include "ternary_matvec.h"
#include "tiny_transformer.h"
#include "tlm_io.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/*
 * Zero-dependency pure C11 BitNet b1.58 STE trainer for SLMinferenceEngine.
 *
 * Trains the exact architecture implemented in src/tiny_transformer.c:
 *   RMSNorm -> RoPE -> Causal GQA -> SwiGLU -> Weight-tied INT8 LM head
 * with BitNet b1.58 absmean ternary weights {-1, 0, +1} and INT8 activations
 * using Straight-Through Estimator (STE), then exports a self-contained .tlm
 * binary (including vocab) using base-3 dense packing (1.60 bits/weight).
 */

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint32_t g_rng = 0x51A7BEEFU;
static uint32_t rng_u32(void) {
    uint32_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    g_rng = x;
    return x;
}

static float rng_uniform(void) {
    return (float)(rng_u32() & 0xFFFFFFU) / (float)0x1000000U;
}

static float rng_normal(float std) {
    float u1 = rng_uniform();
    float u2 = rng_uniform();
    if (u1 < 1e-7f) u1 = 1e-7f;
    return std * sqrtf(-2.0f * logf(u1)) * cosf(6.283185307f * u2);
}

/* ---- Param container (float master weights + AdamW state) ---- */
typedef struct {
    size_t n;
    float *w;
    float *g;
    float *m;
    float *v;
    float *wq; /* Temporary quantized weight buffer for BitNet forward/bwd */
} Param;

static void param_alloc(Param *p, size_t n, float init_std, int is_one) {
    p->n = n;
    p->w  = (float *)calloc(n, sizeof(float));
    p->g  = (float *)calloc(n, sizeof(float));
    p->m  = (float *)calloc(n, sizeof(float));
    p->v  = (float *)calloc(n, sizeof(float));
    p->wq = (float *)calloc(n, sizeof(float));
    if (is_one) {
        for (size_t i = 0; i < n; ++i) p->w[i] = 1.0f;
    } else if (init_std > 0.0f) {
        for (size_t i = 0; i < n; ++i) p->w[i] = rng_normal(init_std);
    }
}

static void param_free(Param *p) {
    free(p->w); free(p->g); free(p->m); free(p->v); free(p->wq);
    memset(p, 0, sizeof(*p));
}

typedef struct {
    Param norm_attn;
    Param norm_ffn;
    Param wq, wk, wv, wo;
    Param w_gate, w_up, w_down;
} LayerParams;

typedef struct {
    size_t V, d, h, L, H, H_kv, kv_dim, head_dim, S;
    int bitnet_ste;
    Param emb;
    Param norm_final;
    LayerParams *layers;
    /* Sequence cache buffers for forward/backward over T <= S tokens */
    float *h_in;       /* [(L+1) * S * d] */
    float *xb;         /* [L * S * d] */
    float *xb_q;       /* [L * S * d] */
    float *q;          /* [L * S * d] */
    float *k;          /* [L * S * kv_dim] */
    float *v;          /* [L * S * kv_dim] */
    float *att;        /* [L * H * S * S] */
    float *attn_out;   /* [L * S * d] */
    float *attn_out_q; /* [L * S * d] */
    float *h_mid;      /* [L * S * d] */
    float *xf;         /* [L * S * d] */
    float *xf_q;       /* [L * S * d] */
    float *gate;       /* [L * S * h] */
    float *up;         /* [L * S * h] */
    float *ffn_act;    /* [L * S * h] */
    float *ffn_act_q;  /* [L * S * h] */
    float *x_final;    /* [S * d] */
    float *logits;     /* [S * V] */
    /* Scratch gradients */
    float *dx;         /* [S * d] */
    float *dx_next;    /* [S * d] */
    float *dlogits;    /* [S * V] */
    float *dq;         /* [S * d] */
    float *dk;         /* [S * kv_dim] */
    float *dv;         /* [S * kv_dim] */
    float *datt_out;   /* [S * d] */
    float *dgate;      /* [S * h] */
    float *dup;        /* [S * h] */
    float *dffn_act;   /* [S * h] */
    float *dxb;        /* [S * d] */
    float *da;         /* [S] */
} Trainer;

static void trainer_init(
    Trainer *tr, size_t V, size_t d, size_t h, size_t L,
    size_t H, size_t H_kv, size_t S, int bitnet_ste
) {
    memset(tr, 0, sizeof(*tr));
    tr->V = V; tr->d = d; tr->h = h; tr->L = L;
    tr->H = H; tr->H_kv = H_kv; tr->head_dim = d / H;
    tr->kv_dim = H_kv * tr->head_dim; tr->S = S;
    tr->bitnet_ste = bitnet_ste;

    float std_d = 1.0f / sqrtf((float)d);
    float std_h = 1.0f / sqrtf((float)h);
    param_alloc(&tr->emb, V * d, 0.04f, 0);
    param_alloc(&tr->norm_final, d, 0.0f, 1);

    tr->layers = (LayerParams *)calloc(L, sizeof(LayerParams));
    for (size_t l = 0; l < L; ++l) {
        LayerParams *lp = &tr->layers[l];
        param_alloc(&lp->norm_attn, d, 0.0f, 1);
        param_alloc(&lp->norm_ffn, d, 0.0f, 1);
        param_alloc(&lp->wq, d * d, std_d, 0);
        param_alloc(&lp->wk, tr->kv_dim * d, std_d, 0);
        param_alloc(&lp->wv, tr->kv_dim * d, std_d, 0);
        param_alloc(&lp->wo, d * d, std_d * 0.7f, 0);
        param_alloc(&lp->w_gate, h * d, std_d, 0);
        param_alloc(&lp->w_up, h * d, std_d, 0);
        param_alloc(&lp->w_down, d * h, std_h * 0.7f, 0);
    }

    tr->h_in       = (float *)calloc((L + 1U) * S * d, sizeof(float));
    tr->xb         = (float *)calloc(L * S * d, sizeof(float));
    tr->xb_q       = (float *)calloc(L * S * d, sizeof(float));
    tr->q          = (float *)calloc(L * S * d, sizeof(float));
    tr->k          = (float *)calloc(L * S * tr->kv_dim, sizeof(float));
    tr->v          = (float *)calloc(L * S * tr->kv_dim, sizeof(float));
    tr->att        = (float *)calloc(L * H * S * S, sizeof(float));
    tr->attn_out   = (float *)calloc(L * S * d, sizeof(float));
    tr->attn_out_q = (float *)calloc(L * S * d, sizeof(float));
    tr->h_mid      = (float *)calloc(L * S * d, sizeof(float));
    tr->xf         = (float *)calloc(L * S * d, sizeof(float));
    tr->xf_q       = (float *)calloc(L * S * d, sizeof(float));
    tr->gate       = (float *)calloc(L * S * h, sizeof(float));
    tr->up         = (float *)calloc(L * S * h, sizeof(float));
    tr->ffn_act    = (float *)calloc(L * S * h, sizeof(float));
    tr->ffn_act_q  = (float *)calloc(L * S * h, sizeof(float));
    tr->x_final    = (float *)calloc(S * d, sizeof(float));
    tr->logits     = (float *)calloc(S * V, sizeof(float));

    tr->dx       = (float *)calloc(S * d, sizeof(float));
    tr->dx_next  = (float *)calloc(S * d, sizeof(float));
    tr->dlogits  = (float *)calloc(S * V, sizeof(float));
    tr->dq       = (float *)calloc(S * d, sizeof(float));
    tr->dk       = (float *)calloc(S * tr->kv_dim, sizeof(float));
    tr->dv       = (float *)calloc(S * tr->kv_dim, sizeof(float));
    tr->datt_out = (float *)calloc(S * d, sizeof(float));
    tr->dgate    = (float *)calloc(S * h, sizeof(float));
    tr->dup      = (float *)calloc(S * h, sizeof(float));
    tr->dffn_act = (float *)calloc(S * h, sizeof(float));
    tr->dxb      = (float *)calloc(S * d, sizeof(float));
    tr->da       = (float *)calloc(S, sizeof(float));
}

static void trainer_free(Trainer *tr) {
    param_free(&tr->emb);
    param_free(&tr->norm_final);
    for (size_t l = 0; l < tr->L; ++l) {
        LayerParams *lp = &tr->layers[l];
        param_free(&lp->norm_attn); param_free(&lp->norm_ffn);
        param_free(&lp->wq); param_free(&lp->wk); param_free(&lp->wv); param_free(&lp->wo);
        param_free(&lp->w_gate); param_free(&lp->w_up); param_free(&lp->w_down);
    }
    free(tr->layers);
    free(tr->h_in); free(tr->xb); free(tr->xb_q);
    free(tr->q); free(tr->k); free(tr->v); free(tr->att);
    free(tr->attn_out); free(tr->attn_out_q); free(tr->h_mid);
    free(tr->xf); free(tr->xf_q); free(tr->gate); free(tr->up);
    free(tr->ffn_act); free(tr->ffn_act_q);
    free(tr->x_final); free(tr->logits);
    free(tr->dx); free(tr->dx_next); free(tr->dlogits);
    free(tr->dq); free(tr->dk); free(tr->dv); free(tr->datt_out);
    free(tr->dgate); free(tr->dup); free(tr->dffn_act);
    free(tr->dxb); free(tr->da);
}

static void for_each_param(Trainer *tr, void (*fn)(Param *, void *), void *ctx) {
    fn(&tr->emb, ctx);
    fn(&tr->norm_final, ctx);
    for (size_t l = 0; l < tr->L; ++l) {
        LayerParams *lp = &tr->layers[l];
        fn(&lp->norm_attn, ctx); fn(&lp->norm_ffn, ctx);
        fn(&lp->wq, ctx); fn(&lp->wk, ctx); fn(&lp->wv, ctx); fn(&lp->wo, ctx);
        fn(&lp->w_gate, ctx); fn(&lp->w_up, ctx); fn(&lp->w_down, ctx);
    }
}

static void zero_grad_cb(Param *p, void *ctx) {
    (void)ctx;
    memset(p->g, 0, p->n * sizeof(float));
}

static float prepare_weight_ste(Param *p, int bitnet_ste) {
    if (!bitnet_ste) {
        memcpy(p->wq, p->w, p->n * sizeof(float));
        return 1.0f;
    }
    double sum_abs = 0.0;
    for (size_t i = 0; i < p->n; ++i) sum_abs += (double)fabsf(p->w[i]);
    float gamma = (float)(sum_abs / (double)p->n);
    if (gamma < 1e-6f) gamma = 1e-6f;
    float inv = 1.0f / gamma;
    for (size_t i = 0; i < p->n; ++i) {
        int q = (int)lrintf(p->w[i] * inv);
        if (q > 1) q = 1;
        if (q < -1) q = -1;
        p->wq[i] = (float)q * gamma;
    }
    return gamma;
}

static void fake_quant_act_int8(const float *x, float *x_q, size_t n, int enabled) {
    if (!enabled) {
        memcpy(x_q, x, n * sizeof(float));
        return;
    }
    float max_abs = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        float a = fabsf(x[i]);
        if (a > max_abs) max_abs = a;
    }
    if (max_abs < 1e-12f) {
        memset(x_q, 0, n * sizeof(float));
        return;
    }
    float scale = max_abs / 127.0f;
    float inv = 127.0f / max_abs;
    for (size_t i = 0; i < n; ++i) {
        int q = (int)lrintf(x[i] * inv);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        x_q[i] = (float)q * scale;
    }
}

static void rmsnorm_fwd(float *out, const float *x, const float *w, size_t n) {
    float ss = 0.0f;
    for (size_t i = 0; i < n; ++i) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)n + 1e-5f);
    for (size_t i = 0; i < n; ++i) out[i] = w[i] * (x[i] * inv);
}

static void rmsnorm_bwd(
    const float *dy, const float *x, const float *w,
    float *dx, float *dw, size_t n
) {
    float ss = 0.0f;
    for (size_t i = 0; i < n; ++i) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)n + 1e-5f);
    float inv2 = inv * inv;
    float dot = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        float dyw = dy[i] * w[i];
        dot += dyw * x[i];
        dw[i] += dy[i] * (x[i] * inv);
    }
    float scale = (dot / (float)n) * inv2;
    for (size_t i = 0; i < n; ++i) {
        dx[i] += inv * (dy[i] * w[i] - x[i] * scale);
    }
}

static void rope_fwd(float *v, size_t dim, size_t head_dim, size_t pos) {
    for (size_t i = 0; i < dim; i += 2U) {
        float freq = 1.0f / powf(10000.0f, (float)(i % head_dim) / (float)head_dim);
        float angle = (float)pos * freq;
        float c = cosf(angle), s = sinf(angle);
        float v0 = v[i], v1 = v[i + 1];
        v[i]     = v0 * c - v1 * s;
        v[i + 1] = v0 * s + v1 * c;
    }
}

static void rope_bwd(float *dv, size_t dim, size_t head_dim, size_t pos) {
    for (size_t i = 0; i < dim; i += 2U) {
        float freq = 1.0f / powf(10000.0f, (float)(i % head_dim) / (float)head_dim);
        float angle = (float)pos * freq;
        float c = cosf(angle), s = sinf(angle);
        float g0 = dv[i], g1 = dv[i + 1];
        dv[i]     = g0 * c + g1 * s;
        dv[i + 1] = -g0 * s + g1 * c;
    }
}

static void matmul_seq_fwd(
    const float *wq, const float *x, float *y,
    size_t T, size_t out_dim, size_t in_dim
) {
    for (size_t t = 0; t < T; ++t) {
        const float *xt = x + t * in_dim;
        float *yt = y + t * out_dim;
        for (size_t r = 0; r < out_dim; ++r) {
            const float *wr = wq + r * in_dim;
            float acc = 0.0f;
            for (size_t c = 0; c < in_dim; ++c) acc += wr[c] * xt[c];
            yt[r] = acc;
        }
    }
}

static void matmul_seq_bwd(
    const float *wq, const float *x, const float *dy,
    float *dw, float *dx,
    size_t T, size_t out_dim, size_t in_dim
) {
    for (size_t t = 0; t < T; ++t) {
        const float *xt = x + t * in_dim;
        const float *dyt = dy + t * out_dim;
        float *dxt = dx + t * in_dim;
        for (size_t r = 0; r < out_dim; ++r) {
            float g = dyt[r];
            const float *wr = wq + r * in_dim;
            float *dwr = dw + r * in_dim;
            for (size_t c = 0; c < in_dim; ++c) {
                dwr[c] += g * xt[c];
                dxt[c] += wr[c] * g;
            }
        }
    }
}

static void prepare_all_ste(Trainer *tr) {
    for (size_t l = 0; l < tr->L; ++l) {
        LayerParams *lp = &tr->layers[l];
        prepare_weight_ste(&lp->wq, tr->bitnet_ste);
        prepare_weight_ste(&lp->wk, tr->bitnet_ste);
        prepare_weight_ste(&lp->wv, tr->bitnet_ste);
        prepare_weight_ste(&lp->wo, tr->bitnet_ste);
        prepare_weight_ste(&lp->w_gate, tr->bitnet_ste);
        prepare_weight_ste(&lp->w_up, tr->bitnet_ste);
        prepare_weight_ste(&lp->w_down, tr->bitnet_ste);
    }
}

/* Forward + backward on a single sequence; returns average loss over target tokens.
 * Tokens `in_ids[0..T-1]` predict `tgt_ids[0..T-1]` where `tgt_ids[t] < 0` means masked. */
static float forward_backward_seq(
    Trainer *tr,
    const size_t *in_ids,
    const int *tgt_ids,
    size_t T,
    int do_backward,
    size_t *out_n_targets
) {
    size_t V = tr->V, d = tr->d, h = tr->h, L = tr->L;
    size_t H = tr->H, H_kv = tr->H_kv, kv_dim = tr->kv_dim;
    size_t head_dim = tr->head_dim, S = tr->S;
    size_t group_size = H / H_kv;
    float inv_sqrt_hd = 1.0f / sqrtf((float)head_dim);

    /* 1. Embeddings */
    for (size_t t = 0; t < T; ++t) {
        memcpy(tr->h_in + t * d, tr->emb.w + in_ids[t] * d, d * sizeof(float));
    }

    /* 2. Transformer layers forward */
    for (size_t l = 0; l < L; ++l) {
        LayerParams *lp = &tr->layers[l];
        const float *x_l = tr->h_in + l * S * d;
        float *xb_l = tr->xb + l * S * d;
        float *xbq_l = tr->xb_q + l * S * d;
        float *q_l = tr->q + l * S * d;
        float *k_l = tr->k + l * S * kv_dim;
        float *v_l = tr->v + l * S * kv_dim;
        float *att_l = tr->att + l * H * S * S;
        float *ao_l = tr->attn_out + l * S * d;
        float *aoq_l = tr->attn_out_q + l * S * d;
        float *hmid_l = tr->h_mid + l * S * d;
        float *xf_l = tr->xf + l * S * d;
        float *xfq_l = tr->xf_q + l * S * d;
        float *gate_l = tr->gate + l * S * h;
        float *up_l = tr->up + l * S * h;
        float *fa_l = tr->ffn_act + l * S * h;
        float *faq_l = tr->ffn_act_q + l * S * h;
        float *x_next = tr->h_in + (l + 1U) * S * d;

        for (size_t t = 0; t < T; ++t) {
            rmsnorm_fwd(xb_l + t * d, x_l + t * d, lp->norm_attn.w, d);
            fake_quant_act_int8(xb_l + t * d, xbq_l + t * d, d, tr->bitnet_ste);
        }

        matmul_seq_fwd(lp->wq.wq, xbq_l, q_l, T, d, d);
        matmul_seq_fwd(lp->wk.wq, xbq_l, k_l, T, kv_dim, d);
        matmul_seq_fwd(lp->wv.wq, xbq_l, v_l, T, kv_dim, d);

        for (size_t t = 0; t < T; ++t) {
            rope_fwd(q_l + t * d, d, head_dim, t);
            rope_fwd(k_l + t * kv_dim, kv_dim, head_dim, t);
        }

        /* Causal GQA attention */
        for (size_t t = 0; t < T; ++t) {
            for (size_t hd = 0; hd < H; ++hd) {
                size_t kvh = hd / group_size;
                const float *qt = q_l + t * d + hd * head_dim;
                float *a_row = att_l + (hd * S + t) * S;
                float max_s = -1e30f;
                for (size_t j = 0; j <= t; ++j) {
                    const float *kj = k_l + j * kv_dim + kvh * head_dim;
                    float sc = 0.0f;
                    for (size_t i = 0; i < head_dim; ++i) sc += qt[i] * kj[i];
                    sc *= inv_sqrt_hd;
                    a_row[j] = sc;
                    if (sc > max_s) max_s = sc;
                }
                float sum = 0.0f;
                for (size_t j = 0; j <= t; ++j) {
                    a_row[j] = expf(a_row[j] - max_s);
                    sum += a_row[j];
                }
                float inv_sum = 1.0f / sum;
                for (size_t j = 0; j <= t; ++j) a_row[j] *= inv_sum;

                float *out_h = ao_l + t * d + hd * head_dim;
                memset(out_h, 0, head_dim * sizeof(float));
                for (size_t j = 0; j <= t; ++j) {
                    float a = a_row[j];
                    const float *vj = v_l + j * kv_dim + kvh * head_dim;
                    for (size_t i = 0; i < head_dim; ++i) out_h[i] += a * vj[i];
                }
            }
            fake_quant_act_int8(ao_l + t * d, aoq_l + t * d, d, tr->bitnet_ste);
        }

        matmul_seq_fwd(lp->wo.wq, aoq_l, hmid_l, T, d, d);
        for (size_t i = 0; i < T * d; ++i) hmid_l[i] += x_l[i];

        /* SwiGLU FFN */
        for (size_t t = 0; t < T; ++t) {
            rmsnorm_fwd(xf_l + t * d, hmid_l + t * d, lp->norm_ffn.w, d);
            fake_quant_act_int8(xf_l + t * d, xfq_l + t * d, d, tr->bitnet_ste);
        }
        matmul_seq_fwd(lp->w_gate.wq, xfq_l, gate_l, T, h, d);
        matmul_seq_fwd(lp->w_up.wq, xfq_l, up_l, T, h, d);
        for (size_t t = 0; t < T; ++t) {
            float *gt = gate_l + t * h;
            float *ut = up_l + t * h;
            float *ft = fa_l + t * h;
            for (size_t i = 0; i < h; ++i) {
                float g = gt[i];
                float sig = 1.0f / (1.0f + expf(-g));
                ft[i] = (g * sig) * ut[i];
            }
            fake_quant_act_int8(ft, faq_l + t * h, h, tr->bitnet_ste);
        }
        matmul_seq_fwd(lp->w_down.wq, faq_l, x_next, T, d, h);
        for (size_t i = 0; i < T * d; ++i) x_next[i] += hmid_l[i];
    }

    /* 3. Final norm + weight-tied LM head */
    const float *x_top = tr->h_in + L * S * d;
    for (size_t t = 0; t < T; ++t) {
        rmsnorm_fwd(tr->x_final + t * d, x_top + t * d, tr->norm_final.w, d);
    }
    matmul_seq_fwd(tr->emb.w, tr->x_final, tr->logits, T, V, d);

    /* 4. Masked cross-entropy loss */
    size_t n_tgt = 0;
    for (size_t t = 0; t < T; ++t) if (tgt_ids[t] >= 0) n_tgt++;
    if (out_n_targets) *out_n_targets = n_tgt;
    if (n_tgt == 0) return 0.0f;

    float loss = 0.0f;
    float inv_n = 1.0f / (float)n_tgt;
    memset(tr->dlogits, 0, T * V * sizeof(float));

    for (size_t t = 0; t < T; ++t) {
        if (tgt_ids[t] < 0) continue;
        size_t y = (size_t)tgt_ids[t];
        const float *lt = tr->logits + t * V;
        float max_l = lt[0];
        for (size_t v = 1; v < V; ++v) if (lt[v] > max_l) max_l = lt[v];
        float sum = 0.0f;
        for (size_t v = 0; v < V; ++v) sum += expf(lt[v] - max_l);
        float log_z = max_l + logf(sum);
        loss += (log_z - lt[y]) * inv_n;

        if (do_backward) {
            float *dl = tr->dlogits + t * V;
            for (size_t v = 0; v < V; ++v) {
                dl[v] = expf(lt[v] - log_z) * inv_n;
            }
            dl[y] -= inv_n;
        }
    }

    if (!do_backward) return loss;

    /* 5. Backward pass */
    memset(tr->dxb, 0, T * d * sizeof(float));
    matmul_seq_bwd(tr->emb.w, tr->x_final, tr->dlogits, tr->emb.g, tr->dxb, T, V, d);

    memset(tr->dx, 0, T * d * sizeof(float));
    for (size_t t = 0; t < T; ++t) {
        rmsnorm_bwd(tr->dxb + t * d, x_top + t * d, tr->norm_final.w, tr->dx + t * d, tr->norm_final.g, d);
    }

    for (size_t li = 0; li < L; ++li) {
        size_t l = L - 1U - li;
        LayerParams *lp = &tr->layers[l];
        const float *x_l = tr->h_in + l * S * d;
        const float *xbq_l = tr->xb_q + l * S * d;
        const float *q_l = tr->q + l * S * d;
        const float *k_l = tr->k + l * S * kv_dim;
        const float *v_l = tr->v + l * S * kv_dim;
        const float *att_l = tr->att + l * H * S * S;
        const float *aoq_l = tr->attn_out_q + l * S * d;
        const float *hmid_l = tr->h_mid + l * S * d;
        const float *xfq_l = tr->xf_q + l * S * d;
        const float *gate_l = tr->gate + l * S * h;
        const float *up_l = tr->up + l * S * h;
        const float *faq_l = tr->ffn_act_q + l * S * h;

        /* Residual into FFN: dx flows directly into dhmid */
        memset(tr->dffn_act, 0, T * h * sizeof(float));
        matmul_seq_bwd(lp->w_down.wq, faq_l, tr->dx, lp->w_down.g, tr->dffn_act, T, d, h);

        for (size_t t = 0; t < T; ++t) {
            const float *gt = gate_l + t * h;
            const float *ut = up_l + t * h;
            const float *dft = tr->dffn_act + t * h;
            float *dgt = tr->dgate + t * h;
            float *dut = tr->dup + t * h;
            for (size_t i = 0; i < h; ++i) {
                float g = gt[i];
                float sig = 1.0f / (1.0f + expf(-g));
                float silu = g * sig;
                dut[i] = dft[i] * silu;
                dgt[i] = dft[i] * ut[i] * (sig + silu * (1.0f - sig));
            }
        }

        memset(tr->dxb, 0, T * d * sizeof(float));
        matmul_seq_bwd(lp->w_gate.wq, xfq_l, tr->dgate, lp->w_gate.g, tr->dxb, T, h, d);
        matmul_seq_bwd(lp->w_up.wq, xfq_l, tr->dup, lp->w_up.g, tr->dxb, T, h, d);

        /* dhmid starts with residual dx */
        memcpy(tr->dx_next, tr->dx, T * d * sizeof(float));
        for (size_t t = 0; t < T; ++t) {
            rmsnorm_bwd(tr->dxb + t * d, hmid_l + t * d, lp->norm_ffn.w, tr->dx_next + t * d, lp->norm_ffn.g, d);
        }

        /* Residual into Attention */
        memset(tr->datt_out, 0, T * d * sizeof(float));
        matmul_seq_bwd(lp->wo.wq, aoq_l, tr->dx_next, lp->wo.g, tr->datt_out, T, d, d);

        memset(tr->dq, 0, T * d * sizeof(float));
        memset(tr->dk, 0, T * kv_dim * sizeof(float));
        memset(tr->dv, 0, T * kv_dim * sizeof(float));

        for (size_t t = 0; t < T; ++t) {
            for (size_t hd = 0; hd < H; ++hd) {
                size_t kvh = hd / group_size;
                const float *a_row = att_l + (hd * S + t) * S;
                const float *dout_h = tr->datt_out + t * d + hd * head_dim;
                const float *qt = q_l + t * d + hd * head_dim;
                float *dqt = tr->dq + t * d + hd * head_dim;

                float dot_a = 0.0f;
                for (size_t j = 0; j <= t; ++j) {
                    const float *vj = v_l + j * kv_dim + kvh * head_dim;
                    float *dvj = tr->dv + j * kv_dim + kvh * head_dim;
                    float a = a_row[j];
                    float da_j = 0.0f;
                    for (size_t i = 0; i < head_dim; ++i) {
                        da_j += dout_h[i] * vj[i];
                        dvj[i] += a * dout_h[i];
                    }
                    tr->da[j] = da_j;
                    dot_a += a * da_j;
                }

                for (size_t j = 0; j <= t; ++j) {
                    float ds = a_row[j] * (tr->da[j] - dot_a) * inv_sqrt_hd;
                    const float *kj = k_l + j * kv_dim + kvh * head_dim;
                    float *dkj = tr->dk + j * kv_dim + kvh * head_dim;
                    for (size_t i = 0; i < head_dim; ++i) {
                        dqt[i] += ds * kj[i];
                        dkj[i] += ds * qt[i];
                    }
                }
            }
        }

        for (size_t t = 0; t < T; ++t) {
            rope_bwd(tr->dq + t * d, d, head_dim, t);
            rope_bwd(tr->dk + t * kv_dim, kv_dim, head_dim, t);
        }

        memset(tr->dxb, 0, T * d * sizeof(float));
        matmul_seq_bwd(lp->wq.wq, xbq_l, tr->dq, lp->wq.g, tr->dxb, T, d, d);
        matmul_seq_bwd(lp->wk.wq, xbq_l, tr->dk, lp->wk.g, tr->dxb, T, kv_dim, d);
        matmul_seq_bwd(lp->wv.wq, xbq_l, tr->dv, lp->wv.g, tr->dxb, T, kv_dim, d);

        /* Residual copy into tr->dx for previous layer */
        memcpy(tr->dx, tr->dx_next, T * d * sizeof(float));
        for (size_t t = 0; t < T; ++t) {
            rmsnorm_bwd(tr->dxb + t * d, x_l + t * d, lp->norm_attn.w, tr->dx + t * d, lp->norm_attn.g, d);
        }
    }

    /* Embedding gradient */
    for (size_t t = 0; t < T; ++t) {
        float *ge = tr->emb.g + in_ids[t] * d;
        const float *dxt = tr->dx + t * d;
        for (size_t i = 0; i < d; ++i) ge[i] += dxt[i];
    }

    return loss;
}

typedef struct {
    float lr;
    float beta1;
    float beta2;
    float wd;
    float eps;
    float inv_bc1;
    float inv_bc2;
    float grad_scale;
} AdamCtx;

static void scale_and_norm_cb(Param *p, void *ctx) {
    float *data = (float *)ctx; /* [0]=scale, [1]=sum_sq */
    float s = data[0];
    double ss = 0.0;
    for (size_t i = 0; i < p->n; ++i) {
        p->g[i] *= s;
        ss += (double)p->g[i] * (double)p->g[i];
    }
    data[1] += (float)ss;
}

static void clip_cb(Param *p, void *ctx) {
    float clip = *(float *)ctx;
    for (size_t i = 0; i < p->n; ++i) p->g[i] *= clip;
}

static void adamw_cb(Param *p, void *ctx) {
    AdamCtx *a = (AdamCtx *)ctx;
    int decay = (p->n > 256U); /* Don't decay 1D norms */
    for (size_t i = 0; i < p->n; ++i) {
        float g = p->g[i];
        p->m[i] = a->beta1 * p->m[i] + (1.0f - a->beta1) * g;
        p->v[i] = a->beta2 * p->v[i] + (1.0f - a->beta2) * g * g;
        float m_hat = p->m[i] * a->inv_bc1;
        float v_hat = p->v[i] * a->inv_bc2;
        if (decay) p->w[i] -= a->lr * a->wd * p->w[i];
        p->w[i] -= a->lr * m_hat / (sqrtf(v_hat) + a->eps);
    }
}

/* ---- Finite-difference gradient check (FP32 mode) ---- */
static int run_gradcheck(void) {
    printf("=== Pure-C11 Trainer Analytical Gradient Check ===\n");
    g_rng = 0x12345678U;
    Trainer tr;
    trainer_init(&tr, 16, 8, 16, 2, 2, 1, 8, 0);
    size_t in_ids[6] = {2, 5, 7, 4, 9, 11};
    int tgt_ids[6] = {-1, -1, -1, 9, 11, 3};

    prepare_all_ste(&tr);
    for_each_param(&tr, zero_grad_cb, NULL);
    forward_backward_seq(&tr, in_ids, tgt_ids, 6, 1, NULL);

    Param *checks[] = {
        &tr.emb, &tr.norm_final, &tr.layers[0].wq, &tr.layers[0].wk,
        &tr.layers[0].wv, &tr.layers[0].wo, &tr.layers[0].w_gate,
        &tr.layers[0].w_up, &tr.layers[0].w_down, &tr.layers[0].norm_attn,
        &tr.layers[1].norm_ffn
    };
    const char *names[] = {
        "emb", "norm_final", "l0.wq", "l0.wk", "l0.wv", "l0.wo",
        "l0.w_gate", "l0.w_up", "l0.w_down", "l0.norm_attn", "l1.norm_ffn"
    };

    int fail = 0;
    for (size_t k = 0; k < sizeof(checks) / sizeof(checks[0]); ++k) {
        Param *p = checks[k];
        /* Pick the element with the largest gradient magnitude for clean FP32 finite diff */
        size_t idx = 0;
        float best_mag = -1.0f;
        for (size_t i = 0; i < p->n; ++i) {
            float m = fabsf(p->g[i]);
            if (m > best_mag) { best_mag = m; idx = i; }
        }
        float orig = p->w[idx];
        float ga = p->g[idx];
        float eps = (k == 0) ? 2e-4f : 1e-3f;

        p->w[idx] = orig + eps;
        prepare_all_ste(&tr);
        float lp = forward_backward_seq(&tr, in_ids, tgt_ids, 6, 0, NULL);

        p->w[idx] = orig - eps;
        prepare_all_ste(&tr);
        float lm = forward_backward_seq(&tr, in_ids, tgt_ids, 6, 0, NULL);
        p->w[idx] = orig;

        float gn = (lp - lm) / (2.0f * eps);
        float abs_err = fabsf(ga - gn);
        float rel = abs_err / (fmaxf(fabsf(ga), fabsf(gn)) + 1e-4f);
        printf("  %-12s [%3zu] analytic=%+.6f numeric=%+.6f rel=%.5f\n", names[k], idx, ga, gn, rel);
        if (rel > 0.01f && abs_err > 5e-4f) fail++;
    }

    trainer_free(&tr);
    printf(fail == 0 ? "PASS: All gradients match finite differences!\n" : "FAIL: %d mismatch(es)\n", fail);
    return fail;
}

/* ---- Vocab & Dataset Loader ---- */
typedef struct {
    char **tokens;
    size_t size;
} Vocab;

static int load_vocab(Vocab *v, const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    char line[256];
    size_t cap = 256;
    v->tokens = (char **)malloc(cap * sizeof(char *));
    v->size = 0;
    while (fgets(line, sizeof(line), f)) {
        size_t len = strlen(line);
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = '\0';
        if (len == 0) continue;
        if (v->size == cap) {
            cap *= 2U;
            v->tokens = (char **)realloc(v->tokens, cap * sizeof(char *));
        }
        v->tokens[v->size] = (char *)malloc(len + 1U);
        memcpy(v->tokens[v->size], line, len + 1U);
        v->size++;
    }
    fclose(f);
    return 0;
}

static size_t vocab_lookup(const Vocab *v, const char *tok) {
    for (size_t i = 0; i < v->size; ++i) {
        if (strcmp(v->tokens[i], tok) == 0) return i;
    }
    return 1U; /* <UNK> */
}

static void vocab_free(Vocab *v) {
    for (size_t i = 0; i < v->size; ++i) free(v->tokens[i]);
    free(v->tokens);
}

#define TRAIN_MAX_SEQ 64U

typedef struct {
    size_t in_ids[TRAIN_MAX_SEQ];
    int tgt_ids[TRAIN_MAX_SEQ];
    size_t len;
} Sample;

static int load_lm_samples(const char *path, const Vocab *v, size_t max_seq, Sample **out_arr, size_t *out_n) {
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    size_t cap = 2048, n = 0;
    Sample *arr = (Sample *)calloc(cap, sizeof(Sample));
    char line[1024];

    while (fgets(line, sizeof(line), f)) {
        size_t len = strlen(line);
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = '\0';
        if (len == 0) continue;

        if (n == cap) {
            cap *= 2U;
            arr = (Sample *)realloc(arr, cap * sizeof(Sample));
        }

        size_t seq[TRAIN_MAX_SEQ];
        size_t pos = 0;
        seq[pos++] = 2U; /* <BOS> */

        char *tok = strtok(line, " ");
        while (tok && pos + 1U < max_seq) {
            seq[pos++] = vocab_lookup(v, tok);
            tok = strtok(NULL, " ");
        }
        seq[pos++] = 3U; /* <EOS> */
        if (pos < 3U) continue;

        size_t T = pos - 1U;
        for (size_t t = 0; t < T; ++t) {
            arr[n].in_ids[t] = seq[t];
            arr[n].tgt_ids[t] = (int)seq[t + 1U];
        }
        arr[n].len = T;
        n++;
    }
    fclose(f);
    *out_arr = arr;
    *out_n = n;
    return 0;
}

static int load_samples(const char *path, const Vocab *v, size_t max_seq, Sample **out_arr, size_t *out_n) {
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    size_t cap = 2048, n = 0;
    Sample *arr = (Sample *)calloc(cap, sizeof(Sample));
    char line[512];

    while (fgets(line, sizeof(line), f)) {
        size_t len = strlen(line);
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = '\0';
        char *tab = strchr(line, '\t');
        if (!tab) continue;
        *tab = '\0';
        char *inp = line;
        char *out = tab + 1;

        if (n == cap) {
            cap *= 2U;
            arr = (Sample *)realloc(arr, cap * sizeof(Sample));
        }

        size_t seq[TRAIN_MAX_SEQ];
        size_t pos = 0;
        seq[pos++] = 2U; /* <BOS> */

        char *tok = strtok(inp, " ");
        while (tok && pos + 4U < max_seq) {
            seq[pos++] = vocab_lookup(v, tok);
            tok = strtok(NULL, " ");
        }
        seq[pos++] = 4U; /* <SEP> */
        size_t ans_start = pos;

        tok = strtok(out, " ");
        while (tok && pos + 1U < max_seq) {
            seq[pos++] = vocab_lookup(v, tok);
            tok = strtok(NULL, " ");
        }
        seq[pos++] = 3U; /* <EOS> */

        /* Next-token prediction: position t predicts seq[t+1] */
        size_t T = pos - 1U;
        for (size_t t = 0; t < T; ++t) {
            arr[n].in_ids[t] = seq[t];
            arr[n].tgt_ids[t] = (t + 1U >= ans_start) ? (int)seq[t + 1U] : -1;
        }
        arr[n].len = T;
        n++;
    }
    fclose(f);
    *out_arr = arr;
    *out_n = n;
    return 0;
}

static int export_trained_model(
    const Trainer *tr, const Vocab *v, const char *path, TernaryFormat fmt
) {
    TlmModel m;
    memset(&m, 0, sizeof(m));
    m.cfg.vocab_size = tr->V;
    m.cfg.dim = tr->d;
    m.cfg.hidden_dim = tr->h;
    m.cfg.n_layers = tr->L;
    m.cfg.n_heads = tr->H;
    m.cfg.n_kv_heads = tr->H_kv;
    m.cfg.max_seq_len = tr->S;
    m.cfg.weight_fmt = fmt;
    m.cfg.kv_int8 = 1;
    m.cfg.kv_scale_fp16 = 1;
    m.cfg.kv_in_psram = 0;
    m.n_kv_heads = tr->H_kv;
    m.kv_dim = tr->kv_dim;

    /* Quantize embeddings to symmetric INT8 */
    int8_t *emb_q = (int8_t *)malloc(tr->V * tr->d);
    m.tok_embed_scale = quantize_vec_int8(tr->emb.w, emb_q, tr->V * tr->d);
    m.tok_embed_q = emb_q;
    m.norm_final = tr->norm_final.w;

    TlmLayerWeights *layers = (TlmLayerWeights *)calloc(tr->L, sizeof(TlmLayerWeights));
    uint8_t **owned_bufs = (uint8_t **)calloc(tr->L * 7U, sizeof(uint8_t *));
    size_t bi = 0;

    for (size_t l = 0; l < tr->L; ++l) {
        const LayerParams *lp = &tr->layers[l];
        TlmLayerWeights *lw = &layers[l];
        lw->norm_attn = lp->norm_attn.w;
        lw->norm_ffn = lp->norm_ffn.w;

        size_t sz_dd  = ternary_matrix_bytes(tr->d, tr->d, fmt);
        size_t sz_kvd = ternary_matrix_bytes(tr->kv_dim, tr->d, fmt);
        size_t sz_hd  = ternary_matrix_bytes(tr->h, tr->d, fmt);
        size_t sz_dh  = ternary_matrix_bytes(tr->d, tr->h, fmt);

        uint8_t *p;
        p = (uint8_t *)malloc(sz_dd);  lw->s_q = ternary_pack_absmean(lp->wq.w, tr->d, tr->d, fmt, p);      lw->wq = p;     owned_bufs[bi++] = p;
        p = (uint8_t *)malloc(sz_kvd); lw->s_k = ternary_pack_absmean(lp->wk.w, tr->kv_dim, tr->d, fmt, p); lw->wk = p;     owned_bufs[bi++] = p;
        p = (uint8_t *)malloc(sz_kvd); lw->s_v = ternary_pack_absmean(lp->wv.w, tr->kv_dim, tr->d, fmt, p); lw->wv = p;     owned_bufs[bi++] = p;
        p = (uint8_t *)malloc(sz_dd);  lw->s_o = ternary_pack_absmean(lp->wo.w, tr->d, tr->d, fmt, p);      lw->wo = p;     owned_bufs[bi++] = p;
        p = (uint8_t *)malloc(sz_hd);  lw->s_gate = ternary_pack_absmean(lp->w_gate.w, tr->h, tr->d, fmt, p); lw->w_gate = p; owned_bufs[bi++] = p;
        p = (uint8_t *)malloc(sz_hd);  lw->s_up   = ternary_pack_absmean(lp->w_up.w, tr->h, tr->d, fmt, p);   lw->w_up = p;   owned_bufs[bi++] = p;
        p = (uint8_t *)malloc(sz_dh);  lw->s_down = ternary_pack_absmean(lp->w_down.w, tr->d, tr->h, fmt, p); lw->w_down = p; owned_bufs[bi++] = p;
    }
    m.layers = layers;

    int rc = tlm_save_file(path, &m, (const char *const *)v->tokens, 2U, 3U, 4U);

    for (size_t i = 0; i < bi; ++i) free(owned_bufs[i]);
    free(owned_bufs);
    free(layers);
    free(emb_q);
    return rc;
}

static float eval_tlm_exact_match(TlmPackage *pkg, const char *path, size_t *out_ok, size_t *out_tot) {
    FILE *f = fopen(path, "r");
    if (!f) return 0.0f;
    char line[512];
    char pred_str[256];
    size_t gen_ids[32];
    size_t ok = 0, tot = 0;

    while (fgets(line, sizeof(line), f)) {
        size_t len = strlen(line);
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = '\0';
        char *tab = strchr(line, '\t');
        if (!tab) continue;
        *tab = '\0';
        const char *inp = line;
        const char *expected = tab + 1;

        size_t ng = tlm_generate_greedy(pkg, inp, gen_ids, 20, NULL);
        tlm_format_tokens(pkg, gen_ids, ng, pred_str, sizeof(pred_str));
        if (strcmp(pred_str, expected) == 0) ok++;
        tot++;
    }
    fclose(f);
    if (out_ok) *out_ok = ok;
    if (out_tot) *out_tot = tot;
    return (tot > 0) ? (100.0f * (float)ok / (float)tot) : 0.0f;
}

int main(int argc, char **argv) {
    int gradcheck = 0;
    int bitnet_ste = 1;
    int lm_mode = 0;
    int epochs = 30;
    float lr_max = 6e-3f;
    size_t dim = 64, hidden = 192, layers = 2, heads = 4, kv_heads = 1;
    size_t max_seq = 48, batch_size = 16;
    TernaryFormat export_fmt = TWEIGHT_TERNARY_BASE3;
    const char *out_path = "models/edge_cmd_base3.tlm";
    const char *vocab_path = "data/vocab.txt";
    const char *train_path = "data/train.txt";
    const char *val_path = NULL;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--gradcheck") == 0) gradcheck = 1;
        else if (strcmp(argv[i], "--lm") == 0) lm_mode = 1;
        else if (strcmp(argv[i], "--fp32") == 0) { bitnet_ste = 0; export_fmt = TWEIGHT_FP32; }
        else if (strcmp(argv[i], "--epochs") == 0 && i + 1 < argc) epochs = atoi(argv[++i]);
        else if (strcmp(argv[i], "--lr") == 0 && i + 1 < argc) lr_max = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--dim") == 0 && i + 1 < argc) dim = (size_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--hidden") == 0 && i + 1 < argc) hidden = (size_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--layers") == 0 && i + 1 < argc) layers = (size_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--heads") == 0 && i + 1 < argc) heads = (size_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--kv-heads") == 0 && i + 1 < argc) kv_heads = (size_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--seq") == 0 && i + 1 < argc) max_seq = (size_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--batch") == 0 && i + 1 < argc) batch_size = (size_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--vocab") == 0 && i + 1 < argc) vocab_path = argv[++i];
        else if (strcmp(argv[i], "--train") == 0 && i + 1 < argc) train_path = argv[++i];
        else if (strcmp(argv[i], "--val") == 0 && i + 1 < argc) val_path = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_path = argv[++i];
        else if (strcmp(argv[i], "--fmt") == 0 && i + 1 < argc) {
            const char *fs = argv[++i];
            if (strcmp(fs, "2bit") == 0) export_fmt = TWEIGHT_TERNARY_2BIT;
            else if (strcmp(fs, "int8") == 0) export_fmt = TWEIGHT_INT8;
            else if (strcmp(fs, "fp32") == 0) export_fmt = TWEIGHT_FP32;
            else export_fmt = TWEIGHT_TERNARY_BASE3;
        }
    }

    if (max_seq > TRAIN_MAX_SEQ) max_seq = TRAIN_MAX_SEQ;

    if (gradcheck) {
        return run_gradcheck() == 0 ? 0 : 1;
    }

    Vocab vocab;
    if (load_vocab(&vocab, vocab_path) != 0) {
        fprintf(stderr, "Error: failed to load vocab %s\n", vocab_path);
        return 1;
    }
    Sample *train_data = NULL;
    Sample *val_data = NULL;
    size_t n_train = 0, n_val = 0;
    int rc_load = lm_mode
                      ? load_lm_samples(train_path, &vocab, max_seq, &train_data, &n_train)
                      : load_samples(train_path, &vocab, max_seq, &train_data, &n_train);
    if (rc_load != 0 || n_train == 0) {
        fprintf(stderr, "Error: failed to load %s\n", train_path);
        return 1;
    }
    if (val_path) {
        int rc_val = lm_mode
                         ? load_lm_samples(val_path, &vocab, max_seq, &val_data, &n_val)
                         : load_samples(val_path, &vocab, max_seq, &val_data, &n_val);
        if (rc_val != 0) n_val = 0;
    }

    Trainer tr;
    trainer_init(&tr, vocab.size, dim, hidden, layers, heads, kv_heads, max_seq, bitnet_ste);

    size_t total_params = vocab.size * dim + layers * (2U * dim * dim + 2U * (dim / heads * kv_heads) * dim + 3U * dim * hidden);
    printf("Training BitNet b1.58 GQA %s in pure C11 (zero PyTorch/NumPy)\n",
           lm_mode ? "Story LM" : "Specialist");
    printf("  vocab=%zu dim=%zu hidden=%zu layers=%zu Q/KV=%zu/%zu seq=%zu params=%zu (%.1fK)\n",
           vocab.size, dim, hidden, layers, heads, kv_heads, max_seq, total_params, total_params / 1000.0);
    printf("  mode=%s | export=%s | train=%zu | epochs=%d | lr=%.4f | batch=%zu\n",
           bitnet_ste ? "BitNet-STE (ternary W + int8 A)" : "FP32 baseline",
           ternary_format_name(export_fmt), n_train, epochs, lr_max, batch_size);

    size_t *order = (size_t *)malloc(n_train * sizeof(size_t));
    for (size_t i = 0; i < n_train; ++i) order[i] = i;

    const size_t steps_per_epoch = (n_train + batch_size - 1U) / batch_size;
    const size_t total_steps = (size_t)epochs * steps_per_epoch;
    size_t global_step = 0;
    double t0 = now_sec();

    for (int ep = 1; ep <= epochs; ++ep) {
        /* Fisher-Yates shuffle */
        for (size_t i = n_train - 1U; i > 0; --i) {
            size_t j = rng_u32() % (i + 1U);
            size_t tmp = order[i]; order[i] = order[j]; order[j] = tmp;
        }

        double ep_loss = 0.0;
        size_t ep_samples = 0;

        for (size_t start = 0; start < n_train; start += batch_size) {
            size_t end = start + batch_size;
            if (end > n_train) end = n_train;
            size_t bs = end - start;

            prepare_all_ste(&tr);
            for_each_param(&tr, zero_grad_cb, NULL);

            for (size_t bi = start; bi < end; ++bi) {
                const Sample *s = &train_data[order[bi]];
                ep_loss += (double)forward_backward_seq(&tr, s->in_ids, s->tgt_ids, s->len, 1, NULL);
                ep_samples++;
            }

            float sn[2] = { 1.0f / (float)bs, 0.0f };
            for_each_param(&tr, scale_and_norm_cb, sn);
            float norm = sqrtf(sn[1]);
            if (norm > 1.0f) {
                float clip = 1.0f / norm;
                for_each_param(&tr, clip_cb, &clip);
            }

            global_step++;
            float progress = (float)global_step / (float)total_steps;
            float warmup = 0.05f;
            float lr;
            if (progress < warmup) {
                lr = lr_max * (progress / warmup);
            } else {
                float p = (progress - warmup) / (1.0f - warmup);
                lr = lr_max * (0.08f + 0.92f * 0.5f * (1.0f + cosf(3.14159265f * p)));
            }

            AdamCtx actx = {
                lr, 0.9f, 0.999f, 0.01f, 1e-8f,
                1.0f / (1.0f - powf(0.9f, (float)global_step)),
                1.0f / (1.0f - powf(0.999f, (float)global_step)),
                1.0f
            };
            for_each_param(&tr, adamw_cb, &actx);
        }

        if (ep == 1 || ep % 5 == 0 || ep == epochs) {
            if (val_data && n_val > 0) {
                prepare_all_ste(&tr);
                double vloss = 0.0;
                for (size_t vi = 0; vi < n_val; ++vi) {
                    const Sample *s = &val_data[vi];
                    vloss += (double)forward_backward_seq(&tr, s->in_ids, s->tgt_ids, s->len, 0, NULL);
                }
                printf("  epoch %2d/%d | train_loss=%.4f | val_loss=%.4f | elapsed=%.1fs\n",
                       ep, epochs, ep_loss / (double)ep_samples, vloss / (double)n_val, now_sec() - t0);
            } else {
                printf("  epoch %2d/%d | loss=%.4f | elapsed=%.1fs\n",
                       ep, epochs, ep_loss / (double)ep_samples, now_sec() - t0);
            }
            fflush(stdout);
        }
    }

    if (export_trained_model(&tr, &vocab, out_path, export_fmt) != 0) {
        fprintf(stderr, "Error: failed to export %s\n", out_path);
        return 1;
    }

    /* Immediately round-trip load through the real zero-malloc C11 inference engine! */
    TlmPackage pkg;
    if (tlm_load_file(&pkg, out_path, 1, 1, 0, 16 * 1024) != 0) {
        fprintf(stderr, "Error: failed to reload exported %s\n", out_path);
        return 1;
    }

    TlmBudget b = tlm_calc_budget(&pkg.model.cfg);
    printf("\nExported & reloaded %s (%.2f KB on disk, %.1f KB runtime SRAM incl. 16 KB tile)\n",
           out_path, pkg.file_size_bytes / 1024.0, b.total_sram_bytes / 1024.0);

    if (lm_mode) {
        const char *prompts[] = { "once upon a time", "mia found", "one rainy afternoon" };
        uint32_t srng = 0x20261225U;
        size_t ids[64];
        char text[512];
        printf("\n--- Sample Stories Generated from Reloaded %s ---\n", out_path);
        for (size_t i = 0; i < 3; ++i) {
            size_t ng = tlm_generate_sampled(&pkg, prompts[i], 0.8f, 8, &srng, ids, 54, NULL, NULL, NULL);
            tlm_format_prose(&pkg, ids, ng, text, sizeof(text));
            printf("  [%s] %s %s\n", prompts[i], prompts[i], text);
        }
    } else {
        size_t ok_tr = 0, n_tr = 0, ok_gen = 0, n_gen = 0, ok_oov = 0, n_oov = 0;
        float acc_tr  = eval_tlm_exact_match(&pkg, "data/train.txt", &ok_tr, &n_tr);
        float acc_gen = eval_tlm_exact_match(&pkg, "data/test_gen.txt", &ok_gen, &n_gen);
        float acc_oov = eval_tlm_exact_match(&pkg, "data/test_oov.txt", &ok_oov, &n_oov);
        printf("  Train exact-match      : %zu/%zu (%.1f%%)\n", ok_tr, n_tr, acc_tr);
        printf("  Unseen combo/num (GEN) : %zu/%zu (%.1f%%)\n", ok_gen, n_gen, acc_gen);
        printf("  Hard OOV stress (UNK)  : %zu/%zu (%.1f%%)\n", ok_oov, n_oov, acc_oov);
    }

    tlm_package_free(&pkg);
    free(order);
    free(train_data);
    free(val_data);
    trainer_free(&tr);
    vocab_free(&vocab);
    return 0;
}
