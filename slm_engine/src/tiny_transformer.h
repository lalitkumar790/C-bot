#ifndef TINY_TRANSFORMER_H
#define TINY_TRANSFORMER_H

#include "ternary_matvec.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Software IEEE-754 binary16 (FP16) conversion helpers (strict-aliasing safe). */
uint16_t tlm_f32_to_f16(float value);
float tlm_f16_to_f32(uint16_t bits);

typedef struct {
    size_t vocab_size;
    size_t dim;
    size_t hidden_dim;
    size_t n_layers;
    size_t n_heads;
    size_t n_kv_heads;        /* GQA: 0 defaults to n_heads (MHA). Must divide n_heads. */
    size_t max_seq_len;
    TernaryFormat weight_fmt;
    int kv_int8;              /* 0 = FP32 KV cache, 1 = INT8 KV cache */
    int kv_scale_fp16;        /* 0 = FP32 KV scales, 1 = FP16 KV scales (with kv_int8=1) */
    int kv_in_psram;          /* 0 = KV cache in internal SRAM, 1 = KV cache in external PSRAM */
    size_t sram_tile_bytes;   /* 0 = direct, >0 = simulated SRAM DMA tile */
} TlmConfig;

typedef struct {
    size_t n_kv_heads;
    size_t kv_dim;
    size_t total_params;
    size_t linear_params;
    size_t embed_params;
    size_t weight_bytes_fp32;
    size_t weight_bytes_int8;
    size_t weight_bytes_2bit;
    size_t weight_bytes_base3;
    size_t weight_bytes_active;
    size_t scale_bytes;
    size_t norm_bytes;
    size_t kv_bytes_fp32;
    size_t kv_bytes_int8_f32s;
    size_t kv_bytes_int8_f16s;
    size_t kv_bytes_active;
    size_t scratch_bytes;
    size_t total_sram_bytes;  /* scratch + tile + (KV if kv_in_psram == 0) */
    size_t total_psram_bytes; /* weights + (KV if kv_in_psram == 1) */
} TlmBudget;

typedef struct {
    const uint8_t *wq;
    const uint8_t *wk;
    const uint8_t *wv;
    const uint8_t *wo;
    const uint8_t *w_gate;
    const uint8_t *w_up;
    const uint8_t *w_down;
    float s_q, s_k, s_v, s_o;
    float s_gate, s_up, s_down;
    const float *norm_attn;
    const float *norm_ffn;
} TlmLayerWeights;

typedef struct {
    TlmConfig cfg;
    size_t n_kv_heads;           /* Resolved (>=1) */
    size_t kv_dim;               /* n_kv_heads * (dim / n_heads) */
    const int8_t *tok_embed_q;   /* [vocab_size * dim], symmetric INT8 */
    float tok_embed_scale;
    const float *norm_final;     /* [dim] */
    TlmLayerWeights *layers;     /* [n_layers] */
    /* Runtime SRAM arena (zero malloc during forward pass) */
    float *x;
    float *xb;
    float *xb2;
    float *hb;
    float *hb2;
    float *q;
    float *k;
    float *v;
    float *att;
    float *logits;
    int8_t *x_q;
    uint8_t *sram_tile;
    /* KV cache: placed in SRAM arena or separate PSRAM arena */
    float *k_cache_f32;
    float *v_cache_f32;
    int8_t *k_cache_i8;
    int8_t *v_cache_i8;
    float *k_scale_f32;
    float *v_scale_f32;
    uint16_t *k_scale_f16;
    uint16_t *v_scale_f16;
    /* Internal memory tracking (only used when initialized by tlm_init_synthetic) */
    uint8_t *owned_weights;
    uint8_t *owned_arena;
    uint8_t *owned_kv_psram;
    uint8_t *owned_kv_v;
} TlmModel;

/* Compute exact parameter, weight, KV cache, SRAM, and PSRAM budgets. */
TlmBudget tlm_calc_budget(const TlmConfig *cfg);

/* Allocate & populate a deterministic synthetic model for benchmarking.
 * Returns 0 on success, non-zero on OOM/invalid config. */
int tlm_init_synthetic(TlmModel *m, const TlmConfig *cfg, uint32_t seed);

/* Free memory allocated by tlm_init_synthetic. */
void tlm_free(TlmModel *m);

/* Run one autoregressive token step at position `pos` (0..max_seq_len-1).
 * Populates m->logits[0..vocab_size-1] and returns pointer to it.
 * Performs ZERO heap allocations. */
const float *tlm_forward(TlmModel *m, size_t token, size_t pos);

/* Print compact budget comparison against real MCU hardware limits:
 * WROOM (0 MB PSRAM / 2.5 MB Flash partition / 320 KB SRAM),
 * CAM   (4 MB PSRAM / 320 KB SRAM),
 * S3    (8 MB PSRAM / 320 KB SRAM),
 * P4    (32 MB PSRAM / 768 KB SRAM). */
void tlm_print_budget(const char *label, const TlmConfig *cfg);

#if defined(TLM_DUAL_CORE_ESP32)
/* Spawn persistent FreeRTOS worker pinned to Core 0 for row-parallel matvec.
 * Safe to call once in setup(); returns 1 if active, 0 if falling back to 1 core. */
int tlm_dualcore_init(void);
int tlm_dualcore_enabled(void);
#endif

#ifdef __cplusplus
}
#endif

#endif /* TINY_TRANSFORMER_H */
