#ifndef TLM_IO_H
#define TLM_IO_H

#include "tiny_transformer.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TLM_HEADER_SIZE 64U
#define TLM_MAGIC_0 'T'
#define TLM_MAGIC_1 'L'
#define TLM_MAGIC_2 'M'
#define TLM_MAGIC_3 '1'

#define TLM_FLAG_KV_INT8       (1U << 0)
#define TLM_FLAG_KV_SCALE_FP16 (1U << 1)
#define TLM_FLAG_KV_IN_PSRAM   (1U << 2)
#define TLM_FLAG_TIE_EMBED     (1U << 3)
#define TLM_FLAG_SUBWORD_VOCAB (1U << 4)

typedef struct {
    TlmModel model;
    char **vocab;            /* [vocab_size] null-terminated UTF-8 strings */
    char *owned_vocab_blob;  /* Single flat allocation holding all vocab strings */
    size_t pad_id;
    size_t unk_id;
    size_t bos_id;
    size_t eos_id;
    size_t sep_id;
    int is_subword;          /* 1 = zero-UNK greedy longest-match subword vocab */
    uint8_t *owned_file_buf; /* Non-NULL if loaded via tlm_load_file */
    size_t file_size_bytes;
} TlmPackage;

/* Save a TlmModel + vocabulary table to a portable little-endian .tlm file.
 * Returns 0 on success, non-zero on error. */
int tlm_save_file(
    const char *path,
    const TlmModel *m,
    const char *const *vocab,
    size_t bos_id,
    size_t eos_id,
    size_t sep_id
);

/* Load a .tlm file from disk into `pkg` with runtime KV/tile overrides.
 * Returns 0 on success, non-zero on error. */
int tlm_load_file(
    TlmPackage *pkg,
    const char *path,
    int kv_int8,
    int kv_scale_fp16,
    int kv_in_psram,
    size_t sram_tile_bytes
);

/* Load a .tlm model directly from an in-memory/mmap buffer (e.g. ESP32 Flash
 * partition). Does NOT copy the weight matrix bytes into SRAM. */
int tlm_load_buffer(
    TlmPackage *pkg,
    const uint8_t *buf,
    size_t buf_len,
    int kv_int8,
    int kv_scale_fp16,
    int kv_in_psram,
    size_t sram_tile_bytes
);

void tlm_package_free(TlmPackage *pkg);

/* Simple word + digit tokenizer matching tools/generate_dataset.py:
 * lowercases ASCII, strips basic punctuation, splits multi-digit numbers into
 * individual digit tokens so unseen numbers generalize cleanly. */
size_t tlm_tokenize_text(
    const TlmPackage *pkg,
    const char *text,
    size_t *out_ids,
    size_t max_tokens
);

/* Greedy autoregressive decoding after feeding [BOS, prompt..., SEP].
 * Stops at EOS or max_gen_tokens. Returns number of generated tokens. */
size_t tlm_generate_greedy(
    TlmPackage *pkg,
    const char *prompt,
    size_t *out_gen_ids,
    size_t max_gen_tokens,
    size_t *out_total_steps
);

/* Optional callback fired for each generated token (e.g. live Serial streaming). */
typedef void (*TlmTokenCallback)(const char *token_str, int is_first, void *ctx);

/* Temperature + top-k sampled LM generation after feeding [BOS, prompt...] (no SEP).
 * Ideal for creative story/text generation. Pass empty prompt "" to sample freely. */
size_t tlm_generate_sampled(
    TlmPackage *pkg,
    const char *prompt,
    float temperature,
    size_t top_k,
    uint32_t *rng_state,
    size_t *out_gen_ids,
    size_t max_gen_tokens,
    size_t *out_total_steps,
    TlmTokenCallback on_token,
    void *cb_ctx
);

/* Temperature + top-k sampled conditioned reply generation after feeding
 * [BOS, prompt..., SEP]. Ideal for mode-conditioned reply/wingman models. */
size_t tlm_generate_reply_sampled(
    TlmPackage *pkg,
    const char *prompt,
    float temperature,
    size_t top_k,
    uint32_t *rng_state,
    size_t *out_gen_ids,
    size_t max_gen_tokens,
    size_t *out_total_steps,
    TlmTokenCallback on_token,
    void *cb_ctx
);

/* Format generated token IDs into a space-separated string buffer. */
void tlm_format_tokens(
    const TlmPackage *pkg,
    const size_t *ids,
    size_t count,
    char *out_buf,
    size_t out_cap
);

/* Format generated tokens as clean prose (attaches . , ! ? with no leading space). */
void tlm_format_prose(
    const TlmPackage *pkg,
    const size_t *ids,
    size_t count,
    char *out_buf,
    size_t out_cap
);

#ifdef __cplusplus
}
#endif

#endif /* TLM_IO_H */
