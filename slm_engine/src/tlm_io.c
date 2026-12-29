#include "tlm_io.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void write_u16_le(FILE *f, uint16_t v) {
    uint8_t b[2] = { (uint8_t)(v & 0xFFU), (uint8_t)((v >> 8) & 0xFFU) };
    fwrite(b, 1, 2, f);
}

static void write_u32_le(FILE *f, uint32_t v) {
    uint8_t b[4] = {
        (uint8_t)(v & 0xFFU),
        (uint8_t)((v >> 8) & 0xFFU),
        (uint8_t)((v >> 16) & 0xFFU),
        (uint8_t)((v >> 24) & 0xFFU)
    };
    fwrite(b, 1, 4, f);
}

static void write_f32_le(FILE *f, float v) {
    uint32_t bits;
    memcpy(&bits, &v, sizeof(bits));
    write_u32_le(f, bits);
}

static int read_u16_le(const uint8_t *buf, size_t len, size_t *off, uint16_t *out) {
    if (*off + 2U > len) return -1;
    *out = (uint16_t)buf[*off] | ((uint16_t)buf[*off + 1U] << 8);
    *off += 2U;
    return 0;
}

static int read_u32_le(const uint8_t *buf, size_t len, size_t *off, uint32_t *out) {
    if (*off + 4U > len) return -1;
    *out = (uint32_t)buf[*off] |
           ((uint32_t)buf[*off + 1U] << 8) |
           ((uint32_t)buf[*off + 2U] << 16) |
           ((uint32_t)buf[*off + 3U] << 24);
    *off += 4U;
    return 0;
}

static int read_f32_le(const uint8_t *buf, size_t len, size_t *off, float *out) {
    uint32_t bits = 0;
    if (read_u32_le(buf, len, off, &bits) != 0) return -1;
    memcpy(out, &bits, sizeof(*out));
    return 0;
}

static size_t align16(size_t n) {
    return (n + 15U) & ~((size_t)15U);
}

static uint8_t *alloc_bump(uint8_t **ptr, size_t nbytes) {
    uint8_t *out = *ptr;
    *ptr += align16(nbytes);
    return out;
}

int tlm_save_file(
    const char *path,
    const TlmModel *m,
    const char *const *vocab,
    size_t bos_id,
    size_t eos_id,
    size_t sep_id
) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;

    uint32_t flags = TLM_FLAG_TIE_EMBED;
    if (m->cfg.kv_int8) flags |= TLM_FLAG_KV_INT8;
    if (m->cfg.kv_scale_fp16) flags |= TLM_FLAG_KV_SCALE_FP16;
    if (m->cfg.kv_in_psram) flags |= TLM_FLAG_KV_IN_PSRAM;

    /* 64-byte header */
    fputc(TLM_MAGIC_0, f);
    fputc(TLM_MAGIC_1, f);
    fputc(TLM_MAGIC_2, f);
    fputc(TLM_MAGIC_3, f);
    write_u32_le(f, 1U); /* version */
    write_u32_le(f, (uint32_t)m->cfg.weight_fmt);
    write_u32_le(f, flags);
    write_u32_le(f, (uint32_t)m->cfg.vocab_size);
    write_u32_le(f, (uint32_t)m->cfg.dim);
    write_u32_le(f, (uint32_t)m->cfg.hidden_dim);
    write_u32_le(f, (uint32_t)m->cfg.n_layers);
    write_u32_le(f, (uint32_t)m->cfg.n_heads);
    write_u32_le(f, (uint32_t)m->n_kv_heads);
    write_u32_le(f, (uint32_t)m->cfg.max_seq_len);
    write_u32_le(f, (uint32_t)bos_id);
    write_u32_le(f, (uint32_t)eos_id);
    write_u32_le(f, (uint32_t)sep_id);
    write_u32_le(f, 0U);
    write_u32_le(f, 0U);

    /* Vocabulary table */
    for (size_t i = 0; i < m->cfg.vocab_size; ++i) {
        const char *tok = vocab ? vocab[i] : "";
        size_t tlen = strlen(tok);
        if (tlen > 65535U) tlen = 65535U;
        write_u16_le(f, (uint16_t)tlen);
        if (tlen > 0) fwrite(tok, 1, tlen, f);
    }

    /* Embeddings + final norm */
    size_t d = m->cfg.dim;
    size_t h = m->cfg.hidden_dim;
    size_t kv_dim = m->kv_dim;
    write_f32_le(f, m->tok_embed_scale);
    fwrite(m->tok_embed_q, 1, m->cfg.vocab_size * d, f);
    for (size_t i = 0; i < d; ++i) {
        write_f32_le(f, m->norm_final[i]);
    }

    size_t sz_dd  = ternary_matrix_bytes(d, d, m->cfg.weight_fmt);
    size_t sz_kvd = ternary_matrix_bytes(kv_dim, d, m->cfg.weight_fmt);
    size_t sz_hd  = ternary_matrix_bytes(h, d, m->cfg.weight_fmt);
    size_t sz_dh  = ternary_matrix_bytes(d, h, m->cfg.weight_fmt);

    for (size_t l = 0; l < m->cfg.n_layers; ++l) {
        const TlmLayerWeights *lw = &m->layers[l];
        for (size_t i = 0; i < d; ++i) write_f32_le(f, lw->norm_attn[i]);
        for (size_t i = 0; i < d; ++i) write_f32_le(f, lw->norm_ffn[i]);
        write_f32_le(f, lw->s_q);
        write_f32_le(f, lw->s_k);
        write_f32_le(f, lw->s_v);
        write_f32_le(f, lw->s_o);
        write_f32_le(f, lw->s_gate);
        write_f32_le(f, lw->s_up);
        write_f32_le(f, lw->s_down);

        fwrite(lw->wq, 1, sz_dd, f);
        fwrite(lw->wk, 1, sz_kvd, f);
        fwrite(lw->wv, 1, sz_kvd, f);
        fwrite(lw->wo, 1, sz_dd, f);
        fwrite(lw->w_gate, 1, sz_hd, f);
        fwrite(lw->w_up, 1, sz_hd, f);
        fwrite(lw->w_down, 1, sz_dh, f);
    }

    int err = ferror(f);
    fclose(f);
    return err ? -2 : 0;
}

int tlm_load_buffer(
    TlmPackage *pkg,
    const uint8_t *buf,
    size_t buf_len,
    int kv_int8,
    int kv_scale_fp16,
    int kv_in_psram,
    size_t sram_tile_bytes
) {
    memset(pkg, 0, sizeof(*pkg));
    if (!buf || buf_len < TLM_HEADER_SIZE) return -1;
    if (buf[0] != TLM_MAGIC_0 || buf[1] != TLM_MAGIC_1 ||
        buf[2] != TLM_MAGIC_2 || buf[3] != TLM_MAGIC_3) {
        return -2;
    }

    size_t off = 4U;
    uint32_t version = 0, wfmt = 0, flags = 0;
    uint32_t vocab_size = 0, dim = 0, hidden_dim = 0, n_layers = 0;
    uint32_t n_heads = 0, n_kv_heads = 0, max_seq_len = 0;
    uint32_t bos_id = 0, eos_id = 0, sep_id = 0, rsv0 = 0, rsv1 = 0;

    if (read_u32_le(buf, buf_len, &off, &version) != 0 ||
        read_u32_le(buf, buf_len, &off, &wfmt) != 0 ||
        read_u32_le(buf, buf_len, &off, &flags) != 0 ||
        read_u32_le(buf, buf_len, &off, &vocab_size) != 0 ||
        read_u32_le(buf, buf_len, &off, &dim) != 0 ||
        read_u32_le(buf, buf_len, &off, &hidden_dim) != 0 ||
        read_u32_le(buf, buf_len, &off, &n_layers) != 0 ||
        read_u32_le(buf, buf_len, &off, &n_heads) != 0 ||
        read_u32_le(buf, buf_len, &off, &n_kv_heads) != 0 ||
        read_u32_le(buf, buf_len, &off, &max_seq_len) != 0 ||
        read_u32_le(buf, buf_len, &off, &bos_id) != 0 ||
        read_u32_le(buf, buf_len, &off, &eos_id) != 0 ||
        read_u32_le(buf, buf_len, &off, &sep_id) != 0 ||
        read_u32_le(buf, buf_len, &off, &rsv0) != 0 ||
        read_u32_le(buf, buf_len, &off, &rsv1) != 0) {
        return -3;
    }

    (void)rsv0; (void)rsv1;
    if (version != 1U || vocab_size == 0 || dim == 0 || n_heads == 0 ||
        (dim % n_heads) != 0 || n_kv_heads == 0 || (n_heads % n_kv_heads) != 0) {
        return -4;
    }

    ternary_init_luts();
    pkg->pad_id = 0;
    pkg->unk_id = 1;
    pkg->bos_id = bos_id;
    pkg->eos_id = eos_id;
    pkg->sep_id = sep_id;
    pkg->is_subword = (flags & TLM_FLAG_SUBWORD_VOCAB) ? 1 : 0;
    pkg->file_size_bytes = buf_len;

    /* Two-pass flat vocab loader: 2 allocations total instead of V small mallocs
     * (saves ~40 KB heap metadata and avoids DRAM fragmentation on ESP32). */
    size_t vocab_start = off;
    size_t total_str_bytes = 0;
    for (uint32_t i = 0; i < vocab_size; ++i) {
        uint16_t tlen = 0;
        if (read_u16_le(buf, buf_len, &off, &tlen) != 0 || off + tlen > buf_len) {
            tlm_package_free(pkg);
            return -6;
        }
        total_str_bytes += (size_t)tlen + 1U;
        off += tlen;
    }

    pkg->vocab = (char **)calloc(vocab_size, sizeof(char *));
    pkg->owned_vocab_blob = (char *)malloc(total_str_bytes > 0 ? total_str_bytes : 1U);
    if (!pkg->vocab || !pkg->owned_vocab_blob) {
        tlm_package_free(pkg);
        return -7;
    }

    size_t voff = vocab_start;
    char *vcur = pkg->owned_vocab_blob;
    for (uint32_t i = 0; i < vocab_size; ++i) {
        uint16_t tlen = 0;
        (void)read_u16_le(buf, buf_len, &voff, &tlen);
        pkg->vocab[i] = vcur;
        if (tlen > 0) memcpy(vcur, buf + voff, tlen);
        vcur[tlen] = '\0';
        vcur += (size_t)tlen + 1U;
        voff += tlen;
    }

    TlmModel *m = &pkg->model;
    m->cfg.vocab_size = vocab_size;
    m->cfg.dim = dim;
    m->cfg.hidden_dim = hidden_dim;
    m->cfg.n_layers = n_layers;
    m->cfg.n_heads = n_heads;
    m->cfg.n_kv_heads = n_kv_heads;
    m->cfg.max_seq_len = max_seq_len;
    m->cfg.weight_fmt = (TernaryFormat)wfmt;
    m->cfg.kv_int8 = kv_int8;
    m->cfg.kv_scale_fp16 = kv_scale_fp16;
    m->cfg.kv_in_psram = kv_in_psram;
    m->cfg.sram_tile_bytes = sram_tile_bytes;
    m->n_kv_heads = n_kv_heads;
    m->kv_dim = (size_t)n_kv_heads * ((size_t)dim / (size_t)n_heads);

    size_t d = dim;
    size_t h = hidden_dim;
    size_t kv_dim = m->kv_dim;
    size_t L = n_layers;
    size_t S = max_seq_len;
    size_t H_kv = n_kv_heads;

    /* Small metadata struct + copied float norms (aligned for strict safety) */
    size_t meta_bytes = align16(L * sizeof(TlmLayerWeights)) +
                        align16((L * 2U + 1U) * d * sizeof(float));
    m->owned_weights = (uint8_t *)calloc(1, meta_bytes);
    if (!m->owned_weights) {
        tlm_package_free(pkg);
        return -8;
    }
    uint8_t *mp = m->owned_weights;
    m->layers = (TlmLayerWeights *)alloc_bump(&mp, L * sizeof(TlmLayerWeights));
    float *nf = (float *)alloc_bump(&mp, d * sizeof(float));

    if (read_f32_le(buf, buf_len, &off, &m->tok_embed_scale) != 0) {
        tlm_package_free(pkg);
        return -9;
    }
    size_t emb_bytes = (size_t)vocab_size * d;
    if (off + emb_bytes > buf_len) {
        tlm_package_free(pkg);
        return -10;
    }
    /* Zero-copy pointer directly into buffer/mmap! */
    m->tok_embed_q = (const int8_t *)(buf + off);
    off += emb_bytes;

    for (size_t i = 0; i < d; ++i) {
        if (read_f32_le(buf, buf_len, &off, &nf[i]) != 0) {
            tlm_package_free(pkg);
            return -11;
        }
    }
    m->norm_final = nf;

    size_t sz_dd  = ternary_matrix_bytes(d, d, m->cfg.weight_fmt);
    size_t sz_kvd = ternary_matrix_bytes(kv_dim, d, m->cfg.weight_fmt);
    size_t sz_hd  = ternary_matrix_bytes(h, d, m->cfg.weight_fmt);
    size_t sz_dh  = ternary_matrix_bytes(d, h, m->cfg.weight_fmt);

    for (size_t l = 0; l < L; ++l) {
        TlmLayerWeights *lw = &m->layers[l];
        float *na = (float *)alloc_bump(&mp, d * sizeof(float));
        float *nb = (float *)alloc_bump(&mp, d * sizeof(float));
        for (size_t i = 0; i < d; ++i) {
            if (read_f32_le(buf, buf_len, &off, &na[i]) != 0) { tlm_package_free(pkg); return -12; }
        }
        for (size_t i = 0; i < d; ++i) {
            if (read_f32_le(buf, buf_len, &off, &nb[i]) != 0) { tlm_package_free(pkg); return -13; }
        }
        lw->norm_attn = na;
        lw->norm_ffn = nb;

        if (read_f32_le(buf, buf_len, &off, &lw->s_q) != 0 ||
            read_f32_le(buf, buf_len, &off, &lw->s_k) != 0 ||
            read_f32_le(buf, buf_len, &off, &lw->s_v) != 0 ||
            read_f32_le(buf, buf_len, &off, &lw->s_o) != 0 ||
            read_f32_le(buf, buf_len, &off, &lw->s_gate) != 0 ||
            read_f32_le(buf, buf_len, &off, &lw->s_up) != 0 ||
            read_f32_le(buf, buf_len, &off, &lw->s_down) != 0) {
            tlm_package_free(pkg);
            return -14;
        }

        size_t need = 2U * sz_dd + 2U * sz_kvd + 2U * sz_hd + sz_dh;
        if (off + need > buf_len) {
            tlm_package_free(pkg);
            return -15;
        }
        lw->wq     = buf + off; off += sz_dd;
        lw->wk     = buf + off; off += sz_kvd;
        lw->wv     = buf + off; off += sz_kvd;
        lw->wo     = buf + off; off += sz_dd;
        lw->w_gate = buf + off; off += sz_hd;
        lw->w_up   = buf + off; off += sz_hd;
        lw->w_down = buf + off; off += sz_dh;
    }

    /* Allocate runtime SRAM arena separately from K and V caches so ESP32's
     * non-contiguous DRAM heap never fails on one giant combined calloc!
     * For Micro-4.7M: scratch ~23 KB, K+scales ~52 KB, V+scales ~52 KB. */
    TlmBudget b = tlm_calc_budget(&m->cfg);
    size_t sram_arena_bytes = b.scratch_bytes + sram_tile_bytes + 512U;
    size_t kv_elems = L * S * kv_dim;
    size_t kv_scales = L * S * H_kv;
    size_t kv_half_bytes = kv_int8
        ? (align16(kv_elems * sizeof(int8_t)) +
           align16(kv_scales * (kv_scale_fp16 ? sizeof(uint16_t) : sizeof(float))) + 64U)
        : (align16(kv_elems * sizeof(float)) + 64U);

    m->owned_arena = (uint8_t *)calloc(1, sram_arena_bytes);
    m->owned_kv_psram = (uint8_t *)calloc(1, kv_half_bytes);
    m->owned_kv_v = (uint8_t *)calloc(1, kv_half_bytes);
    if (!m->owned_arena || !m->owned_kv_psram || !m->owned_kv_v) {
        tlm_package_free(pkg);
        return -16;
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
    m->att    = (float *)alloc_bump(&ap, m->cfg.n_heads * S * sizeof(float));
    m->logits = (float *)alloc_bump(&ap, m->cfg.vocab_size * sizeof(float));
    m->x_q    = (int8_t *)alloc_bump(&ap, max_q_in * sizeof(int8_t));
    if (sram_tile_bytes > 0) {
        m->sram_tile = alloc_bump(&ap, sram_tile_bytes);
    }

    uint8_t *kp = m->owned_kv_psram;
    uint8_t *vp = m->owned_kv_v;
    if (kv_int8) {
        m->k_cache_i8 = (int8_t *)alloc_bump(&kp, kv_elems * sizeof(int8_t));
        m->v_cache_i8 = (int8_t *)alloc_bump(&vp, kv_elems * sizeof(int8_t));
        if (kv_scale_fp16) {
            m->k_scale_f16 = (uint16_t *)alloc_bump(&kp, kv_scales * sizeof(uint16_t));
            m->v_scale_f16 = (uint16_t *)alloc_bump(&vp, kv_scales * sizeof(uint16_t));
        } else {
            m->k_scale_f32 = (float *)alloc_bump(&kp, kv_scales * sizeof(float));
            m->v_scale_f32 = (float *)alloc_bump(&vp, kv_scales * sizeof(float));
        }
    } else {
        m->k_cache_f32 = (float *)alloc_bump(&kp, kv_elems * sizeof(float));
        m->v_cache_f32 = (float *)alloc_bump(&vp, kv_elems * sizeof(float));
    }

    return 0;
}

int tlm_load_file(
    TlmPackage *pkg,
    const char *path,
    int kv_int8,
    int kv_scale_fp16,
    int kv_in_psram,
    size_t sram_tile_bytes
) {
    memset(pkg, 0, sizeof(*pkg));
    FILE *f = fopen(path, "rb");
    if (!f) return -1;

    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return -2; }
    long sz = ftell(f);
    if (sz <= 0) { fclose(f); return -3; }
    if (fseek(f, 0, SEEK_SET) != 0) { fclose(f); return -4; }

    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) { fclose(f); return -5; }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        free(buf);
        fclose(f);
        return -6;
    }
    fclose(f);

    int rc = tlm_load_buffer(pkg, buf, (size_t)sz, kv_int8, kv_scale_fp16, kv_in_psram, sram_tile_bytes);
    if (rc != 0) {
        free(buf);
        return rc;
    }
    pkg->owned_file_buf = buf;
    return 0;
}

void tlm_package_free(TlmPackage *pkg) {
    if (!pkg) return;
    free(pkg->owned_vocab_blob);
    free(pkg->vocab);
    tlm_free(&pkg->model);
    free(pkg->owned_file_buf);
    memset(pkg, 0, sizeof(*pkg));
}

static size_t lookup_token(const TlmPackage *pkg, const char *tok) {
    size_t V = pkg->model.cfg.vocab_size;
    for (size_t i = 0; i < V; ++i) {
        if (strcmp(pkg->vocab[i], tok) == 0) return i;
    }
    return pkg->unk_id;
}

static int is_special_tok(const char *t) {
    if (!t) return 0;
    size_t len = strlen(t);
    return (len >= 3U && t[0] == '<' && t[len - 1U] == '>');
}

static int ci_prefix_match(const char *text, const char *tok, size_t tok_len) {
    for (size_t i = 0; i < tok_len; ++i) {
        unsigned char a = (unsigned char)text[i];
        if (a == '\0') return 0;
        unsigned char b = (unsigned char)tok[i];
        if (tolower(a) != tolower(b)) return 0;
    }
    return 1;
}

static size_t tokenize_subword(
    const TlmPackage *pkg,
    const char *text,
    size_t *out_ids,
    size_t max_tokens
) {
    size_t V = pkg->model.cfg.vocab_size;
    size_t count = 0;
    const char *p = text;

    while (*p != '\0' && count < max_tokens) {
        if (*p == '\r') {
            p++;
            continue;
        }
        /* Match explicit special/mood tags (e.g. <WARM>, <SOFT>) verbatim first. */
        if (*p == '<') {
            size_t best_sp = V;
            size_t best_len = 0;
            for (size_t i = 0; i < V; ++i) {
                const char *tok = pkg->vocab[i];
                if (!is_special_tok(tok)) continue;
                size_t tl = strlen(tok);
                if (tl > best_len && ci_prefix_match(p, tok, tl)) {
                    best_sp = i;
                    best_len = tl;
                }
            }
            if (best_sp < V) {
                out_ids[count++] = best_sp;
                p += best_len;
                continue;
            }
        }
        /* Greedy longest-match over all non-special subword pieces (ties -> lower ID). */
        size_t best_id = V;
        size_t best_len = 0;
        for (size_t i = 0; i < V; ++i) {
            const char *tok = pkg->vocab[i];
            if (tok[0] == '\0' || is_special_tok(tok)) continue;
            size_t tl = strlen(tok);
            if (tl > best_len && ci_prefix_match(p, tok, tl)) {
                best_id = i;
                best_len = tl;
            }
        }
        if (best_id < V) {
            out_ids[count++] = best_id;
            p += best_len;
        } else {
            /* Unknown non-ASCII byte fallback: skip safely */
            unsigned char ch = (unsigned char)*p;
            if (ch >= 0x80U) {
                out_ids[count++] = pkg->unk_id;
            }
            p++;
        }
    }
    return count;
}

size_t tlm_tokenize_text(
    const TlmPackage *pkg,
    const char *text,
    size_t *out_ids,
    size_t max_tokens
) {
    if (!pkg || !text || !out_ids || max_tokens == 0) return 0;
    if (pkg->is_subword) {
        return tokenize_subword(pkg, text, out_ids, max_tokens);
    }

    size_t count = 0;
    const char *p = text;
    char word[64];

    while (*p != '\0' && count < max_tokens) {
        while (*p != '\0' && (isspace((unsigned char)*p) || *p == ',' || *p == '.' || *p == '!' || *p == '?')) {
            p++;
        }
        if (*p == '\0') break;

        if (isdigit((unsigned char)*p)) {
            char digit[2] = { *p++, '\0' };
            out_ids[count++] = lookup_token(pkg, digit);
            continue;
        }

        size_t wlen = 0;
        while (*p != '\0' && !isspace((unsigned char)*p) &&
               *p != ',' && *p != '.' && *p != '!' && *p != '?' &&
               !isdigit((unsigned char)*p)) {
            if (*p != '\'' && wlen + 1U < sizeof(word)) {
                word[wlen++] = (char)tolower((unsigned char)*p);
            }
            p++;
        }
        word[wlen] = '\0';
        if (wlen > 0) {
            out_ids[count++] = lookup_token(pkg, word);
        }
    }
    return count;
}

static size_t argmax(const float *x, size_t n) {
    size_t best = 0;
    float best_v = x[0];
    for (size_t i = 1; i < n; ++i) {
        if (x[i] > best_v) {
            best_v = x[i];
            best = i;
        }
    }
    return best;
}

size_t tlm_generate_greedy(
    TlmPackage *pkg,
    const char *prompt,
    size_t *out_gen_ids,
    size_t max_gen_tokens,
    size_t *out_total_steps
) {
    TlmModel *m = &pkg->model;
    size_t S = m->cfg.max_seq_len;
    size_t prompt_ids[64];
    size_t n_prompt = tlm_tokenize_text(pkg, prompt, prompt_ids, 64);
    if (n_prompt + 3U >= S) n_prompt = S - 4U;

    size_t pos = 0;
    const float *logits = tlm_forward(m, pkg->bos_id, pos++);
    for (size_t i = 0; i < n_prompt; ++i) {
        logits = tlm_forward(m, prompt_ids[i], pos++);
    }
    logits = tlm_forward(m, pkg->sep_id, pos++);

    size_t gen = 0;
    while (gen < max_gen_tokens && pos < S) {
        size_t next = argmax(logits, m->cfg.vocab_size);
        if (next == pkg->eos_id) break;
        out_gen_ids[gen++] = next;
        logits = tlm_forward(m, next, pos++);
    }
    if (out_total_steps) *out_total_steps = pos;
    return gen;
}

void tlm_format_tokens(
    const TlmPackage *pkg,
    const size_t *ids,
    size_t count,
    char *out_buf,
    size_t out_cap
) {
    size_t used = 0;
    out_buf[0] = '\0';
    for (size_t i = 0; i < count; ++i) {
        const char *tok = (ids[i] < pkg->model.cfg.vocab_size) ? pkg->vocab[ids[i]] : "<UNK>";
        int n = snprintf(out_buf + used, out_cap - used, "%s%s", (i > 0) ? " " : "", tok);
        if (n < 0 || (size_t)n >= out_cap - used) break;
        used += (size_t)n;
    }
}

static uint32_t sample_rng(uint32_t *state) {
    uint32_t x = *state;
    if (x == 0) x = 0x9E3779B9U;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static int is_punct_or_space_tok(const char *t) {
    if (!t || t[0] == '\0') return 1;
    if (t[1] == '\0') {
        char c = t[0];
        return (c == ' ' || c == '.' || c == ',' || c == '!' || c == '?' ||
                c == '\n' || c == '\'' || c == '"');
    }
    return 0;
}

static int token_in_recent(const size_t *recent, size_t n_recent, size_t v) {
    for (size_t i = 0; i < n_recent; ++i) {
        if (recent[i] == v) return 1;
    }
    return 0;
}

static size_t sample_top_k_penalized(
    const TlmPackage *pkg,
    const float *logits,
    size_t vocab_size,
    float temperature,
    size_t top_k,
    float rep_penalty,
    const size_t *recent,
    size_t n_recent,
    uint32_t *rng_state
) {
    if (temperature <= 1e-4f || top_k == 1U) {
        return argmax(logits, vocab_size);
    }
    if (top_k == 0 || top_k > 32U) top_k = 16U;
    if (top_k > vocab_size) top_k = vocab_size;

    size_t cand_id[32];
    float cand_val[32];
    size_t n_cand = 0;

    for (size_t v = 0; v < vocab_size; ++v) {
        /* Never emit special/control tokens except EOS during generation */
        if (v != pkg->eos_id) {
            if (v == pkg->pad_id || v == pkg->unk_id ||
                v == pkg->bos_id || v == pkg->sep_id ||
                is_special_tok(pkg->vocab[v])) {
                continue;
            }
        }
        float val = logits[v];
        if (rep_penalty > 1.0f && n_recent > 0 &&
            !is_punct_or_space_tok(pkg->vocab[v]) &&
            token_in_recent(recent, n_recent, v)) {
            val = (val > 0.0f) ? (val / rep_penalty) : (val * rep_penalty);
        }
        if (n_cand < top_k) {
            cand_id[n_cand] = v;
            cand_val[n_cand] = val;
            n_cand++;
        } else {
            size_t min_i = 0;
            for (size_t k = 1; k < n_cand; ++k) {
                if (cand_val[k] < cand_val[min_i]) min_i = k;
            }
            if (val > cand_val[min_i]) {
                cand_id[min_i] = v;
                cand_val[min_i] = val;
            }
        }
    }

    if (n_cand == 0) return argmax(logits, vocab_size);

    float max_v = cand_val[0];
    for (size_t k = 1; k < n_cand; ++k) {
        if (cand_val[k] > max_v) max_v = cand_val[k];
    }

    float inv_t = 1.0f / temperature;
    float probs[32];
    float sum = 0.0f;
    for (size_t k = 0; k < n_cand; ++k) {
        probs[k] = expf((cand_val[k] - max_v) * inv_t);
        sum += probs[k];
    }

    float r = ((float)(sample_rng(rng_state) & 0xFFFFFFU) / (float)0x1000000U) * sum;
    float cdf = 0.0f;
    for (size_t k = 0; k < n_cand; ++k) {
        cdf += probs[k];
        if (r <= cdf) return cand_id[k];
    }
    return cand_id[n_cand - 1U];
}

static size_t generate_sampled_impl(
    TlmPackage *pkg,
    const char *prompt,
    int add_sep,
    float temperature,
    size_t top_k,
    uint32_t *rng_state,
    size_t *out_gen_ids,
    size_t max_gen_tokens,
    size_t *out_total_steps,
    TlmTokenCallback on_token,
    void *cb_ctx
) {
    TlmModel *m = &pkg->model;
    size_t S = m->cfg.max_seq_len;
    size_t prompt_ids[64];
    size_t n_prompt = 0;

    if (prompt && prompt[0] != '\0') {
        n_prompt = tlm_tokenize_text(pkg, prompt, prompt_ids, 64);
        size_t reserve = add_sep ? 3U : 2U;
        if (n_prompt + reserve >= S) n_prompt = S - reserve - 1U;
    }

    size_t pos = 0;
    const float *logits = tlm_forward(m, pkg->bos_id, pos++);
    for (size_t i = 0; i < n_prompt; ++i) {
        logits = tlm_forward(m, prompt_ids[i], pos++);
    }
    if (add_sep) {
        logits = tlm_forward(m, pkg->sep_id, pos++);
    }

    /* Sliding window of recent generated tokens for repetition penalty (zero malloc) */
    size_t recent[32];
    size_t n_recent = 0;
    size_t recent_pos = 0;
    const float rep_penalty = pkg->is_subword ? 1.15f : 1.12f;

    size_t gen = 0;
    while (gen < max_gen_tokens && pos < S) {
        size_t next = sample_top_k_penalized(
            pkg, logits, m->cfg.vocab_size, temperature, top_k,
            rep_penalty, recent, n_recent, rng_state
        );
        if (next == pkg->eos_id) break;
        if (out_gen_ids) out_gen_ids[gen] = next;
        if (on_token) {
            on_token(pkg->vocab[next], (gen == 0 && (add_sep || n_prompt == 0 || pkg->is_subword)), cb_ctx);
        }
        recent[recent_pos] = next;
        recent_pos = (recent_pos + 1U) & 31U;
        if (n_recent < 32U) n_recent++;
        gen++;
        logits = tlm_forward(m, next, pos++);
    }
    if (out_total_steps) *out_total_steps = pos;
    return gen;
}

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
) {
    return generate_sampled_impl(pkg, prompt, 0, temperature, top_k, rng_state,
                                 out_gen_ids, max_gen_tokens, out_total_steps, on_token, cb_ctx);
}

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
) {
    return generate_sampled_impl(pkg, prompt, 1, temperature, top_k, rng_state,
                                 out_gen_ids, max_gen_tokens, out_total_steps, on_token, cb_ctx);
}

static int is_punct_token(const char *t) {
    return (t[0] != '\0' && t[1] == '\0' &&
            (t[0] == '.' || t[0] == ',' || t[0] == '!' || t[0] == '?'));
}

void tlm_format_prose(
    const TlmPackage *pkg,
    const size_t *ids,
    size_t count,
    char *out_buf,
    size_t out_cap
) {
    size_t used = 0;
    out_buf[0] = '\0';
    for (size_t i = 0; i < count; ++i) {
        const char *tok = (ids[i] < pkg->model.cfg.vocab_size) ? pkg->vocab[ids[i]] : "";
        int need_space = (!pkg->is_subword && i > 0 && !is_punct_token(tok));
        int n = snprintf(out_buf + used, out_cap - used, "%s%s", need_space ? " " : "", tok);
        if (n < 0 || (size_t)n >= out_cap - used) break;
        used += (size_t)n;
    }
}
