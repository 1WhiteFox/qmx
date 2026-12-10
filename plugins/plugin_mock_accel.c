/*
 * Copyright 2026 1WhiteFox
 * SPDX-License-Identifier: Apache-2.0
 *
 * Self-contained reference QMX_PLUGIN_ACCEL (ABI v1.1) implementation.
 * Zero qmx_* host symbol calls: compiles both statically and as a standalone .so/.dll.
 */

#include "qmx_plugin_mock_accel.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef enum {
    MA_MODE_FULL   = 0,
    MA_MODE_HYBRID = 1,
    MA_MODE_MATMUL = 2
} MockMode;

typedef struct {
    uint16_t layer_idx;
    uint16_t tensor_id;
    uint8_t  quant_type;
    uint32_t rows;
    uint32_t cols;
    const void *data;
    const void *scales;
    void    *owned_data;
    void    *owned_scales;
} MockTensor;

typedef struct {
    MockMode        mode;
    QmxHeader       header;
    QmxInstruction *recipe;
    uint32_t        recipe_count;
    MockTensor     *tensors;
    uint32_t        tensor_count;
    uint32_t        max_seq_len;
    uint32_t        head_dim;
    uint32_t        rotary_dim;
    uint32_t        q_dim;
    uint32_t        kv_dim;
    float          *rope_inv_freq;
    uint32_t        rope_half_dim;

    QmxAccelHostOps host_ops;
    void           *host_ctx;

    uint32_t        layer_begin;
    uint32_t        layer_end;
    uint8_t         owns_kv;
    uint8_t         owns_lm_head;

    float          *k_cache; /* [n_offload_layers * max_seq_len * kv_dim] */
    float          *v_cache;
    int             kv_valid_len;

    float          *dev_hidden;
    size_t          dev_hidden_cap;

    int8_t         *xq_tmp;
    float          *xs_tmp;
    uint32_t        xq_cap;
    uint32_t        xs_cap;

    float          *slots_buf[8];
    size_t          slots_cap[8];
} MockAccelInst;

static QmxMockAccelCounters g_ma_cnt;

static uint32_t ma_align_up(uint32_t n, uint32_t a) {
    return (n + a - 1u) & ~(a - 1u);
}

static size_t ma_tile_data_bytes(uint8_t q) {
    if (q == QMX_QUANT_BINARY_1BIT) return 64u;
    if (q == QMX_QUANT_TERNARY_158) return 128u;
    if (q == QMX_QUANT_Q4_SYM || q == QMX_QUANT_Q4_ROW32) return 256u;
    if (q == QMX_QUANT_Q8_SYM || q == QMX_QUANT_Q8_ROW32) return 512u;
    return 0u;
}

static size_t ma_tile_row_bytes(uint8_t q) {
    if (q == QMX_QUANT_BINARY_1BIT) return 4u;
    if (q == QMX_QUANT_TERNARY_158) return 8u;
    if (q == QMX_QUANT_Q4_SYM || q == QMX_QUANT_Q4_ROW32) return 16u;
    if (q == QMX_QUANT_Q8_SYM || q == QMX_QUANT_Q8_ROW32) return 32u;
    return 0u;
}

static float ma_fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16u;
    uint32_t exp  = (uint32_t)(h >> 10u) & 0x1Fu;
    uint32_t mant = (uint32_t)(h & 0x03FFu);
    union { uint32_t u; float f; } u;
    if (exp == 0u) {
        if (mant == 0u) {
            u.u = sign;
            return u.f;
        }
        while ((mant & 0x0400u) == 0u) {
            mant <<= 1u;
            exp--;
        }
        exp++;
        mant &= ~0x0400u;
        u.u = sign | ((exp + 112u) << 23u) | (mant << 13u);
        return u.f;
    }
    if (exp == 31u) {
        u.u = sign | 0x7F800000u | (mant << 13u);
        return u.f;
    }
    u.u = sign | ((exp + 112u) << 23u) | (mant << 13u);
    return u.f;
}

static int ma_ensure_slot(MockAccelInst *inst, int sidx, size_t floats_needed) {
    if (floats_needed <= inst->slots_cap[sidx]) return 0;
    float *nb = (float *)realloc(inst->slots_buf[sidx], floats_needed * sizeof(float));
    if (!nb) return -1;
    inst->slots_buf[sidx] = nb;
    inst->slots_cap[sidx] = floats_needed;
    return 0;
}

static int ma_ensure_quant_tmp(MockAccelInst *inst, uint32_t cols) {
    uint32_t pad_c = ma_align_up(cols, QMX_TILE_COLS);
    uint32_t n_tc  = pad_c / QMX_TILE_COLS;
    if (pad_c > inst->xq_cap) {
        int8_t *nb = (int8_t *)realloc(inst->xq_tmp, pad_c * sizeof(int8_t));
        if (!nb) return -1;
        inst->xq_tmp = nb;
        inst->xq_cap = pad_c;
    }
    if (n_tc > inst->xs_cap) {
        float *nb = (float *)realloc(inst->xs_tmp, n_tc * sizeof(float));
        if (!nb) return -1;
        inst->xs_tmp = nb;
        inst->xs_cap = n_tc;
    }
    return 0;
}

static void ma_quant_act(const float *x, int8_t *xq, float *xs, uint32_t cols) {
    uint32_t pad_c = ma_align_up(cols, QMX_TILE_COLS);
    uint32_t n_tc  = pad_c / QMX_TILE_COLS;
    for (uint32_t tc = 0u; tc < n_tc; tc++) {
        uint32_t base = tc * QMX_TILE_COLS;
        float max_abs = 0.0f;
        for (uint32_t k = 0u; k < QMX_TILE_COLS; k++) {
            float v = (base + k < cols) ? fabsf(x[base + k]) : 0.0f;
            if (v > max_abs) max_abs = v;
        }
        if (max_abs < 1e-12f) {
            xs[tc] = 0.0f;
            memset(xq + base, 0, QMX_TILE_COLS);
        } else {
            float scale = max_abs / 127.0f;
            float inv   = 127.0f / max_abs;
            xs[tc] = scale;
            for (uint32_t k = 0u; k < QMX_TILE_COLS; k++) {
                float v = (base + k < cols) ? (x[base + k] * inv) : 0.0f;
                int qi = (int)(v >= 0.0f ? (v + 0.5f) : (v - 0.5f));
                if (qi > 127) qi = 127;
                if (qi < -127) qi = -127;
                xq[base + k] = (int8_t)qi;
            }
        }
    }
}

static int32_t ma_dot_row32(const uint8_t *rp, const int8_t *xp, uint8_t q) {
    int32_t acc = 0;
    if (q == QMX_QUANT_Q4_SYM || q == QMX_QUANT_Q4_ROW32) {
        for (uint32_t b = 0u; b < 16u; b++) {
            uint8_t p = rp[b];
            int32_t w0 = (int32_t)(p & 0x0Fu) - 8;
            int32_t w1 = (int32_t)(p >> 4u) - 8;
            acc += w0 * (int32_t)xp[b * 2u] + w1 * (int32_t)xp[b * 2u + 1u];
        }
    } else if (q == QMX_QUANT_Q8_SYM || q == QMX_QUANT_Q8_ROW32) {
        const int8_t *wp = (const int8_t *)rp;
        for (uint32_t i = 0u; i < QMX_TILE_COLS; i++) {
            acc += (int32_t)wp[i] * (int32_t)xp[i];
        }
    } else if (q == QMX_QUANT_TERNARY_158) {
        for (uint32_t b = 0u; b < 8u; b++) {
            uint8_t p = rp[b];
            const int8_t *x = xp + b * 4u;
            uint8_t c0 = p & 3u, c1 = (p >> 2u) & 3u, c2 = (p >> 4u) & 3u, c3 = (p >> 6u) & 3u;
            if (c0 == 1u) acc += x[0]; else if (c0 == 2u) acc -= x[0];
            if (c1 == 1u) acc += x[1]; else if (c1 == 2u) acc -= x[1];
            if (c2 == 1u) acc += x[2]; else if (c2 == 2u) acc -= x[2];
            if (c3 == 1u) acc += x[3]; else if (c3 == 2u) acc -= x[3];
        }
    } else if (q == QMX_QUANT_BINARY_1BIT) {
        for (uint32_t b = 0u; b < 4u; b++) {
            uint8_t p = rp[b];
            const int8_t *x = xp + b * 8u;
            for (uint32_t k = 0u; k < 8u; k++) {
                acc += ((p >> k) & 1u) ? (int32_t)x[k] : -(int32_t)x[k];
            }
        }
    }
    return acc;
}

static int ma_matmul_one(MockAccelInst *inst, const MockTensor *w,
                         const float *x_f32, float *out_f32, int accumulate) {
    if (!w || !w->data || !w->scales) return -1;
    if (ma_ensure_quant_tmp(inst, w->cols) != 0) return -1;
    ma_quant_act(x_f32, inst->xq_tmp, inst->xs_tmp, w->cols);

    uint32_t pad_r = ma_align_up(w->rows, QMX_TILE_ROWS);
    uint32_t pad_c = ma_align_up(w->cols, QMX_TILE_COLS);
    uint32_t n_tr  = pad_r / QMX_TILE_ROWS;
    uint32_t n_tc  = pad_c / QMX_TILE_COLS;
    uint8_t  q     = w->quant_type;
    int      row_sc = (q == QMX_QUANT_Q4_ROW32 || q == QMX_QUANT_Q8_ROW32);
    size_t   tbytes = ma_tile_data_bytes(q);
    size_t   rbytes = ma_tile_row_bytes(q);
    const uint8_t  *base_d   = (const uint8_t *)w->data;
    const float    *sc_f32   = (const float *)w->scales;
    const uint16_t *sc_f16   = (const uint16_t *)w->scales;

    for (uint32_t tr = 0u; tr < n_tr; tr++) {
        uint32_t r_base = tr * QMX_TILE_ROWS;
        float acc[QMX_TILE_ROWS];
        for (uint32_t lr = 0u; lr < QMX_TILE_ROWS; lr++) {
            acc[lr] = (accumulate && (r_base + lr < w->rows)) ? out_f32[r_base + lr] : 0.0f;
        }
        for (uint32_t tc = 0u; tc < n_tc; tc++) {
            uint32_t tidx = tr * n_tc + tc;
            float x_sc = inst->xs_tmp[tc];
            float t_sc = row_sc ? 0.0f : (sc_f32[tidx] * x_sc);
            const uint16_t *rsc = row_sc ? (sc_f16 + (size_t)tidx * QMX_TILE_ROWS) : NULL;
            const uint8_t  *tp  = base_d + (size_t)tidx * tbytes;
            const int8_t   *xp  = inst->xq_tmp + (size_t)tc * QMX_TILE_COLS;
            for (uint32_t lr = 0u; lr < QMX_TILE_ROWS; lr++) {
                if (r_base + lr >= w->rows) break;
                int32_t dot = ma_dot_row32(tp + (size_t)lr * rbytes, xp, q);
                float sc = row_sc ? (ma_fp16_to_fp32(rsc[lr]) * x_sc) : t_sc;
                acc[lr] += (float)dot * sc;
            }
        }
        for (uint32_t lr = 0u; lr < QMX_TILE_ROWS; lr++) {
            if (r_base + lr < w->rows) out_f32[r_base + lr] = acc[lr];
        }
    }
    return 0;
}

static const MockTensor *ma_find_tensor(const MockAccelInst *inst, uint16_t layer_idx, uint16_t tid) {
    for (uint32_t i = 0u; i < inst->tensor_count; i++) {
        if (inst->tensors[i].layer_idx == layer_idx && inst->tensors[i].tensor_id == tid) {
            return &inst->tensors[i];
        }
    }
    return NULL;
}

static void ma_rmsnorm(float *out, const float *x, const float *w, uint32_t n, float eps) {
    float ss = 0.0f;
    for (uint32_t i = 0u; i < n; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    for (uint32_t i = 0u; i < n; i++) out[i] = x[i] * inv * w[i];
}

static void ma_layernorm(float *out, const float *x, const float *w, uint32_t n, float eps) {
    float mean = 0.0f;
    for (uint32_t i = 0u; i < n; i++) mean += x[i];
    mean /= (float)n;
    float var = 0.0f;
    for (uint32_t i = 0u; i < n; i++) {
        float d = x[i] - mean;
        var += d * d;
    }
    float inv = 1.0f / sqrtf(var / (float)n + eps);
    for (uint32_t i = 0u; i < n; i++) out[i] = (x[i] - mean) * inv * w[i];
}

static void ma_rope_vec(float *vec, const float *inv_freq, uint32_t n_heads,
                        uint32_t head_dim, uint32_t rotary_dim, float pos, int split_half) {
    uint32_t half = rotary_dim / 2u;
    for (uint32_t h = 0u; h < n_heads; h++) {
        float *hv = vec + (size_t)h * head_dim;
        for (uint32_t i = 0u; i < half; i++) {
            float ang = pos * inv_freq[i];
            float c = cosf(ang), s = sinf(ang);
            uint32_t i0 = split_half ? i : (i * 2u);
            uint32_t i1 = split_half ? (i + half) : (i * 2u + 1u);
            float v0 = hv[i0], v1 = hv[i1];
            hv[i0] = v0 * c - v1 * s;
            hv[i1] = v0 * s + v1 * c;
        }
    }
}

static void ma_softcap(float *vec, uint32_t n, float cap) {
    if (cap <= 0.0f) return;
    float inv_cap = 1.0f / cap;
    for (uint32_t i = 0u; i < n; i++) {
        vec[i] = cap * tanhf(vec[i] * inv_cap);
    }
}

static int ma_parse_int_opt(const char *opts, const char *key, int fallback, int *out_is_all) {
    if (out_is_all) *out_is_all = 0;
    if (!opts) return fallback;
    size_t klen = strlen(key);
    const char *p = opts;
    while ((p = strstr(p, key)) != NULL) {
        if ((p == opts || p[-1] == ',' || p[-1] == ';') && p[klen] == '=') {
            const char *v = p + klen + 1u;
            if (strncmp(v, "all", 3u) == 0 && (v[3] == '\0' || v[3] == ',' || v[3] == ';')) {
                if (out_is_all) *out_is_all = 1;
                return -1;
            }
            return atoi(v);
        }
        p += klen;
    }
    return fallback;
}

static int ma_has_opt_kv(const char *opts, const char *kv) {
    if (!opts) return 0;
    size_t len = strlen(kv);
    const char *p = opts;
    while ((p = strstr(p, kv)) != NULL) {
        if ((p == opts || p[-1] == ',' || p[-1] == ';') &&
            (p[len] == '\0' || p[len] == ',' || p[len] == ';')) {
            return 1;
        }
        p += len;
    }
    return 0;
}

static void ma_free_inst(MockAccelInst *inst) {
    if (!inst) return;
    if (inst->tensors) {
        for (uint32_t i = 0u; i < inst->tensor_count; i++) {
            free(inst->tensors[i].owned_data);
            free(inst->tensors[i].owned_scales);
        }
        free(inst->tensors);
    }
    free(inst->recipe);
    free(inst->rope_inv_freq);
    free(inst->k_cache);
    free(inst->v_cache);
    free(inst->dev_hidden);
    free(inst->xq_tmp);
    free(inst->xs_tmp);
    for (int i = 0; i < 8; i++) free(inst->slots_buf[i]);
    free(inst);
}

static int ma_bind_model(void *plugin_ctx,
                         const QmxAccelModelView *mv,
                         const QmxAccelHostOps   *host_ops,
                         void                    *host_ctx,
                         const char              *opts,
                         QmxAccelInstance        *out_inst,
                         QmxAccelBindResult      *out_res) {
    (void)plugin_ctx;
    g_ma_cnt.bind_calls++;
    if (!mv || mv->struct_size != (uint32_t)sizeof(QmxAccelModelView) ||
        !mv->header || !mv->recipe || !mv->tensors || !out_inst || !out_res) {
        return -1;
    }
    if (ma_has_opt_kv(opts, "fail=oom")) {
        return -2;
    }

    MockMode mode = MA_MODE_FULL;
    if (ma_has_opt_kv(opts, "mode=hybrid")) mode = MA_MODE_HYBRID;
    else if (ma_has_opt_kv(opts, "mode=matmul")) mode = MA_MODE_MATMUL;

    if (mode == MA_MODE_HYBRID && (!host_ops || !host_ops->exec_rope_attn)) {
        return -3;
    }

    uint32_t n_layers = mv->header->num_layers;
    int is_all = 0;
    int req_layers = ma_parse_int_opt(opts, "layers", (int)n_layers, &is_all);
    uint32_t l_end = is_all ? n_layers : (req_layers < 0 ? 0u : (uint32_t)req_layers);
    if (l_end > n_layers) l_end = n_layers;

    int req_head = ma_parse_int_opt(opts, "lm_head", (mode == MA_MODE_FULL && l_end == n_layers) ? 1 : 0, NULL);

    MockAccelInst *inst = (MockAccelInst *)calloc(1u, sizeof(MockAccelInst));
    if (!inst) return -1;

    inst->mode          = mode;
    inst->header        = *mv->header;
    inst->recipe_count  = mv->recipe_count;
    inst->tensor_count  = mv->tensor_count;
    inst->max_seq_len   = mv->max_seq_len;
    inst->head_dim      = mv->head_dim;
    inst->rotary_dim    = mv->rotary_dim;
    inst->q_dim         = mv->q_dim;
    inst->kv_dim        = mv->kv_dim;
    inst->rope_half_dim = mv->rope_half_dim;
    inst->host_ctx      = host_ctx;
    if (host_ops) inst->host_ops = *host_ops;

    inst->layer_begin   = 0u;
    inst->layer_end     = (mode == MA_MODE_MATMUL) ? 0u : l_end;
    inst->owns_kv       = (mode == MA_MODE_FULL && l_end > 0u) ? 1u : 0u;
    inst->owns_lm_head  = (mode != MA_MODE_MATMUL && req_head > 0) ? 1u : 0u;

    inst->recipe = (QmxInstruction *)malloc((size_t)mv->recipe_count * sizeof(QmxInstruction));
    inst->tensors = (MockTensor *)calloc(mv->tensor_count, sizeof(MockTensor));
    inst->rope_inv_freq = (float *)malloc((size_t)mv->rope_half_dim * sizeof(float));
    if (!inst->recipe || !inst->tensors || !inst->rope_inv_freq) {
        ma_free_inst(inst);
        return -1;
    }
    memcpy(inst->recipe, mv->recipe, (size_t)mv->recipe_count * sizeof(QmxInstruction));
    memcpy(inst->rope_inv_freq, mv->rope_inv_freq, (size_t)mv->rope_half_dim * sizeof(float));

    for (uint32_t i = 0u; i < mv->tensor_count; i++) {
        const QmxAccelTensorView *src = &mv->tensors[i];
        MockTensor *dst = &inst->tensors[i];
        dst->layer_idx  = src->layer_idx;
        dst->tensor_id  = src->tensor_id;
        dst->quant_type = src->quant_type;
        dst->rows       = src->rows;
        dst->cols       = src->cols;
        dst->data       = src->data;
        dst->scales     = src->scales;

        /* Direct-from-reader upload when running on top of STREAM mode */
        if (dst->data == NULL && mv->reader && mv->reader->read && src->data_size > 0u) {
            dst->owned_data = malloc(src->data_size);
            if (!dst->owned_data ||
                mv->reader->read(mv->reader->ctx, src->data_file_offset, dst->owned_data, src->data_size) != 0) {
                ma_free_inst(inst);
                return -1;
            }
            dst->data = dst->owned_data;
        }
        if (dst->scales == NULL && src->quant_type != QMX_QUANT_FP32 &&
            mv->reader && mv->reader->read && src->scales_size > 0u) {
            dst->owned_scales = malloc(src->scales_size);
            if (!dst->owned_scales ||
                mv->reader->read(mv->reader->ctx, src->scales_file_offset, dst->owned_scales, src->scales_size) != 0) {
                ma_free_inst(inst);
                return -1;
            }
            dst->scales = dst->owned_scales;
        }
    }

    if (inst->owns_kv) {
        size_t kv_n = (size_t)(inst->layer_end - inst->layer_begin) * (size_t)inst->max_seq_len * (size_t)inst->kv_dim;
        inst->k_cache = (float *)calloc(kv_n, sizeof(float));
        inst->v_cache = (float *)calloc(kv_n, sizeof(float));
        if (!inst->k_cache || !inst->v_cache) {
            ma_free_inst(inst);
            return -1;
        }
    }

    memset(out_res, 0, sizeof(*out_res));
    out_res->struct_size      = (uint32_t)sizeof(QmxAccelBindResult);
    out_res->layer_begin      = inst->layer_begin;
    out_res->layer_end        = inst->layer_end;
    out_res->owns_kv_cache    = inst->owns_kv;
    out_res->owns_lm_head     = inst->owns_lm_head;
    out_res->owns_matmul_only = (mode == MA_MODE_MATMUL) ? 1u : 0u;
    *out_inst = inst;
    return 0;
}

static void ma_unbind_model(void *plugin_ctx, QmxAccelInstance raw_inst) {
    (void)plugin_ctx;
    g_ma_cnt.unbind_calls++;
    ma_free_inst((MockAccelInst *)raw_inst);
}

static uint32_t ma_slot_width(const MockAccelInst *inst, uint16_t slot) {
    uint32_t att_d = (inst->q_dim > inst->header.hidden_dim) ? inst->q_dim : inst->header.hidden_dim;
    if (slot == QMX_BUF_X || slot == QMX_BUF_XB2) return inst->header.hidden_dim;
    if (slot == QMX_BUF_XB || slot == QMX_BUF_Q)  return att_d;
    if (slot == QMX_BUF_K || slot == QMX_BUF_V)   return inst->kv_dim;
    return inst->header.intermediate_dim;
}

static int ma_exec_layers(void *plugin_ctx, QmxAccelInstance raw_inst,
                          uint32_t layer_begin, uint32_t layer_end,
                          float *x_io, int batch_size, int base_pos, int keep_on_device) {
    (void)plugin_ctx;
    MockAccelInst *inst = (MockAccelInst *)raw_inst;
    if (!inst || !x_io || batch_size <= 0 || layer_begin < inst->layer_begin || layer_end > inst->layer_end) {
        return -1;
    }
    g_ma_cnt.exec_layers_calls++;

    const QmxHeader *h = &inst->header;
    uint32_t dim       = h->hidden_dim;
    uint32_t inter_dim = h->intermediate_dim;
    uint32_t head_dim  = inst->head_dim;
    uint32_t n_heads   = h->num_heads;
    uint32_t n_kv      = h->num_kv_heads;
    uint32_t kv_mul    = n_heads / n_kv;
    float eps          = (h->rms_norm_eps > 1e-9f && h->rms_norm_eps < 1e-1f) ? h->rms_norm_eps : 1e-5f;
    float inv_sqrt_hd  = 1.0f / sqrtf((float)head_dim);
    float attn_cap     = ((h->flags & QMX_FLAG_ATTN_SOFTCAP) != 0u) ? h->attn_softcap : 0.0f;

    for (uint16_t sl = 0u; sl < 8u; sl++) {
        if (ma_ensure_slot(inst, (int)sl, (size_t)batch_size * (size_t)ma_slot_width(inst, sl)) != 0) {
            return -1;
        }
    }
    memcpy(inst->slots_buf[QMX_BUF_X], x_io, (size_t)batch_size * (size_t)dim * sizeof(float));

    for (uint32_t l = layer_begin; l < layer_end; l++) {
        for (uint32_t pc = 0u; pc < inst->recipe_count; pc++) {
            const QmxInstruction *in = &inst->recipe[pc];
            uint16_t sb = in->src_buf, db = in->dst_buf;
            if (sb >= 8u || db >= 8u) continue;
            const MockTensor *w = (in->tensor_id != QMX_TID_NONE) ? ma_find_tensor(inst, (uint16_t)l, in->tensor_id) : NULL;
            uint32_t sw = ma_slot_width(inst, sb);
            uint32_t dw = ma_slot_width(inst, db);

            switch (in->op) {
                case QMX_OP_NOP:
                case QMX_OP_QUANT_ACT:
                    break;

                case QMX_OP_RMSNORM:
                case QMX_OP_SUBNORM:
                    if (w && w->data) {
                        for (int b = 0; b < batch_size; b++) {
                            ma_rmsnorm(inst->slots_buf[db] + (size_t)b * dw,
                                       inst->slots_buf[sb] + (size_t)b * sw,
                                       (const float *)w->data, w->cols, eps);
                        }
                    }
                    break;

                case QMX_OP_LAYERNORM:
                    if (w && w->data) {
                        for (int b = 0; b < batch_size; b++) {
                            ma_layernorm(inst->slots_buf[db] + (size_t)b * dw,
                                         inst->slots_buf[sb] + (size_t)b * sw,
                                         (const float *)w->data, w->cols, eps);
                        }
                    }
                    break;

                case QMX_OP_QK_NORM:
                    if (w && w->data) {
                        uint32_t vdim = (db == QMX_BUF_K) ? inst->kv_dim : inst->q_dim;
                        uint32_t nh = vdim / head_dim;
                        for (int b = 0; b < batch_size; b++) {
                            float *dst = inst->slots_buf[db] + (size_t)b * dw;
                            for (uint32_t hh = 0u; hh < nh; hh++) {
                                ma_rmsnorm(dst + (size_t)hh * head_dim, dst + (size_t)hh * head_dim,
                                           (const float *)w->data, head_dim, eps);
                            }
                        }
                    }
                    break;

                case QMX_OP_MATMUL:
                case QMX_OP_MATMUL_ADD:
                    if (w) {
                        int acc = (in->op == QMX_OP_MATMUL_ADD) ? 1 : 0;
                        for (int b = 0; b < batch_size; b++) {
                            if (ma_matmul_one(inst, w,
                                              inst->slots_buf[sb] + (size_t)b * sw,
                                              inst->slots_buf[db] + (size_t)b * dw, acc) != 0) {
                                return -1;
                            }
                        }
                    }
                    break;

                case QMX_OP_ADD_BIAS:
                    if (w && w->data) {
                        const float *bias = (const float *)w->data;
                        for (int b = 0; b < batch_size; b++) {
                            float *dst = inst->slots_buf[db] + (size_t)b * dw;
                            for (uint32_t i = 0u; i < w->cols; i++) dst[i] += bias[i];
                        }
                    }
                    break;

                case QMX_OP_ROPE:
                    if (inst->mode == MA_MODE_HYBRID) {
                        /* Tier-0 hybrid: handled together with KV + Attention in host_ops->exec_rope_attn */
                        break;
                    }
                    {
                        int split_half = ((in->flags & 1u) != 0u) || ((h->flags & QMX_FLAG_ROPE_SPLIT_HALF) != 0u);
                        for (int b = 0; b < batch_size; b++) {
                            ma_rope_vec(inst->slots_buf[sb] + (size_t)b * sw, inst->rope_inv_freq,
                                        n_heads, head_dim, inst->rotary_dim, (float)(base_pos + b), split_half);
                            ma_rope_vec(inst->slots_buf[db] + (size_t)b * dw, inst->rope_inv_freq,
                                        n_kv, head_dim, inst->rotary_dim, (float)(base_pos + b), split_half);
                        }
                    }
                    break;

                case QMX_OP_ATTN:
                    if (inst->mode == MA_MODE_HYBRID) {
                        g_ma_cnt.host_rope_attn_calls++;
                        /* Pack tightly if slot width != q_dim */
                        if (sw == inst->q_dim && dw == inst->q_dim) {
                            if (inst->host_ops.exec_rope_attn(inst->host_ctx, l,
                                                              inst->slots_buf[sb],
                                                              inst->slots_buf[QMX_BUF_K],
                                                              inst->slots_buf[QMX_BUF_V],
                                                              inst->slots_buf[db],
                                                              batch_size, base_pos) != 0) {
                                return -1;
                            }
                        } else {
                            for (int b = 0; b < batch_size; b++) {
                                if (inst->host_ops.exec_rope_attn(inst->host_ctx, l,
                                                                  inst->slots_buf[sb] + (size_t)b * sw,
                                                                  inst->slots_buf[QMX_BUF_K] + (size_t)b * inst->kv_dim,
                                                                  inst->slots_buf[QMX_BUF_V] + (size_t)b * inst->kv_dim,
                                                                  inst->slots_buf[db] + (size_t)b * dw,
                                                                  1, base_pos + b) != 0) {
                                    return -1;
                                }
                            }
                        }
                        break;
                    }
                    {
                        size_t loff = (size_t)(l - inst->layer_begin) * (size_t)inst->max_seq_len * (size_t)inst->kv_dim;
                        int use_swa = (h->sliding_window > 0u);
                        if (use_swa && h->swa_pattern >= 2u && (((l + 1u) % (uint32_t)h->swa_pattern) == 0u)) {
                            use_swa = 0;
                        }
                        for (int b = 0; b < batch_size; b++) {
                            int pos = base_pos + b;
                            if (pos < 0 || (uint32_t)pos >= inst->max_seq_len) return -1;
                            float *kc = inst->k_cache + loff + (size_t)pos * inst->kv_dim;
                            float *vc = inst->v_cache + loff + (size_t)pos * inst->kv_dim;
                            memcpy(kc, inst->slots_buf[QMX_BUF_K] + (size_t)b * inst->kv_dim, (size_t)inst->kv_dim * sizeof(float));
                            memcpy(vc, inst->slots_buf[QMX_BUF_V] + (size_t)b * inst->kv_dim, (size_t)inst->kv_dim * sizeof(float));
                            if (pos + 1 > inst->kv_valid_len) inst->kv_valid_len = pos + 1;

                            int t_start = (use_swa && pos >= (int)h->sliding_window) ? (pos - (int)h->sliding_window + 1) : 0;
                            const float *q_b = inst->slots_buf[sb] + (size_t)b * sw;
                            float *o_b       = inst->slots_buf[db] + (size_t)b * dw;

                            for (uint32_t hh = 0u; hh < n_heads; hh++) {
                                const float *qh = q_b + (size_t)hh * head_dim;
                                float *oh       = o_b + (size_t)hh * head_dim;
                                uint32_t kvh    = hh / kv_mul;
                                float m_run = -1e30f;
                                float l_run = 0.0f;
                                memset(oh, 0, (size_t)head_dim * sizeof(float));

                                for (int t = t_start; t <= pos; t++) {
                                    const float *kt = inst->k_cache + loff + (size_t)t * inst->kv_dim + (size_t)kvh * head_dim;
                                    const float *vt = inst->v_cache + loff + (size_t)t * inst->kv_dim + (size_t)kvh * head_dim;
                                    float sc = 0.0f;
                                    for (uint32_t d = 0u; d < head_dim; d++) sc += qh[d] * kt[d];
                                    sc *= inv_sqrt_hd;
                                    if (attn_cap > 0.0f) sc = attn_cap * tanhf(sc / attn_cap);
                                    float m_new = (sc > m_run) ? sc : m_run;
                                    float alpha = (l_run > 0.0f) ? expf(m_run - m_new) : 0.0f;
                                    float p     = expf(sc - m_new);
                                    for (uint32_t d = 0u; d < head_dim; d++) oh[d] = oh[d] * alpha + p * vt[d];
                                    l_run = l_run * alpha + p;
                                    m_run = m_new;
                                }
                                float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
                                for (uint32_t d = 0u; d < head_dim; d++) oh[d] *= inv_l;
                            }
                        }
                    }
                    break;

                case QMX_OP_SWIGLU:
                    for (int b = 0; b < batch_size; b++) {
                        const float *g = inst->slots_buf[sb] + (size_t)b * sw;
                        float *u       = inst->slots_buf[db] + (size_t)b * dw;
                        for (uint32_t i = 0u; i < inter_dim; i++) {
                            float v = g[i];
                            u[i] = (v / (1.0f + expf(-v))) * u[i];
                        }
                    }
                    break;

                case QMX_OP_SILU:
                    for (int b = 0; b < batch_size; b++) {
                        const float *g = inst->slots_buf[sb] + (size_t)b * sw;
                        float *u       = inst->slots_buf[db] + (size_t)b * dw;
                        for (uint32_t i = 0u; i < inter_dim; i++) {
                            float v = g[i];
                            u[i] = v / (1.0f + expf(-v));
                        }
                    }
                    break;

                case QMX_OP_GEGLU:
                    for (int b = 0; b < batch_size; b++) {
                        const float *g = inst->slots_buf[sb] + (size_t)b * sw;
                        float *u       = inst->slots_buf[db] + (size_t)b * dw;
                        for (uint32_t i = 0u; i < inter_dim; i++) {
                            float x = g[i];
                            float z = 0.7978845608f * (x + 0.044715f * x * x * x);
                            u[i] = (0.5f * x * (1.0f + tanhf(z))) * u[i];
                        }
                    }
                    break;

                case QMX_OP_RELU2:
                    for (int b = 0; b < batch_size; b++) {
                        const float *g = inst->slots_buf[sb] + (size_t)b * sw;
                        float *u       = inst->slots_buf[db] + (size_t)b * dw;
                        for (uint32_t i = 0u; i < inter_dim; i++) {
                            float v = (g[i] > 0.0f) ? (g[i] * g[i]) : 0.0f;
                            u[i] = v * u[i];
                        }
                    }
                    break;

                case QMX_OP_RESIDUAL_ADD:
                    for (int b = 0; b < batch_size; b++) {
                        const float *src = inst->slots_buf[sb] + (size_t)b * sw;
                        float *dst       = inst->slots_buf[db] + (size_t)b * dw;
                        for (uint32_t i = 0u; i < dim; i++) dst[i] += src[i];
                    }
                    break;

                case QMX_OP_SCALE_MUL:
                    if (w && w->data) {
                        const float *sc_w = (const float *)w->data;
                        for (int b = 0; b < batch_size; b++) {
                            const float *src = inst->slots_buf[sb] + (size_t)b * sw;
                            float *dst       = inst->slots_buf[db] + (size_t)b * dw;
                            for (uint32_t i = 0u; i < w->cols; i++) dst[i] = src[i] * sc_w[i];
                        }
                    }
                    break;

                default:
                    return -1;
            }
        }
    }

    size_t n_floats = (size_t)batch_size * (size_t)dim;
    if (keep_on_device) {
        if (n_floats > inst->dev_hidden_cap) {
            float *nb = (float *)realloc(inst->dev_hidden, n_floats * sizeof(float));
            if (!nb) return -1;
            inst->dev_hidden     = nb;
            inst->dev_hidden_cap = n_floats;
        }
        memcpy(inst->dev_hidden, inst->slots_buf[QMX_BUF_X], n_floats * sizeof(float));
    } else {
        memcpy(x_io, inst->slots_buf[QMX_BUF_X], n_floats * sizeof(float));
    }
    return 0;
}

static int ma_exec_lm_head(void *plugin_ctx, QmxAccelInstance raw_inst,
                           const float *x_host_or_null, int token_idx, float *out_logits) {
    (void)plugin_ctx;
    MockAccelInst *inst = (MockAccelInst *)raw_inst;
    if (!inst || !out_logits || token_idx < 0) return -1;
    g_ma_cnt.exec_lm_head_calls++;

    const QmxHeader *h = &inst->header;
    uint32_t dim = h->hidden_dim;
    float eps = (h->rms_norm_eps > 1e-9f && h->rms_norm_eps < 1e-1f) ? h->rms_norm_eps : 1e-5f;

    const float *x_vec = x_host_or_null;
    if (!x_vec) {
        size_t off = (size_t)token_idx * (size_t)dim;
        if (!inst->dev_hidden || off + dim > inst->dev_hidden_cap) return -1;
        x_vec = inst->dev_hidden + off;
    }

    if (ma_ensure_slot(inst, QMX_BUF_XB, dim) != 0) return -1;
    float *normed = inst->slots_buf[QMX_BUF_XB];
    const MockTensor *w_fin = ma_find_tensor(inst, 0xFFFFu, QMX_TID_RMS_FINAL);
    const MockTensor *b_fin = ma_find_tensor(inst, 0xFFFFu, QMX_TID_RMS_FINAL_BIAS);
    if (w_fin && w_fin->data) {
        if (b_fin && b_fin->data) {
            ma_layernorm(normed, x_vec, (const float *)w_fin->data, dim, eps);
            const float *bf = (const float *)b_fin->data;
            for (uint32_t i = 0u; i < dim; i++) normed[i] += bf[i];
        } else {
            ma_rmsnorm(normed, x_vec, (const float *)w_fin->data, dim, eps);
        }
    } else {
        memcpy(normed, x_vec, (size_t)dim * sizeof(float));
    }

    const MockTensor *w_cls = ma_find_tensor(inst, 0xFFFFu, QMX_TID_LM_HEAD);
    if (!w_cls && (h->flags & QMX_FLAG_SHARED_CLASSIFIER) != 0u) {
        w_cls = ma_find_tensor(inst, 0xFFFFu, QMX_TID_TOKEN_EMB);
    }
    if (!w_cls) return -1;
    if (ma_matmul_one(inst, w_cls, normed, out_logits, 0) != 0) return -1;

    if ((h->flags & QMX_FLAG_LOGIT_SOFTCAP) != 0u && h->logit_softcap > 0.0f) {
        ma_softcap(out_logits, h->vocab_size, h->logit_softcap);
    }
    return 0;
}

static int ma_exec_matmul(void *plugin_ctx, QmxAccelInstance raw_inst,
                          uint32_t tensor_idx, const float *x_f32,
                          float *out_f32, int batch_size, int accumulate) {
    (void)plugin_ctx;
    MockAccelInst *inst = (MockAccelInst *)raw_inst;
    if (!inst || !x_f32 || !out_f32 || batch_size <= 0 || tensor_idx >= inst->tensor_count) return -1;
    g_ma_cnt.exec_matmul_calls++;
    const MockTensor *w = &inst->tensors[tensor_idx];
    for (int b = 0; b < batch_size; b++) {
        if (ma_matmul_one(inst, w, x_f32 + (size_t)b * w->cols,
                          out_f32 + (size_t)b * w->rows, accumulate) != 0) {
            return -1;
        }
    }
    return 0;
}

static int ma_kv_shift(void *plugin_ctx, QmxAccelInstance raw_inst,
                       int cur_pos, int shift, int sink_count) {
    (void)plugin_ctx;
    MockAccelInst *inst = (MockAccelInst *)raw_inst;
    if (!inst || !inst->owns_kv || !inst->k_cache || !inst->v_cache) return 0;
    if (shift <= 0 || shift >= cur_pos) return 0;
    g_ma_cnt.kv_shift_calls++;

    int keep = cur_pos - shift;
    if (sink_count < 0 || sink_count >= keep) sink_count = 0;
    int tail_keep = keep - sink_count;
    int src_start = sink_count + shift;
    int split_half = (inst->header.flags & QMX_FLAG_ROPE_SPLIT_HALF) != 0u;
    uint32_t n_off = inst->layer_end - inst->layer_begin;

    for (uint32_t li = 0u; li < n_off; li++) {
        size_t loff = (size_t)li * (size_t)inst->max_seq_len * (size_t)inst->kv_dim;
        memmove(inst->k_cache + loff + (size_t)sink_count * inst->kv_dim,
                inst->k_cache + loff + (size_t)src_start * inst->kv_dim,
                (size_t)tail_keep * (size_t)inst->kv_dim * sizeof(float));
        memmove(inst->v_cache + loff + (size_t)sink_count * inst->kv_dim,
                inst->v_cache + loff + (size_t)src_start * inst->kv_dim,
                (size_t)tail_keep * (size_t)inst->kv_dim * sizeof(float));
        for (int p = sink_count; p < keep; p++) {
            ma_rope_vec(inst->k_cache + loff + (size_t)p * inst->kv_dim,
                        inst->rope_inv_freq, inst->header.num_kv_heads,
                        inst->head_dim, inst->rotary_dim, -(float)shift, split_half);
        }
    }
    inst->kv_valid_len = keep;
    return 0;
}

static int ma_kv_truncate(void *plugin_ctx, QmxAccelInstance raw_inst, int new_len) {
    (void)plugin_ctx;
    MockAccelInst *inst = (MockAccelInst *)raw_inst;
    if (!inst) return -1;
    g_ma_cnt.kv_truncate_calls++;
    inst->kv_valid_len = (new_len < 0) ? 0 : new_len;
    return 0;
}

static void ma_format_status(void *plugin_ctx, QmxAccelInstance raw_inst, char *dst, size_t dst_cap) {
    (void)plugin_ctx;
    MockAccelInst *inst = (MockAccelInst *)raw_inst;
    if (!inst || !dst || dst_cap == 0u) return;
    const char *mname = (inst->mode == MA_MODE_HYBRID) ? "hybrid-tier0"
                      : ((inst->mode == MA_MODE_MATMUL) ? "matmul-only" : "full");
    snprintf(dst, dst_cap, "MockAccel(%s, layers=%u..%u, head=%s, kv=%s)",
             mname, inst->layer_begin, inst->layer_end,
             inst->owns_lm_head ? "dev" : "cpu",
             inst->owns_kv ? "dev" : "cpu");
}

static const QmxAccelVTable g_ma_vtable = {
    (uint32_t)sizeof(QmxAccelVTable),
    QMX_ACCEL_API_VERSION,
    ma_bind_model,
    ma_unbind_model,
    ma_exec_layers,
    ma_exec_lm_head,
    ma_exec_matmul,
    ma_kv_shift,
    ma_kv_truncate,
    ma_format_status
};

static const QmxPluginDesc g_ma_desc = {
    QMX_PLUGIN_ABI_VERSION_1_1,
    (uint32_t)sizeof(QmxPluginDesc),
    QMX_PLUGIN_ACCEL,
    "mock_accel",
    "1.4b",
    NULL,
    NULL,
    { .accel = { "mock", &g_ma_vtable } }
};

const QmxPluginDesc *qmx_plugin_mock_accel_desc(void) {
    return &g_ma_desc;
}

void qmx_plugin_mock_accel_reset_counters(void) {
    memset(&g_ma_cnt, 0, sizeof(g_ma_cnt));
}

const QmxMockAccelCounters *qmx_plugin_mock_accel_counters(void) {
    return &g_ma_cnt;
}

#ifdef QMX_PLUGIN_SHARED
QMX_PLUGIN_EXPORT const QmxPluginDesc *qmx_plugin_entry(uint32_t host_abi_version) {
    if (host_abi_version < QMX_PLUGIN_ABI_VERSION_1_1) return NULL;
    return &g_ma_desc;
}
#endif
