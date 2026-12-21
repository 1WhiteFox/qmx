/*
 * Copyright 2026 1WhiteFox
 * SPDX-License-Identifier: Apache-2.0
 */

#if !defined(_WIN32) && !defined(__DJGPP__)
    #ifndef _POSIX_C_SOURCE
        #define _POSIX_C_SOURCE 200809L
    #endif
#endif

#include "../include/qmx_runtime.h"
#include "../include/qmx_kernels.h"
#ifndef QMX_NO_MALLOC
#include <stdlib.h>
#endif
#include <string.h>

#if !defined(QMX_NO_STDIO) && (defined(__unix__) || defined(__APPLE__))
    #define QMX_HAS_PREAD 1
    #include <fcntl.h>
    #include <unistd.h>
    #include <errno.h>
#else
    #define QMX_HAS_PREAD 0
#endif

#if !defined(QMX_NO_STDIO) && defined(_WIN32) && !defined(QMX_WIN98_COMPAT)
    #define QMX_HAS_WIN32_PREAD 1
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #include <windows.h>
    #define QMX_WIN32_EV_POOL 32
#else
    #define QMX_HAS_WIN32_PREAD 0
#endif

#if defined(QMX_USE_MMAP) && !defined(QMX_NO_MMAP) && !defined(QMX_NO_STDIO) && (defined(__unix__) || defined(__APPLE__))
    #define QMX_HAS_MMAP 1
    #include <sys/mman.h>
#else
    #define QMX_HAS_MMAP 0
#endif

#if defined(QMX_USE_MMAP) && !defined(QMX_NO_MMAP) && !defined(QMX_NO_STDIO) && defined(_WIN32) && !defined(QMX_WIN98_COMPAT)
    #define QMX_HAS_WIN32_MMAP 1
#else
    #define QMX_HAS_WIN32_MMAP 0
#endif

#define QMX_DESC_BATCH 16u

typedef struct {
    QmxReader      reader;
    const uint8_t *mem;
    uint64_t       total_slice;
    const char    *mmap_path;
    uint64_t       mmap_base_offset;
} QmxSource;

typedef struct {
    QmxHeader       header;
    int             is_v11;
    int             is_v12;
    uint8_t         has_critical_ext;
    uint8_t         has_model_meta;
    QmxExtModelMeta model_meta;
    uint8_t           has_moe;
    QmxExtMoEConfig   moe_cfg;
    uint8_t           has_ple;
    QmxExtPleConfig   ple_cfg;
    uint8_t           has_rope_profiles;
    uint8_t           num_rope_profiles;
    QmxExtRopeProfile rope_profiles[QMX_MAX_ROPE_PROFILES];
    uint8_t           has_layer_desc;
    uint64_t          layer_desc_off64;
    uint8_t           has_recipe_table;
    uint8_t           num_recipes;
    QmxExtRecipeEntry recipe_entries[QMX_MAX_RECIPES];
    uint32_t          max_head_dim;
    uint32_t          max_rotary_dim;
    uint32_t          max_kv_dim;
    size_t            kv_cache_bytes;
    uint64_t  payload_offset_64;
    uint64_t  payload_size_64;
    uint32_t  orig_max_seq_len;
    uint32_t  head_dim;
    uint32_t  rotary_dim;
    uint32_t  q_dim;
    uint32_t  kv_dim;
    uint32_t  att_buf_dim;
    uint32_t  kv_slot_d;
    uint32_t  max_dim;
    uint32_t  sliding_window;
    uint8_t   swa_pattern;
    float     emb_scale;
    float     logit_softcap;
    float     attn_softcap;
    size_t    recipe_bytes;
    size_t    recipe_map_bytes;
    size_t    quant_cols_bytes;
    uint32_t  max_tensor_cols;
    uint32_t  max_tiles_c;
    size_t    pad_act_cols;
    size_t    kv_entries;
    size_t    kv_scale_entries;
    uint64_t  critical_bytes64;
    uint64_t  all_scales_bytes64;
    uint32_t  max_matrix_tiles;
    int       need_xq16;
    int       need_xq_eo;
    size_t    base_arena_bytes;
    uint32_t  stream_tile_cap;
    uint32_t  emb_cache_cap;
    int       pin_all_scales_in_arena;
    int       use_double_buf;
    int       use_parallel_io;
    size_t    stream_extra_bytes;
} QmxLayoutPlan;

static int qmx_plan_needs_xq16(QmxBackend requested, size_t max_ram_bytes, int is_external_arena) {
#if defined(QMX_NO_SIMD)
    (void)requested;
    (void)max_ram_bytes;
    (void)is_external_arena;
    return 0;
#else
    if (is_external_arena || (max_ram_bytes > 0u && max_ram_bytes <= 262144u)) {
        QmxBackend b = (requested == QMX_BACKEND_AUTO) ? qmx_detect_backend() : requested;
        return qmx_backend_needs_xq16(b);
    }
    return 1;
#endif
}

static int qmx_plan_needs_xq_eo(QmxBackend requested, size_t max_ram_bytes, int is_external_arena) {
#if defined(QMX_NO_SIMD) || (!defined(QMX_ENABLE_BACKEND_AVX2) && !defined(QMX_ENABLE_BACKEND_X86_EXT))
    (void)requested;
    (void)max_ram_bytes;
    (void)is_external_arena;
    return 0;
#else
    if (is_external_arena || (max_ram_bytes > 0u && max_ram_bytes <= 262144u)) {
        QmxBackend b = (requested == QMX_BACKEND_AUTO) ? qmx_detect_backend() : requested;
        return qmx_backend_needs_xq_eo(b);
    }
    return 1;
#endif
}

static int qmx_range_valid64(uint64_t off, uint64_t len, uint64_t limit) {
    return (off <= limit) && (len <= limit - off);
}

static int qmx_add_aligned_u64(uint64_t *acc, uint64_t bytes, uint64_t align) {
    uint64_t aligned = 0u;
    if (qmx_align_up64_checked(bytes, align, &aligned) != 0) return -1;
    return qmx_checked_add_u64(*acc, aligned, acc);
}

static int qmx_align_up_sz_checked(size_t n, size_t align, size_t *out) {
    uint64_t a64 = 0u;
    if (qmx_align_up64_checked((uint64_t)n, (uint64_t)align, &a64) != 0 ||
        a64 > (uint64_t)(~(size_t)0u)) {
        return -1;
    }
    *out = (size_t)a64;
    return 0;
}

static int qmx_src_read(const QmxSource *src, uint64_t rel_off, void *dst, size_t len) {
    if (!qmx_range_valid64(rel_off, (uint64_t)len, src->total_slice)) return -1;
    if (len == 0u) return 0;
    if (src->mem != NULL) {
        memcpy(dst, src->mem + (size_t)rel_off, len);
        return 0;
    }
    if (!src->reader.read) return -1;
    return src->reader.read(src->reader.ctx, rel_off, dst, len);
}

static int qmx_valid_quant_type(uint8_t qt) {
    return (qt >= QMX_QUANT_BINARY_1BIT && qt <= QMX_QUANT_Q8_ROW32);
}

static int qmx_normalize_kv_type(int kv_mode) {
    if (kv_mode == (int)QMX_KV_FP16) return (int)QMX_KV_FP16;
    return kv_mode ? (int)QMX_KV_Q8 : (int)QMX_KV_FP32;
}

static uint32_t qmx_slot_capacity(const QmxModel *model, uint16_t slot) {
    const QmxHeader *h = &model->header;
    uint32_t eff_kv = (model->max_kv_dim > model->kv_dim) ? model->max_kv_dim : model->kv_dim;
    uint32_t kv_cap = (eff_kv > h->hidden_dim) ? eff_kv : h->hidden_dim;
    switch (slot) {
        case QMX_BUF_X:
        case QMX_BUF_XB2:
            return h->hidden_dim;
        case QMX_BUF_XB:
        case QMX_BUF_Q:
            return model->att_buf_dim;
        case QMX_BUF_K:
        case QMX_BUF_V:
            return kv_cap;
        case QMX_BUF_HB_GATE:
        case QMX_BUF_HB_UP:
            return h->intermediate_dim;
        default:
            return 0u;
    }
}

#include "../include/qmx_plugin.h"

QmxLoadParams qmx_load_params_default(void) {
    QmxLoadParams p;
    memset(&p, 0, sizeof(p));
    p.backend = QMX_BACKEND_AUTO;
    p.kv_type = QMX_KV_FP32;
    return p;
}

const QmxTensor *qmx_find_tensor(const QmxModel *model, uint16_t layer_idx, uint16_t tensor_id) {
    if (!model || !model->tensors || tensor_id == QMX_TID_NONE) return NULL;
    uint32_t count = model->header.tensor_count;
    for (uint32_t i = 0; i < count; i++) {
        if (model->tensors[i].layer_idx == layer_idx && model->tensors[i].tensor_id == tensor_id) {
            return &model->tensors[i];
        }
    }
    return NULL;
}

static int pin_tensor_scales_from_reader(const QmxReader *r, uint64_t pay_base,
                                         uint8_t *pool_base, QmxTensor *t,
                                         size_t *pool_off, size_t pool_cap) {
    if (t->quant_type == QMX_QUANT_FP32 || t->scales != NULL) return 0;
    if (!r || !r->read) return -1;
    uint64_t s_bytes64 = qmx_matrix_scales_bytes_ex(t->rows, t->cols, t->quant_type);
    if (s_bytes64 > (uint64_t)pool_cap) return -1;
    size_t s_bytes = (size_t)s_bytes64;
    size_t off = 0u;
    if (qmx_align_up_sz_checked(*pool_off, QMX_CACHE_ALIGN, &off) != 0 ||
        !qmx_range_valid64((uint64_t)off, (uint64_t)s_bytes, (uint64_t)pool_cap)) return -1;

    float *s_dst = (float *)(pool_base + off);
    if (r->read(r->ctx, pay_base + t->scales_offset, s_dst, s_bytes) != 0) {
        return -1;
    }
    t->scales = s_dst;
    *pool_off = off + s_bytes;
    return 0;
}

static int pin_tensor_from_reader(QmxModel *model, const QmxReader *r, uint64_t pay_base,
                                  uint8_t *pool_base, QmxTensor *t,
                                  size_t *pool_off, size_t pool_cap) {
    if (!r || !r->read) return -1;
    if (t->data_size > (uint64_t)pool_cap) return -1;
    size_t d_bytes = (size_t)t->data_size;

    if (t->quant_type == QMX_QUANT_FP32) {
        size_t off = 0u;
        if (qmx_align_up_sz_checked(*pool_off, QMX_CACHE_ALIGN, &off) != 0 ||
            !qmx_range_valid64((uint64_t)off, (uint64_t)d_bytes, (uint64_t)pool_cap)) return -1;
        uint8_t *dst = pool_base + off;
        if (r->read(r->ctx, pay_base + t->data_offset, dst, d_bytes) != 0) {
            return -1;
        }
        t->data = dst;
        t->scales = NULL;
        *pool_off = off + d_bytes;
        model->pinned_tensors++;
        return 0;
    }

    if (t->scales == NULL) {
        uint64_t s_bytes64 = qmx_matrix_scales_bytes_ex(t->rows, t->cols, t->quant_type);
        if (s_bytes64 > (uint64_t)pool_cap) return -1;
        size_t s_bytes = (size_t)s_bytes64;
        size_t off1 = 0u, off2 = 0u;
        if (qmx_align_up_sz_checked(*pool_off, QMX_CACHE_ALIGN, &off1) != 0 ||
            !qmx_range_valid64((uint64_t)off1, (uint64_t)s_bytes, (uint64_t)pool_cap)) return -1;
        if (qmx_align_up_sz_checked(off1 + s_bytes, QMX_CACHE_ALIGN, &off2) != 0 ||
            !qmx_range_valid64((uint64_t)off2, (uint64_t)d_bytes, (uint64_t)pool_cap)) return -1;

        float   *s_dst = (float *)(pool_base + off1);
        uint8_t *d_dst = pool_base + off2;
        if (r->read(r->ctx, pay_base + t->scales_offset, s_dst, s_bytes) != 0 ||
            r->read(r->ctx, pay_base + t->data_offset, d_dst, d_bytes) != 0) {
            return -1;
        }
        t->scales = s_dst;
        t->data = d_dst;
        *pool_off = off2 + d_bytes;
        model->pinned_tensors++;
        return 0;
    }

    size_t off = 0u;
    if (qmx_align_up_sz_checked(*pool_off, QMX_CACHE_ALIGN, &off) != 0 ||
        !qmx_range_valid64((uint64_t)off, (uint64_t)d_bytes, (uint64_t)pool_cap)) return -1;
    uint8_t *d_dst = pool_base + off;
    if (r->read(r->ctx, pay_base + t->data_offset, d_dst, d_bytes) != 0) {
        return -1;
    }
    t->data = d_dst;
    *pool_off = off + d_bytes;
    model->pinned_tensors++;
    return 0;
}

static inline uint32_t model_layer_recipe_id(const QmxModel *model, uint32_t l) {
    return model->layer_cfg ? (uint32_t)model->layer_cfg[l].recipe_id : 0u;
}

static inline const QmxTensor **model_layer_tensor_row(QmxModel *model, uint32_t l) {
    if (model->layer_cfg) return model->recipe_tensors + model->layer_cfg[l].tensor_map_off;
    return model->recipe_tensors + (size_t)l * (size_t)model->recipes[0].count;
}

static uint32_t resolve_recipe_quant_cols(const QmxModel *model, const QmxInstruction *rec,
                                          uint32_t r_cnt, uint32_t ref_layer,
                                          uint32_t pc, uint16_t src_buf) {
    for (uint32_t look = pc + 1u; look < r_cnt; look++) {
        uint8_t op = rec[look].op;
        if (op == QMX_OP_MATMUL || op == QMX_OP_MATMUL_ADD) {
            const QmxTensor *w = qmx_find_tensor(model, (uint16_t)ref_layer, rec[look].tensor_id);
            if (w) return w->cols;
        }
    }
    if (src_buf == QMX_BUF_HB_GATE || src_buf == QMX_BUF_HB_UP) {
        return model->header.intermediate_dim;
    }
    if (src_buf == QMX_BUF_Q) {
        return model->layer_cfg ? model->layer_cfg[ref_layer].q_dim : model->q_dim;
    }
    return model->header.hidden_dim;
}

static int qmx_slot_dead_after_quant(const QmxInstruction *recipe, uint32_t count,
                                     uint32_t start_pc, uint16_t slot) {
    if (slot == QMX_BUF_X) return 0;
    for (uint32_t k = start_pc; k < count; k++) {
        uint8_t op = recipe[k].op;
        uint16_t sb = recipe[k].src_buf;
        uint16_t db = recipe[k].dst_buf;
        if (op == QMX_OP_NOP) continue;
        if (op == QMX_OP_MATMUL) {
            if (db == slot) return 1;
            continue;
        }
        if (op == QMX_OP_MATMUL_ADD) {
            if (db == slot) return 0;
            continue;
        }
        if (op == QMX_OP_ATTN) {
            if (sb == slot || slot == QMX_BUF_K || slot == QMX_BUF_V) return 0;
            if (db == slot) return 1;
            continue;
        }
        if (op == QMX_OP_ROPE || op == QMX_OP_QK_NORM || op == QMX_OP_ADD_BIAS ||
            op == QMX_OP_RESIDUAL_ADD || op == QMX_OP_SWIGLU || op == QMX_OP_GEGLU || op == QMX_OP_RELU2) {
            if (sb == slot || db == slot) return 0;
            continue;
        }
        if (sb == slot) return 0;
        if (db == slot) return 1;
    }
    return 1;
}

static int validate_and_bind_recipe(QmxModel *model, uint32_t max_tensor_cols) {
    const QmxHeader *h = &model->header;
    uint32_t dim = h->hidden_dim;
    uint32_t inter_dim = h->intermediate_dim;
    uint32_t head_size = model->head_dim;

    model->tok_emb_tensor        = qmx_find_tensor(model, 0xFFFFu, QMX_TID_TOKEN_EMB);
    model->rms_final_tensor      = qmx_find_tensor(model, 0xFFFFu, QMX_TID_RMS_FINAL);
    model->rms_final_bias_tensor = qmx_find_tensor(model, 0xFFFFu, QMX_TID_RMS_FINAL_BIAS);
    model->cls_tensor            = qmx_find_tensor(model, 0xFFFFu, QMX_TID_LM_HEAD);
    if (!model->cls_tensor) {
        model->cls_tensor = model->tok_emb_tensor;
    }

    if (model->has_ple) {
        uint32_t ple_dim   = model->ple_cfg.ple_dim;
        uint32_t ple_total = h->num_layers * ple_dim;
        model->ple_emb_tensor       = qmx_find_tensor(model, 0xFFFFu, QMX_TID_PLE_EMB);
        model->ple_proj_tensor      = qmx_find_tensor(model, 0xFFFFu, QMX_TID_PLE_PROJ);
        model->ple_proj_norm_tensor = qmx_find_tensor(model, 0xFFFFu, QMX_TID_PLE_PROJ_NORM);
        if (!model->ple_emb_tensor || !model->ple_proj_tensor || !model->ple_proj_norm_tensor ||
            model->ple_emb_tensor->quant_type == QMX_QUANT_FP32 ||
            model->ple_emb_tensor->rows < model->ple_cfg.ple_vocab_size ||
            model->ple_emb_tensor->cols != ple_total ||
            model->ple_proj_tensor->quant_type == QMX_QUANT_FP32 ||
            model->ple_proj_tensor->rows != ple_total ||
            model->ple_proj_tensor->cols != dim ||
            model->ple_proj_norm_tensor->quant_type != QMX_QUANT_FP32 ||
            model->ple_proj_norm_tensor->pin_priority != QMX_PIN_CRITICAL ||
            model->ple_proj_norm_tensor->cols != ple_dim) {
            return -1;
        }
    }
    if (model->layer_cfg) {
        for (uint32_t l = 0u; l < h->num_layers; l++) {
            const QmxTensor *fg = qmx_find_tensor(model, (uint16_t)l, QMX_TID_FFN_GATE);
            if (!fg) fg = qmx_find_tensor(model, (uint16_t)l, QMX_TID_FFN_UP);
            model->layer_cfg[l].inter_dim = (fg && fg->rows > 0u && fg->rows <= inter_dim) ? fg->rows : inter_dim;
        }
    }
    if (model->tok_emb_tensor) {
        if (model->tok_emb_tensor->quant_type == QMX_QUANT_FP32 ||
            model->tok_emb_tensor->rows < h->vocab_size || model->tok_emb_tensor->cols != dim) {
            return -1;
        }
    }
    if (model->rms_final_tensor) {
        if (model->rms_final_tensor->quant_type != QMX_QUANT_FP32 || model->rms_final_tensor->cols != dim) {
            return -1;
        }
    }
    if (model->rms_final_bias_tensor) {
        if (model->rms_final_bias_tensor->quant_type != QMX_QUANT_FP32 || model->rms_final_bias_tensor->cols != dim) {
            return -1;
        }
    }
    if (model->cls_tensor) {
        if (model->cls_tensor->quant_type == QMX_QUANT_FP32 ||
            model->cls_tensor->rows < h->vocab_size || model->cls_tensor->cols != dim) {
            return -1;
        }
    }

    if (model->recipe_fuse) {
        memset(model->recipe_fuse, QMX_FUSE_NONE, (size_t)h->recipe_count);
    }
    model->qkv_fuse_valid = 0u;

    uint32_t n_rec = model->num_recipes ? (uint32_t)model->num_recipes : 1u;
    for (uint32_t r = 0u; r < n_rec; r++) {
        QmxRecipeMeta *rm = &model->recipes[r];
        uint32_t r_start  = (uint32_t)rm->start;
        uint32_t r_cnt    = (uint32_t)rm->count;
        const QmxInstruction *rec = model->recipe + r_start;
        uint32_t *qcols_arr = model->recipe_quant_cols + r_start;
        uint8_t  *fuse_arr  = model->recipe_fuse ? (model->recipe_fuse + r_start) : NULL;

        uint32_t ref_layer = 0u;
        int has_users = 0;
        for (uint32_t l = 0u; l < h->num_layers; l++) {
            if (model_layer_recipe_id(model, l) == r) {
                ref_layer = l;
                has_users = 1;
                break;
            }
        }

        for (uint32_t pc = 0u; pc < r_cnt; pc++) {
            const QmxInstruction *inst = &rec[pc];
            uint32_t src_cap = qmx_slot_capacity(model, inst->src_buf);
            uint32_t dst_cap = qmx_slot_capacity(model, inst->dst_buf);
            if (inst->op != QMX_OP_NOP && (src_cap == 0u || dst_cap == 0u)) {
                return -1;
            }

            uint32_t qcols = resolve_recipe_quant_cols(model, rec, r_cnt, ref_layer, pc, inst->src_buf);
            if (inst->op == QMX_OP_QUANT_ACT && (qcols > src_cap || qcols > max_tensor_cols)) {
                return -1;
            }
            qcols_arr[pc] = qcols;

            switch (inst->op) {
                case QMX_OP_ROPE:
                    if (model->att_buf_dim > src_cap) return -1;
                    if ((inst->flags & QMX_ROPE_FLAG_Q_ONLY) == 0u && model->max_kv_dim > dst_cap) return -1;
                    break;
                case QMX_OP_ATTN:
                    if (model->att_buf_dim > src_cap || model->att_buf_dim > dst_cap) return -1;
                    break;
                case QMX_OP_SWIGLU:
                case QMX_OP_GEGLU:
                case QMX_OP_RELU2:
                case QMX_OP_SILU:
                    if (inter_dim > src_cap || inter_dim > dst_cap) return -1;
                    break;
                case QMX_OP_RESIDUAL_ADD:
                    if (dim > src_cap || dim > dst_cap) return -1;
                    break;
                case QMX_OP_MOE_FFN:
                    if (!model->has_moe || !model->layer_moe) return -1;
                    if (dim > src_cap || dim > dst_cap) return -1;
                    if (inst->src_buf == inst->dst_buf ||
                        inst->src_buf == QMX_BUF_Q || inst->dst_buf == QMX_BUF_Q ||
                        inst->src_buf == QMX_BUF_HB_GATE || inst->dst_buf == QMX_BUF_HB_GATE ||
                        inst->src_buf == QMX_BUF_HB_UP || inst->dst_buf == QMX_BUF_HB_UP) {
                        return -1;
                    }
                    if (model->moe_cfg.expert_inter_dim > inter_dim ||
                        model->moe_cfg.shared_inter_dim > inter_dim) {
                        return -1;
                    }
                    break;
                case QMX_OP_PLE_MIX:
                    if (!model->has_ple || !model->layer_ple) return -1;
                    if (dim > src_cap || dim > dst_cap || model->ple_cfg.ple_dim > inter_dim) return -1;
                    if (inst->src_buf == QMX_BUF_XB || inst->src_buf == QMX_BUF_XB2 || inst->src_buf == QMX_BUF_HB_GATE ||
                        inst->dst_buf == QMX_BUF_XB || inst->dst_buf == QMX_BUF_XB2 || inst->dst_buf == QMX_BUF_HB_GATE) {
                        return -1;
                    }
                    break;
                default:
                    break;
            }

            for (uint32_t l = 0u; l < h->num_layers; l++) {
                if (model_layer_recipe_id(model, l) != r) continue;
                const QmxTensor *w = (inst->tensor_id != QMX_TID_NONE)
                                   ? qmx_find_tensor(model, (uint16_t)l, inst->tensor_id)
                                   : NULL;
                model_layer_tensor_row(model, l)[pc] = w;

                if (inst->op == QMX_OP_RMSNORM || inst->op == QMX_OP_LAYERNORM || inst->op == QMX_OP_SCALE_MUL) {
                    if (!w || w->quant_type != QMX_QUANT_FP32 || w->cols > src_cap || w->cols > dst_cap) {
                        return -1;
                    }
                } else if (inst->op == QMX_OP_QK_NORM) {
                    uint32_t l_head = model->layer_cfg ? (uint32_t)model->layer_cfg[l].head_dim : head_size;
                    uint32_t l_vdim = (inst->dst_buf == QMX_BUF_K || inst->dst_buf == QMX_BUF_V)
                                    ? (model->layer_cfg ? model->layer_cfg[l].kv_dim : model->kv_dim)
                                    : (model->layer_cfg ? model->layer_cfg[l].q_dim  : model->q_dim);
                    if (l_vdim > src_cap || l_vdim > dst_cap) return -1;
                    if (w != NULL) {
                        if (w->quant_type != QMX_QUANT_FP32 || (w->cols != l_head && w->cols != l_vdim)) {
                            return -1;
                        }
                    } else if (inst->tensor_id != QMX_TID_NONE) {
                        return -1;
                    }
                } else if (inst->op == QMX_OP_SUBNORM) {
                    if (w != NULL) {
                        if (w->quant_type != QMX_QUANT_FP32 || w->cols > src_cap || w->cols > dst_cap) {
                            return -1;
                        }
                    } else {
                        uint32_t sz = (inst->src_buf == QMX_BUF_HB_GATE || inst->src_buf == QMX_BUF_HB_UP) ? inter_dim : dim;
                        if (sz > src_cap || sz > dst_cap) return -1;
                    }
                } else if (inst->op == QMX_OP_QUANT_ACT) {
                    uint32_t lq = resolve_recipe_quant_cols(model, rec, r_cnt, l, pc, inst->src_buf);
                    if (lq > src_cap || lq > max_tensor_cols) return -1;
                } else if (inst->op == QMX_OP_MATMUL || inst->op == QMX_OP_MATMUL_ADD) {
                    if (!w || w->quant_type == QMX_QUANT_FP32 || w->rows > dst_cap || w->cols > max_tensor_cols) {
                        return -1;
                    }
                } else if (inst->op == QMX_OP_ADD_BIAS) {
                    if (!w || w->quant_type != QMX_QUANT_FP32 || w->cols > dst_cap) {
                        return -1;
                    }
                } else if (inst->op == QMX_OP_PLE_MIX) {
                    QmxLayerPle *lp = &model->layer_ple[l];
                    uint32_t pdim = model->ple_cfg.ple_dim;
                    lp->inp_gate  = qmx_find_tensor(model, (uint16_t)l, QMX_TID_PLE_INP_GATE);
                    lp->proj_out  = qmx_find_tensor(model, (uint16_t)l, QMX_TID_PLE_PROJ_OUT);
                    lp->post_norm = qmx_find_tensor(model, (uint16_t)l, QMX_TID_PLE_POST_NORM);
                    if (!lp->inp_gate || !lp->proj_out ||
                        lp->inp_gate->quant_type == QMX_QUANT_FP32 ||
                        lp->proj_out->quant_type == QMX_QUANT_FP32 ||
                        lp->inp_gate->rows != pdim || lp->inp_gate->cols != dim ||
                        lp->proj_out->rows != dim || lp->proj_out->cols != pdim) {
                        return -1;
                    }
                    if (lp->post_norm != NULL &&
                        (lp->post_norm->quant_type != QMX_QUANT_FP32 ||
                         lp->post_norm->pin_priority != QMX_PIN_CRITICAL ||
                         lp->post_norm->cols != dim)) {
                        return -1;
                    }
                } else if (inst->op == QMX_OP_MOE_FFN) {
                    QmxLayerMoE *lm = &model->layer_moe[l];
                    const QmxExtMoEConfig *mc = &model->moe_cfg;
                    if (l < (uint32_t)mc->first_moe_layer) {
                        lm->sh_gate = qmx_find_tensor(model, (uint16_t)l, QMX_TID_FFN_GATE);
                        lm->sh_up   = qmx_find_tensor(model, (uint16_t)l, QMX_TID_FFN_UP);
                        lm->sh_down = qmx_find_tensor(model, (uint16_t)l, QMX_TID_FFN_DOWN);
                        if (!lm->sh_gate || !lm->sh_up || !lm->sh_down ||
                            lm->sh_gate->quant_type == QMX_QUANT_FP32 ||
                            lm->sh_up->quant_type == QMX_QUANT_FP32 ||
                            lm->sh_down->quant_type == QMX_QUANT_FP32 ||
                            lm->sh_gate->cols != dim || lm->sh_up->cols != dim ||
                            lm->sh_gate->rows > inter_dim || lm->sh_up->rows != lm->sh_gate->rows ||
                            lm->sh_down->rows != dim || lm->sh_down->cols != lm->sh_gate->rows) {
                            return -1;
                        }
                    } else {
                        uint64_t exp_stride_inter64 = 0u;
                        uint64_t exp_stride_dim64   = 0u;
                        uint64_t need_gu_rows64     = 0u;
                        uint64_t need_dn_rows64     = 0u;
                        if (qmx_align_up64_checked((uint64_t)mc->expert_inter_dim, QMX_TILE_ROWS, &exp_stride_inter64) != 0 ||
                            qmx_align_up64_checked((uint64_t)dim, QMX_TILE_ROWS, &exp_stride_dim64) != 0 ||
                            qmx_checked_mul_u64((uint64_t)mc->num_experts, exp_stride_inter64, &need_gu_rows64) != 0 ||
                            qmx_checked_mul_u64((uint64_t)mc->num_experts, exp_stride_dim64, &need_dn_rows64) != 0 ||
                            exp_stride_inter64 > 0xFFFFFFFFULL || exp_stride_dim64 > 0xFFFFFFFFULL ||
                            need_gu_rows64 > 0xFFFFFFFFULL || need_dn_rows64 > 0xFFFFFFFFULL) {
                            return -1;
                        }
                        uint32_t need_gu_rows = (uint32_t)need_gu_rows64;
                        uint32_t need_dn_rows = (uint32_t)need_dn_rows64;

                        lm->router      = qmx_find_tensor(model, (uint16_t)l, QMX_TID_MOE_ROUTER);
                        lm->router_bias = qmx_find_tensor(model, (uint16_t)l, QMX_TID_MOE_ROUTER_BIAS);
                        lm->gate        = qmx_find_tensor(model, (uint16_t)l, QMX_TID_MOE_GATE);
                        lm->up          = qmx_find_tensor(model, (uint16_t)l, QMX_TID_MOE_UP);
                        lm->down        = qmx_find_tensor(model, (uint16_t)l, QMX_TID_MOE_DOWN);
                        lm->sh_gate     = qmx_find_tensor(model, (uint16_t)l, QMX_TID_MOE_SH_GATE);
                        lm->sh_up       = qmx_find_tensor(model, (uint16_t)l, QMX_TID_MOE_SH_UP);
                        lm->sh_down     = qmx_find_tensor(model, (uint16_t)l, QMX_TID_MOE_SH_DOWN);

                        if (!lm->router || lm->router->rows != (uint32_t)mc->num_experts || lm->router->cols != dim) {
                            return -1;
                        }
                        if (lm->router->quant_type == QMX_QUANT_FP32 && lm->router->pin_priority != QMX_PIN_CRITICAL) {
                            return -1;
                        }
                        if (lm->router_bias != NULL) {
                            if (lm->router_bias->quant_type != QMX_QUANT_FP32 ||
                                lm->router_bias->pin_priority != QMX_PIN_CRITICAL ||
                                lm->router_bias->cols != (uint32_t)mc->num_experts) {
                                return -1;
                            }
                        }
                        if (!lm->gate || !lm->up || !lm->down ||
                            lm->gate->quant_type == QMX_QUANT_FP32 ||
                            lm->up->quant_type == QMX_QUANT_FP32 ||
                            lm->down->quant_type == QMX_QUANT_FP32 ||
                            lm->gate->rows != need_gu_rows || lm->gate->cols != dim ||
                            lm->up->rows != need_gu_rows || lm->up->cols != dim ||
                            lm->down->rows != need_dn_rows || lm->down->cols != mc->expert_inter_dim) {
                            return -1;
                        }
                        int want_sh = ((mc->flags & QMX_MOE_FLAG_HAS_SHARED) != 0u) ||
                                      (lm->sh_gate != NULL || lm->sh_up != NULL || lm->sh_down != NULL);
                        if (want_sh) {
                            if (!lm->sh_gate || !lm->sh_up || !lm->sh_down ||
                                mc->shared_inter_dim == 0u ||
                                lm->sh_gate->quant_type == QMX_QUANT_FP32 ||
                                lm->sh_up->quant_type == QMX_QUANT_FP32 ||
                                lm->sh_down->quant_type == QMX_QUANT_FP32 ||
                                lm->sh_gate->rows != mc->shared_inter_dim || lm->sh_gate->cols != dim ||
                                lm->sh_up->rows != mc->shared_inter_dim || lm->sh_up->cols != dim ||
                                lm->sh_down->rows != dim || lm->sh_down->cols != mc->shared_inter_dim) {
                                return -1;
                            }
                        }
                    }
                }
            }
        }

        if (!has_users) continue;

        if (fuse_arr) {
            for (uint32_t pc = 0u; pc + 1u < r_cnt; pc++) {
                const QmxInstruction *a = &rec[pc];
                const QmxInstruction *b = &rec[pc + 1u];
                if (b->op != QMX_OP_QUANT_ACT || a->dst_buf != b->src_buf) continue;
                if (!qmx_slot_dead_after_quant(rec, r_cnt, pc + 2u, a->dst_buf)) continue;
                uint32_t qcols = qcols_arr[pc + 1u];
                if (a->op == QMX_OP_RMSNORM) {
                    int ok = 1;
                    for (uint32_t l = 0u; l < h->num_layers; l++) {
                        if (model_layer_recipe_id(model, l) != r) continue;
                        const QmxTensor *w = model_layer_tensor_row(model, l)[pc];
                        uint32_t lq = resolve_recipe_quant_cols(model, rec, r_cnt, l, pc + 1u, b->src_buf);
                        if (!w || w->cols != qcols || lq != qcols) { ok = 0; break; }
                    }
                    if (ok) {
                        fuse_arr[pc] = QMX_FUSE_RMSNORM_QUANT;
                        pc++;
                    }
                } else if (a->op == QMX_OP_SWIGLU && inter_dim == qcols) {
                    int ok = 1;
                    if (model->layer_cfg) {
                        for (uint32_t l = 0u; l < h->num_layers; l++) {
                            if (model_layer_recipe_id(model, l) == r && model->layer_cfg[l].inter_dim != inter_dim) {
                                ok = 0;
                                break;
                            }
                        }
                    }
                    if (ok) {
                        fuse_arr[pc] = QMX_FUSE_SWIGLU_QUANT;
                        pc++;
                    }
                }
            }

            for (uint32_t pc = 0u; pc + 3u < r_cnt; pc++) {
                const QmxInstruction *a = &rec[pc];
                const QmxInstruction *b = &rec[pc + 1u];
                const QmxInstruction *c = &rec[pc + 2u];
                const QmxInstruction *d = &rec[pc + 3u];
                if (a->op != QMX_OP_MATMUL || b->op != QMX_OP_MATMUL ||
                    c->op != QMX_OP_SWIGLU || d->op != QMX_OP_QUANT_ACT) {
                    continue;
                }
                if (a->src_buf != b->src_buf || a->dst_buf == b->dst_buf ||
                    a->dst_buf != c->src_buf || b->dst_buf != c->dst_buf ||
                    c->dst_buf != d->src_buf || qcols_arr[pc + 3u] != inter_dim) {
                    continue;
                }
                if (!qmx_slot_dead_after_quant(rec, r_cnt, pc + 4u, a->dst_buf) ||
                    !qmx_slot_dead_after_quant(rec, r_cnt, pc + 4u, b->dst_buf)) {
                    continue;
                }
                int ok = 1;
                for (uint32_t l = 0u; l < h->num_layers; l++) {
                    if (model_layer_recipe_id(model, l) != r) continue;
                    const QmxTensor *wg = model_layer_tensor_row(model, l)[pc];
                    const QmxTensor *wu = model_layer_tensor_row(model, l)[pc + 1u];
                    if (!wg || !wu || wg->rows != inter_dim || wu->rows != inter_dim || wg->cols != wu->cols) {
                        ok = 0;
                        break;
                    }
                }
                if (ok) {
                    fuse_arr[pc] = QMX_FUSE_FFN_GATE_UP_SWIGLU;
                }
            }
        }

        rm->qkv_fuse_valid = 0u;
        for (uint32_t pc = 0u; pc + 2u < r_cnt; pc++) {
            const QmxInstruction *m0 = &rec[pc];
            if (m0->op != QMX_OP_MATMUL || m0->dst_buf == m0->src_buf) continue;
            uint16_t sbuf = m0->src_buf;
            uint16_t d0 = m0->dst_buf;
            uint32_t k = pc + 1u;
            while (k < r_cnt &&
                   (rec[k].op == QMX_OP_ADD_BIAS || rec[k].op == QMX_OP_QK_NORM) &&
                   rec[k].src_buf == d0 && rec[k].dst_buf == d0) {
                k++;
            }
            if (k >= r_cnt || rec[k].op != QMX_OP_MATMUL ||
                rec[k].src_buf != sbuf || rec[k].dst_buf == sbuf ||
                rec[k].dst_buf == d0) {
                continue;
            }
            uint32_t m1_pc = k;
            uint16_t d1 = rec[k].dst_buf;
            k++;
            while (k < r_cnt &&
                   (rec[k].op == QMX_OP_ADD_BIAS || rec[k].op == QMX_OP_QK_NORM) &&
                   rec[k].src_buf == d1 && rec[k].dst_buf == d1) {
                k++;
            }
            if (k >= r_cnt || rec[k].op != QMX_OP_MATMUL ||
                rec[k].src_buf != sbuf || rec[k].dst_buf == sbuf ||
                rec[k].dst_buf == d0 || rec[k].dst_buf == d1) {
                continue;
            }
            uint32_t m2_pc = k;
            uint16_t d2 = rec[k].dst_buf;
            k++;
            while (k < r_cnt &&
                   (rec[k].op == QMX_OP_ADD_BIAS || rec[k].op == QMX_OP_QK_NORM) &&
                   rec[k].src_buf == d2 && rec[k].dst_buf == d2) {
                k++;
            }
            rm->qkv_fuse_valid = 1u;
            rm->qkv_fuse_start = (uint8_t)pc;
            rm->qkv_fuse_end   = (uint8_t)(k - 1u);
            rm->qkv_fuse_pc[0] = (uint8_t)pc;
            rm->qkv_fuse_pc[1] = (uint8_t)m1_pc;
            rm->qkv_fuse_pc[2] = (uint8_t)m2_pc;
            break;
        }
    }
    model->qkv_fuse_valid = model->recipes[0].qkv_fuse_valid;
    model->qkv_fuse_start = model->recipes[0].qkv_fuse_start;
    model->qkv_fuse_end   = model->recipes[0].qkv_fuse_end;
    model->qkv_fuse_pc[0] = model->recipes[0].qkv_fuse_pc[0];
    model->qkv_fuse_pc[1] = model->recipes[0].qkv_fuse_pc[1];
    model->qkv_fuse_pc[2] = model->recipes[0].qkv_fuse_pc[2];
    return 0;
}

static void init_rope_inv_freq_one(float *dst, uint32_t rot_dim, uint32_t freq_dim, float theta,
                                   uint8_t scale_type, float scale_factor,
                                   uint32_t orig_max_seq_len) {
    if (rot_dim < 2u) return;
    if (!(theta > 1.0f)) theta = 10000.0f;
    float log_theta = 9.210340371976184f;
    if (theta >= 490000.0f && theta <= 510000.0f) {
        log_theta = 13.122363377404328f;
    } else if (theta >= 900000.0f && theta <= 1100000.0f) {
        log_theta = 13.815510557964274f;
    } else if (theta != 10000.0f) {
        float x = theta;
        int e = 0;
        while (x >= 2.0f) { x *= 0.5f; e++; }
        while (x < 1.0f)  { x *= 2.0f; e--; }
        float y = (x - 1.0f) / (x + 1.0f);
        float y2 = y * y;
        float ln_x = 2.0f * y * (1.0f + y2 * (0.33333333f + y2 * (0.2f + y2 * 0.14285714f)));
        log_theta = (float)e * 0.6931471805599453f + ln_x;
    }

    for (uint32_t hd = 0, idx = 0; hd < rot_dim; hd += 2u, idx++) {
        float freq = qmx_expf(-(float)hd * (log_theta / (float)((freq_dim >= rot_dim) ? freq_dim : rot_dim)));
        if (freq > 0.0f) {
            if (scale_type == QMX_ROPE_SCALE_LINEAR && scale_factor > 0.0f) {
                freq /= scale_factor;
            } else if (scale_type == QMX_ROPE_SCALE_LLAMA3 && scale_factor > 0.0f) {
                float wavelen = 6.283185307179586f / freq;
                if (wavelen > 8192.0f) {
                    freq /= scale_factor;
                } else if (wavelen > 2048.0f) {
                    float smooth = (8192.0f / wavelen - 1.0f) * (1.0f / 3.0f);
                    freq = (1.0f - smooth) * (freq / scale_factor) + smooth * freq;
                }
            } else if (scale_type == QMX_ROPE_SCALE_YARN && scale_factor > 1.0f) {
                float orig_ctx = (orig_max_seq_len > 0u)
                               ? ((float)orig_max_seq_len / scale_factor)
                               : 2048.0f;
                if (orig_ctx < 256.0f) orig_ctx = 256.0f;
                float wavelen = 6.283185307179586f / freq;
                float low_wl  = orig_ctx * (1.0f / 32.0f);
                float high_wl = orig_ctx;
                if (wavelen > high_wl) {
                    freq /= scale_factor;
                } else if (wavelen > low_wl) {
                    float smooth = (orig_ctx / wavelen - 1.0f) * (1.0f / 31.0f);
                    if (smooth < 0.0f) smooth = 0.0f;
                    if (smooth > 1.0f) smooth = 1.0f;
                    freq = (1.0f - smooth) * (freq / scale_factor) + smooth * freq;
                }
            }
        }
        dst[idx] = freq;
    }
}

static void init_rope_inv_freq(QmxModel *model) {
    const QmxHeader *h = &model->header;
    QmxRunState *s = &model->state;
    uint32_t dim = h->hidden_dim;
    uint32_t stride = model->max_rotary_dim / 2u;

    if (model->has_rope_profiles && model->num_rope_profiles > 0u) {
        for (uint32_t p = 0u; p < (uint32_t)model->num_rope_profiles; p++) {
            const QmxExtRopeProfile *rp = &model->rope_profiles[p];
            uint32_t rot  = (rp->rotary_dim > 0u) ? (uint32_t)rp->rotary_dim : model->rotary_dim;
            uint32_t fdim = (rp->freq_dim > 0u) ? (uint32_t)rp->freq_dim : rot;
            float sf = (rp->scale_factor > 0.0f) ? rp->scale_factor : 1.0f;
            init_rope_inv_freq_one(s->rope_inv_freq + (size_t)p * stride, rot, fdim,
                                   rp->theta, rp->scale_type, sf, model->orig_max_seq_len);
        }
        return;
    }

    uint8_t scale_type = (h->version >= QMX_VERSION_1_1) ? h->rope_scale_type : QMX_ROPE_SCALE_NONE;
    if (scale_type == QMX_ROPE_SCALE_NONE && (h->flags & QMX_FLAG_LLAMA3_ROPE_SCALE) != 0) {
        scale_type = QMX_ROPE_SCALE_LLAMA3;
    }
    float scale_factor = (h->version >= QMX_VERSION_1_1 && h->rope_scale_factor > 0.0f)
                       ? h->rope_scale_factor
                       : ((dim <= 3072u) ? 32.0f : 8.0f);
    init_rope_inv_freq_one(s->rope_inv_freq, model->rotary_dim, model->rotary_dim, h->rope_theta,
                           scale_type, scale_factor, model->orig_max_seq_len);
}

static int qmx_parse_ext_tlv(const QmxSource *src, uint64_t ext_off64, uint64_t ext_sz64, QmxLayoutPlan *plan) {
    uint64_t pos = 0u;
    uint32_t chunk_guard = 0u;
    while (pos + (uint64_t)sizeof(QmxExtChunk) <= ext_sz64) {
        if (++chunk_guard > 256u) return -1;
        QmxExtChunk ch;
        if (qmx_src_read(src, ext_off64 + pos, &ch, sizeof(ch)) != 0) return -1;
        if (ch.tag == (uint16_t)QMX_TAG_END) {
            if (ch.flags != 0u || ch.size != 0u) return -1;
            break;
        }
        pos += (uint64_t)sizeof(QmxExtChunk);
        if ((uint64_t)ch.size > ext_sz64 - pos) return -1;
        uint64_t val_off = ext_off64 + pos;
        int handled = 0;

        if (ch.tag == (uint16_t)QMX_TAG_MODEL_META) {
            if (ch.size < (uint32_t)sizeof(QmxExtModelMeta)) return -1;
            if (qmx_src_read(src, val_off, &plan->model_meta, sizeof(QmxExtModelMeta)) != 0) return -1;
            plan->model_meta.arch_name[sizeof(plan->model_meta.arch_name) - 1u] = '\0';
            plan->model_meta.packer_ver[sizeof(plan->model_meta.packer_ver) - 1u] = '\0';
            plan->has_model_meta = 1u;
            handled = 1;
        } else if (ch.tag == (uint16_t)QMX_TAG_MOE_CONFIG) {
            if (ch.size < (uint32_t)sizeof(QmxExtMoEConfig)) return -1;
            QmxExtMoEConfig mc;
            if (qmx_src_read(src, val_off, &mc, sizeof(mc)) != 0) return -1;
            if (mc.num_experts < 2u || mc.num_experts > QMX_MAX_MOE_EXPERTS ||
                mc.top_k < 1u || mc.top_k > mc.num_experts || mc.top_k > QMX_MAX_MOE_TOPK ||
                mc.expert_inter_dim == 0u || mc.expert_inter_dim > plan->header.intermediate_dim ||
                mc.shared_inter_dim > plan->header.intermediate_dim ||
                mc.first_moe_layer >= plan->header.num_layers ||
                mc.act_type > QMX_MOE_ACT_RELU2) {
                return -1;
            }
            if (!(mc.route_scale > 0.0f && mc.route_scale < 1e6f)) {
                mc.route_scale = 1.0f;
            }
            plan->moe_cfg = mc;
            plan->has_moe = 1u;
            handled = 1;
        } else if (ch.tag == (uint16_t)QMX_TAG_ROPE_PROFILES) {
            if (ch.size < (uint32_t)sizeof(QmxExtRopeProfile) ||
                (ch.size % (uint32_t)sizeof(QmxExtRopeProfile)) != 0u) {
                return -1;
            }
            uint32_t cnt = ch.size / (uint32_t)sizeof(QmxExtRopeProfile);
            if (cnt == 0u || cnt > QMX_MAX_ROPE_PROFILES) return -1;
            for (uint32_t i = 0u; i < cnt; i++) {
                QmxExtRopeProfile rp;
                if (qmx_src_read(src, val_off + (uint64_t)i * sizeof(rp), &rp, sizeof(rp)) != 0) return -1;
                if (rp.freq_dim > 0u && (rp.freq_dim > 512u || (rp.freq_dim % 2u) != 0u)) return -1;
                if (!(rp.theta > 1.0f && rp.theta < 1e12f) ||
                    rp.scale_type > QMX_ROPE_SCALE_YARN ||
                    (rp.rotary_dim > 0u && (rp.rotary_dim > 512u || (rp.rotary_dim % 2u) != 0u))) {
                    return -1;
                }
                plan->rope_profiles[i] = rp;
            }
            plan->num_rope_profiles = (uint8_t)cnt;
            plan->has_rope_profiles = 1u;
            handled = 1;
        } else if (ch.tag == (uint16_t)QMX_TAG_LAYER_DESC) {
            uint64_t need_ld = (uint64_t)plan->header.num_layers * (uint64_t)sizeof(QmxExtLayerDesc);
            if ((uint64_t)ch.size != need_ld) return -1;
            plan->layer_desc_off64 = val_off;
            plan->has_layer_desc   = 1u;
            handled = 1;
        } else if (ch.tag == (uint16_t)QMX_TAG_RECIPE_TABLE) {
            if (ch.size < (uint32_t)sizeof(QmxExtRecipeEntry) ||
                (ch.size % (uint32_t)sizeof(QmxExtRecipeEntry)) != 0u) {
                return -1;
            }
            uint32_t cnt = ch.size / (uint32_t)sizeof(QmxExtRecipeEntry);
            if (cnt == 0u || cnt > QMX_MAX_RECIPES) return -1;
            for (uint32_t i = 0u; i < cnt; i++) {
                QmxExtRecipeEntry re;
                if (qmx_src_read(src, val_off + (uint64_t)i * sizeof(re), &re, sizeof(re)) != 0) return -1;
                if (re.reserved != 0u || re.count == 0u || re.count > 128u ||
                    (uint32_t)re.start + (uint32_t)re.count > plan->header.recipe_count) {
                    return -1;
                }
                plan->recipe_entries[i] = re;
            }
            plan->num_recipes      = (uint8_t)cnt;
            plan->has_recipe_table = 1u;
            handled = 1;
        } else if (ch.tag == (uint16_t)QMX_TAG_PLE_CONFIG) {
            if (ch.size < (uint32_t)sizeof(QmxExtPleConfig)) return -1;
            QmxExtPleConfig pc;
            if (qmx_src_read(src, val_off, &pc, sizeof(pc)) != 0) return -1;
            if (pc.ple_dim == 0u || pc.ple_dim > 2048u || pc.ple_dim > plan->header.intermediate_dim ||
                pc.ple_vocab_size == 0u || pc.ple_vocab_size > plan->header.vocab_size ||
                !(pc.tok_scale > 0.0f && pc.tok_scale < 1e4f) ||
                !(pc.proj_scale > 0.0f && pc.proj_scale < 1e4f) ||
                !(pc.mix_scale > 0.0f && pc.mix_scale < 1e4f)) {
                return -1;
            }
            plan->ple_cfg = pc;
            plan->has_ple = 1u;
            handled = 1;
        }

        if (!handled && (ch.flags & QMX_EXT_FLAG_CRITICAL) != 0u) {
            return -1;
        }
        if ((ch.flags & QMX_EXT_FLAG_CRITICAL) != 0u) {
            plan->has_critical_ext = 1u;
        }

        uint64_t padded_sz = 0u;
        if (qmx_align_up64_checked((uint64_t)ch.size, 8u, &padded_sz) != 0 ||
            padded_sz > ext_sz64 - pos) {
            return -1;
        }
        pos += padded_sz;
    }
    return 0;
}

static int qmx_plan_base(const QmxSource *src, uint32_t override_max_seq, int kv_type, int need_xq16, int need_xq_eo, QmxLayoutPlan *plan) {
    memset(plan, 0, sizeof(*plan));
    if (qmx_src_read(src, 0u, &plan->header, sizeof(QmxHeader)) != 0) {
        return -1;
    }

    QmxHeader *h = &plan->header;
    if (h->magic != QMX_MAGIC ||
        (h->version != QMX_VERSION_1_0 && h->version != QMX_VERSION_1_1 && h->version != QMX_VERSION_1_2)) {
        return -1;
    }

    if (h->header_crc32 != 0u) {
        QmxHeader tmp_hdr = *h;
        tmp_hdr.header_crc32 = 0u;
        if (qmx_crc32(&tmp_hdr, sizeof(QmxHeader)) != h->header_crc32) {
            return -1;
        }
    }

    int is_v11 = (h->version >= QMX_VERSION_1_1);
    int is_v12 = (h->version >= QMX_VERSION_1_2);
    plan->is_v11 = is_v11;
    plan->is_v12 = is_v12;
    uint64_t payload_off64 = is_v11
                           ? (((uint64_t)h->payload_offset_hi << 32u) | (uint64_t)h->payload_offset)
                           : (uint64_t)h->payload_offset;
    uint64_t payload_sz64  = is_v11
                           ? (((uint64_t)h->payload_size_hi << 32u) | (uint64_t)h->payload_size)
                           : (uint64_t)h->payload_size;
    plan->payload_offset_64 = payload_off64;
    plan->payload_size_64   = payload_sz64;

    if (h->hidden_dim == 0u || h->hidden_dim > QMX_MAX_DIM ||
        h->intermediate_dim == 0u || h->intermediate_dim > QMX_MAX_INTER_DIM ||
        h->num_layers == 0u || h->num_layers > 128u ||
        h->num_heads == 0u || h->num_kv_heads == 0u || (h->num_heads % h->num_kv_heads) != 0u ||
        h->vocab_size == 0u || h->vocab_size > 512000u ||
        h->max_seq_len == 0u || h->max_seq_len > 131072u ||
        h->recipe_count == 0u || h->recipe_count > (is_v12 ? 512u : 128u) ||
        h->tensor_count == 0u || h->tensor_count > 8192u) {
        return -1;
    }

    uint32_t head_dim = (is_v11 && h->head_dim > 0u) ? (uint32_t)h->head_dim : (h->hidden_dim / h->num_heads);
    if ((!is_v11 || h->head_dim == 0u) && (h->hidden_dim % h->num_heads) != 0u) {
        return -1;
    }
    if (head_dim == 0u || head_dim > 512u || (head_dim % 2u) != 0u) {
        return -1;
    }

    uint32_t rotary_dim = (is_v11 && h->rotary_dim > 0u) ? (uint32_t)h->rotary_dim : head_dim;
    if (rotary_dim == 0u || rotary_dim > head_dim || (rotary_dim % 2u) != 0u) {
        return -1;
    }

    uint32_t q_dim  = (uint32_t)h->num_heads * head_dim;
    uint32_t kv_dim = (uint32_t)h->num_kv_heads * head_dim;
    if (q_dim == 0u || q_dim > 16384u || kv_dim == 0u || kv_dim > 16384u) {
        return -1;
    }

    plan->head_dim       = head_dim;
    plan->rotary_dim     = rotary_dim;
    plan->q_dim          = q_dim;
    plan->kv_dim         = kv_dim;
    plan->att_buf_dim    = (q_dim > h->hidden_dim) ? q_dim : h->hidden_dim;
    plan->sliding_window = is_v11 ? (uint32_t)h->sliding_window : 0u;
    plan->swa_pattern    = is_v11 ? h->swa_pattern : 0u;
    plan->emb_scale      = (is_v11 && h->emb_scale > 0.0f) ? h->emb_scale : 1.0f;
    plan->logit_softcap  = (h->flags & QMX_FLAG_LOGIT_SOFTCAP)
                         ? ((is_v11 && h->logit_softcap > 0.0f) ? h->logit_softcap : 30.0f)
                         : 0.0f;
    plan->attn_softcap   = (h->flags & QMX_FLAG_ATTN_SOFTCAP)
                         ? ((is_v11 && h->attn_softcap > 0.0f) ? h->attn_softcap : 50.0f)
                         : 0.0f;

    size_t recipe_bytes = (size_t)h->recipe_count * sizeof(QmxInstruction);
    size_t tdir_bytes   = (size_t)h->tensor_count * sizeof(QmxTensorDesc);
    if (!qmx_range_valid64((uint64_t)h->recipe_offset, (uint64_t)recipe_bytes, src->total_slice) ||
        !qmx_range_valid64((uint64_t)h->tensor_dir_offset, (uint64_t)tdir_bytes, src->total_slice) ||
        !qmx_range_valid64(payload_off64, payload_sz64, src->total_slice)) {
        return -1;
    }
    if ((payload_off64 & 3u) != 0u || (src->mem != NULL && (((uintptr_t)src->mem) & 3u) != 0u)) {
        return -1;
    }
    uint64_t tok_off64 = is_v11
                       ? (((uint64_t)h->tokenizer_offset_hi << 32u) | (uint64_t)h->tokenizer_offset)
                       : (uint64_t)h->tokenizer_offset;
    if (h->tokenizer_size > 0u &&
        !qmx_range_valid64(tok_off64, (uint64_t)h->tokenizer_size, src->total_slice)) {
        return -1;
    }
    if (is_v12) {
        if (h->ext_flags != 0u) return -1;
        if (h->ext_blocks > 0u) {
            uint64_t ext_off64 = (uint64_t)h->ext_offset;
            uint64_t ext_sz64  = (uint64_t)h->ext_blocks * 64u;
            if (ext_off64 < (uint64_t)sizeof(QmxHeader) || (ext_off64 & 7u) != 0u ||
                !qmx_range_valid64(ext_off64, ext_sz64, src->total_slice)) {
                return -1;
            }
            if (qmx_parse_ext_tlv(src, ext_off64, ext_sz64, plan) != 0) {
                return -1;
            }
        } else if (h->ext_offset != 0u) {
            return -1;
        }
    }

    plan->orig_max_seq_len = h->max_seq_len;
    if (override_max_seq > 0u && override_max_seq < h->max_seq_len) {
        h->max_seq_len = override_max_seq;
    }

    uint32_t dim        = h->hidden_dim;
    uint32_t inter_dim  = h->intermediate_dim;
    uint32_t n_layers   = h->num_layers;
    uint32_t n_kv_heads = h->num_kv_heads;
    uint32_t vocab_size = h->vocab_size;
    uint32_t seq_len    = h->max_seq_len;

    if (!plan->has_recipe_table) {
        if (h->recipe_count > 128u) return -1;
        plan->num_recipes = 1u;
        plan->recipe_entries[0].start    = 0u;
        plan->recipe_entries[0].count    = (uint16_t)h->recipe_count;
        plan->recipe_entries[0].reserved = 0u;
    }
    if (!plan->has_rope_profiles) {
        plan->num_rope_profiles = 1u;
    }
    plan->max_head_dim   = head_dim;
    plan->max_rotary_dim = rotary_dim;
    plan->max_kv_dim     = kv_dim;
    for (uint32_t p = 0u; p < (uint32_t)plan->num_rope_profiles && plan->has_rope_profiles; p++) {
        uint32_t pr = (uint32_t)plan->rope_profiles[p].rotary_dim;
        if (pr > plan->max_rotary_dim) plan->max_rotary_dim = pr;
    }

    uint64_t kv_entries64       = 0u;
    uint64_t kv_scale_entries64 = 0u;
    uint64_t recipe_map_entries64 = 0u;
    if (plan->has_layer_desc) {
        for (uint32_t l = 0u; l < n_layers; l++) {
            QmxExtLayerDesc ld;
            if (qmx_src_read(src, plan->layer_desc_off64 + (uint64_t)l * sizeof(ld), &ld, sizeof(ld)) != 0) {
                return -1;
            }
            if (ld.recipe_id >= plan->num_recipes) return -1;
            recipe_map_entries64 += (uint64_t)plan->recipe_entries[ld.recipe_id].count;
            if (ld.rope_profile_id >= plan->num_rope_profiles) return -1;
            uint32_t l_hd  = (ld.head_dim > 0u) ? (uint32_t)ld.head_dim : head_dim;
            uint32_t l_nkv = (ld.num_kv_heads > 0u) ? (uint32_t)ld.num_kv_heads : n_kv_heads;
            if (l_hd == 0u || l_hd > 512u || (l_hd % 2u) != 0u) return -1;
            if (l_nkv == 0u || (h->num_heads % l_nkv) != 0u) return -1;
            uint32_t l_rot = (plan->has_rope_profiles && plan->rope_profiles[ld.rope_profile_id].rotary_dim > 0u)
                           ? (uint32_t)plan->rope_profiles[ld.rope_profile_id].rotary_dim
                           : ((ld.head_dim > 0u) ? l_hd : rotary_dim);
            if (l_rot == 0u || l_rot > l_hd || (l_rot % 2u) != 0u) return -1;
            uint32_t l_qdim  = (uint32_t)h->num_heads * l_hd;
            uint32_t l_kvdim = l_nkv * l_hd;
            if (l_qdim == 0u || l_qdim > 16384u || l_kvdim == 0u || l_kvdim > 16384u) return -1;

            if (l_hd > plan->max_head_dim) plan->max_head_dim = l_hd;
            if (l_rot > plan->max_rotary_dim) plan->max_rotary_dim = l_rot;
            if (l_kvdim > plan->max_kv_dim) plan->max_kv_dim = l_kvdim;
            if (l_qdim > plan->att_buf_dim) plan->att_buf_dim = l_qdim;

            if (ld.kv_src_layer != 0xFFFFu) {
                if ((uint32_t)ld.kv_src_layer >= l) return -1;
                QmxExtLayerDesc dld;
                if (qmx_src_read(src, plan->layer_desc_off64 + (uint64_t)ld.kv_src_layer * sizeof(dld), &dld, sizeof(dld)) != 0) {
                    return -1;
                }
                uint32_t d_hd  = (dld.head_dim > 0u) ? (uint32_t)dld.head_dim : head_dim;
                uint32_t d_nkv = (dld.num_kv_heads > 0u) ? (uint32_t)dld.num_kv_heads : n_kv_heads;
                if (dld.kv_src_layer != 0xFFFFu || d_hd != l_hd || d_nkv != l_nkv) return -1;
            } else {
                uint64_t add_kv = (uint64_t)seq_len * (uint64_t)l_kvdim;
                uint64_t add_sc = (uint64_t)seq_len * (uint64_t)l_nkv;
                if (qmx_checked_add_u64(kv_entries64, add_kv, &kv_entries64) != 0 ||
                    qmx_checked_add_u64(kv_scale_entries64, add_sc, &kv_scale_entries64) != 0) {
                    return -1;
                }
            }
        }
    } else {
        kv_entries64         = (uint64_t)n_layers * (uint64_t)seq_len * (uint64_t)kv_dim;
        kv_scale_entries64   = (uint64_t)n_layers * (uint64_t)seq_len * (uint64_t)n_kv_heads;
        recipe_map_entries64 = (uint64_t)n_layers * (uint64_t)plan->recipe_entries[0].count;
    }

    uint32_t half_rot   = (plan->max_rotary_dim / 2u) * (uint32_t)plan->num_rope_profiles;
    uint32_t kv_slot_d  = (plan->max_kv_dim > dim) ? plan->max_kv_dim : dim;
    uint32_t max_dim    = (inter_dim > plan->att_buf_dim) ? inter_dim : plan->att_buf_dim;
    if (vocab_size > max_dim) max_dim = vocab_size;
    plan->kv_slot_d = kv_slot_d;
    plan->max_dim   = max_dim;

    uint32_t max_tensor_cols = (inter_dim > plan->att_buf_dim) ? inter_dim : plan->att_buf_dim;
    uint64_t critical_bytes64 = 0u;
    uint64_t all_scales_bytes64 = 0u;
    uint32_t max_matrix_tiles = 1u;

    QmxTensorDesc batch[QMX_DESC_BATCH];
    for (uint32_t base_i = 0; base_i < h->tensor_count; base_i += QMX_DESC_BATCH) {
        uint32_t cnt = h->tensor_count - base_i;
        if (cnt > QMX_DESC_BATCH) cnt = QMX_DESC_BATCH;
        uint64_t off = (uint64_t)h->tensor_dir_offset + (uint64_t)base_i * (uint64_t)sizeof(QmxTensorDesc);
        if (qmx_src_read(src, off, batch, (size_t)cnt * sizeof(QmxTensorDesc)) != 0) {
            return -1;
        }
        for (uint32_t k = 0; k < cnt; k++) {
            uint8_t qt = batch[k].quant_type;
            uint32_t rows = batch[k].rows;
            uint32_t cols = batch[k].cols;
            if (!qmx_valid_quant_type(qt) || rows == 0u || cols == 0u ||
                rows > 4194304u || cols > QMX_MAX_INTER_DIM) {
                return -1;
            }
            uint64_t d_off64 = is_v11
                             ? (((uint64_t)batch[k].data_offset_hi << 32u) | (uint64_t)batch[k].data_offset)
                             : (uint64_t)batch[k].data_offset;
            uint64_t s_off64 = is_v11
                             ? (((uint64_t)batch[k].scales_offset_hi << 32u) | (uint64_t)batch[k].scales_offset)
                             : (uint64_t)batch[k].scales_offset;
            uint64_t d_sz64  = (uint64_t)batch[k].data_size;
            uint64_t need_data = qmx_matrix_data_bytes(rows, cols, qt);
            if (d_sz64 < need_data || !qmx_range_valid64(d_off64, d_sz64, payload_sz64)) {
                return -1;
            }
            if (qt == QMX_QUANT_FP32) {
                if ((d_off64 & 3u) != 0u) return -1;
            } else {
                uint64_t need_scales = qmx_matrix_scales_bytes_ex(rows, cols, qt);
                if ((s_off64 & 3u) != 0u || !qmx_range_valid64(s_off64, need_scales, payload_sz64)) {
                    return -1;
                }
                if (batch[k].pin_priority != QMX_PIN_CRITICAL) {
                    if (qmx_add_aligned_u64(&all_scales_bytes64, need_scales, QMX_CACHE_ALIGN) != 0) return -1;
                }
                uint64_t pad_r64 = 0u, pad_c64 = 0u;
                if (qmx_align_up64_checked((uint64_t)rows, QMX_TILE_ROWS, &pad_r64) != 0 ||
                    qmx_align_up64_checked((uint64_t)cols, QMX_TILE_COLS, &pad_c64) != 0) {
                    return -1;
                }
                uint64_t nt = (pad_r64 / QMX_TILE_ROWS) * (pad_c64 / QMX_TILE_COLS);
                if (nt > (uint64_t)max_matrix_tiles) {
                    max_matrix_tiles = (nt > 65536u) ? 65536u : (uint32_t)nt;
                }
            }
            if (cols > max_tensor_cols) max_tensor_cols = cols;
            if (batch[k].pin_priority == QMX_PIN_CRITICAL) {
                if (qt != QMX_QUANT_FP32) {
                    if (qmx_add_aligned_u64(&critical_bytes64, qmx_matrix_scales_bytes_ex(rows, cols, qt), QMX_CACHE_ALIGN) != 0) return -1;
                }
                if (qmx_add_aligned_u64(&critical_bytes64, d_sz64, QMX_CACHE_ALIGN) != 0) return -1;
            }
        }
    }

    uint64_t pad_act_cols64 = 0u;
    if (qmx_align_up64_checked((uint64_t)max_tensor_cols, QMX_TILE_COLS, &pad_act_cols64) != 0 ||
        pad_act_cols64 > (uint64_t)(~(size_t)0u)) {
        return -1;
    }
    uint32_t max_tiles_c = (uint32_t)(pad_act_cols64 / QMX_TILE_COLS);
    size_t pad_act_cols  = (size_t)pad_act_cols64;

    uint64_t recipe_map_bytes64 = recipe_map_entries64 * (uint64_t)sizeof(const QmxTensor *);
    uint64_t quant_cols_bytes64 = (uint64_t)h->recipe_count * (uint64_t)sizeof(uint32_t);

    uint64_t base_arena64 = 0u;
    if (qmx_add_aligned_u64(&base_arena64, (uint64_t)recipe_bytes, QMX_CACHE_ALIGN) != 0 ||
        qmx_add_aligned_u64(&base_arena64, (uint64_t)h->tensor_count * (uint64_t)sizeof(QmxTensor), QMX_CACHE_ALIGN) != 0 ||
        qmx_add_aligned_u64(&base_arena64, recipe_map_bytes64, QMX_CACHE_ALIGN) != 0 ||
        qmx_add_aligned_u64(&base_arena64, quant_cols_bytes64, QMX_CACHE_ALIGN) != 0 ||
        qmx_add_aligned_u64(&base_arena64, (uint64_t)h->recipe_count, QMX_CACHE_ALIGN) != 0 ||
        (plan->has_moe && qmx_add_aligned_u64(&base_arena64, (uint64_t)n_layers * (uint64_t)sizeof(QmxLayerMoE), QMX_CACHE_ALIGN) != 0) ||
        (plan->has_ple && qmx_add_aligned_u64(&base_arena64, (uint64_t)n_layers * (uint64_t)sizeof(QmxLayerPle), QMX_CACHE_ALIGN) != 0) ||
        (plan->has_ple && qmx_add_aligned_u64(&base_arena64, (uint64_t)n_layers * (uint64_t)plan->ple_cfg.ple_dim * (uint64_t)sizeof(float), QMX_CACHE_ALIGN) != 0) ||
        (plan->has_ple && qmx_add_aligned_u64(&base_arena64, (uint64_t)n_layers * (uint64_t)plan->ple_cfg.ple_dim * (uint64_t)sizeof(float), QMX_CACHE_ALIGN) != 0) ||
        (plan->has_layer_desc && qmx_add_aligned_u64(&base_arena64, (uint64_t)n_layers * (uint64_t)sizeof(QmxLayerCfg), QMX_CACHE_ALIGN) != 0) ||
        qmx_add_aligned_u64(&base_arena64, (uint64_t)dim * (uint64_t)sizeof(float), QMX_CACHE_ALIGN) != 0 ||
        qmx_add_aligned_u64(&base_arena64, (uint64_t)dim * (uint64_t)sizeof(float), QMX_CACHE_ALIGN) != 0 ||
        qmx_add_aligned_u64(&base_arena64, (uint64_t)plan->att_buf_dim * (uint64_t)sizeof(float), QMX_CACHE_ALIGN) != 0 ||
        qmx_add_aligned_u64(&base_arena64, (uint64_t)plan->att_buf_dim * (uint64_t)sizeof(float), QMX_CACHE_ALIGN) != 0 ||
        qmx_add_aligned_u64(&base_arena64, (uint64_t)kv_slot_d * (uint64_t)sizeof(float), QMX_CACHE_ALIGN) != 0 ||
        qmx_add_aligned_u64(&base_arena64, (uint64_t)kv_slot_d * (uint64_t)sizeof(float), QMX_CACHE_ALIGN) != 0 ||
        qmx_add_aligned_u64(&base_arena64, (uint64_t)inter_dim * (uint64_t)sizeof(float), QMX_CACHE_ALIGN) != 0 ||
        qmx_add_aligned_u64(&base_arena64, (uint64_t)inter_dim * (uint64_t)sizeof(float), QMX_CACHE_ALIGN) != 0 ||
        qmx_add_aligned_u64(&base_arena64, (uint64_t)pad_act_cols * (uint64_t)sizeof(int8_t), QMX_CACHE_ALIGN) != 0 ||
        (need_xq16 && qmx_add_aligned_u64(&base_arena64, (uint64_t)pad_act_cols * (uint64_t)sizeof(int16_t), QMX_CACHE_ALIGN) != 0) ||
        (need_xq_eo && qmx_add_aligned_u64(&base_arena64, (uint64_t)pad_act_cols * (uint64_t)sizeof(int8_t), QMX_CACHE_ALIGN) != 0) ||
        (need_xq_eo && qmx_add_aligned_u64(&base_arena64, (uint64_t)max_tiles_c * (uint64_t)sizeof(int32_t), QMX_CACHE_ALIGN) != 0) ||
        qmx_add_aligned_u64(&base_arena64, (uint64_t)max_tiles_c * (uint64_t)sizeof(float), QMX_CACHE_ALIGN) != 0 ||
        qmx_add_aligned_u64(&base_arena64, (uint64_t)half_rot * (uint64_t)sizeof(float), QMX_CACHE_ALIGN) != 0 ||
        qmx_add_aligned_u64(&base_arena64, (uint64_t)half_rot * (uint64_t)sizeof(float), QMX_CACHE_ALIGN) != 0 ||
        qmx_add_aligned_u64(&base_arena64, (uint64_t)half_rot * (uint64_t)sizeof(float), QMX_CACHE_ALIGN) != 0 ||
        qmx_add_aligned_u64(&base_arena64, (uint64_t)vocab_size * (uint64_t)sizeof(float), QMX_CACHE_ALIGN) != 0) {
        return -1;
    }

    uint64_t kv_total_bytes64 = 0u;
    if (kv_type == (int)QMX_KV_Q8) {
        if (qmx_add_aligned_u64(&base_arena64, kv_entries64 * (uint64_t)sizeof(int8_t), QMX_CACHE_ALIGN) != 0 ||
            qmx_add_aligned_u64(&base_arena64, kv_entries64 * (uint64_t)sizeof(int8_t), QMX_CACHE_ALIGN) != 0 ||
            qmx_add_aligned_u64(&base_arena64, kv_scale_entries64 * (uint64_t)sizeof(float), QMX_CACHE_ALIGN) != 0 ||
            qmx_add_aligned_u64(&base_arena64, kv_scale_entries64 * (uint64_t)sizeof(float), QMX_CACHE_ALIGN) != 0) {
            return -1;
        }
        kv_total_bytes64 = 2u * kv_entries64 * (uint64_t)sizeof(int8_t) +
                           2u * kv_scale_entries64 * (uint64_t)sizeof(float);
    } else if (kv_type == (int)QMX_KV_FP16) {
        uint64_t kv_f16_bytes = 0u;
        if (qmx_checked_mul_u64(kv_entries64, (uint64_t)sizeof(uint16_t), &kv_f16_bytes) != 0 ||
            qmx_add_aligned_u64(&base_arena64, kv_f16_bytes, QMX_CACHE_ALIGN) != 0 ||
            qmx_add_aligned_u64(&base_arena64, kv_f16_bytes, QMX_CACHE_ALIGN) != 0) {
            return -1;
        }
        kv_total_bytes64 = 2u * kv_f16_bytes;
    } else {
        uint64_t kv_f32_bytes = 0u;
        if (qmx_checked_mul_u64(kv_entries64, (uint64_t)sizeof(float), &kv_f32_bytes) != 0 ||
            qmx_add_aligned_u64(&base_arena64, kv_f32_bytes, QMX_CACHE_ALIGN) != 0 ||
            qmx_add_aligned_u64(&base_arena64, kv_f32_bytes, QMX_CACHE_ALIGN) != 0) {
            return -1;
        }
        kv_total_bytes64 = 2u * kv_f32_bytes;
    }
    if (qmx_checked_add_u64(base_arena64, 1024u, &base_arena64) != 0) {
        return -1;
    }

    const uint64_t max_sz = (uint64_t)(~(size_t)0) - (uint64_t)QMX_CACHE_ALIGN;
    if (base_arena64 > max_sz || kv_entries64 > max_sz || kv_scale_entries64 > max_sz ||
        recipe_map_bytes64 > max_sz || quant_cols_bytes64 > max_sz) {
        return -1;
    }

    size_t kv_entries       = (size_t)kv_entries64;
    size_t kv_scale_entries = (size_t)kv_scale_entries64;
    size_t recipe_map_bytes = (size_t)recipe_map_bytes64;
    size_t quant_cols_bytes = (size_t)quant_cols_bytes64;
    size_t base_arena_bytes = (size_t)base_arena64;

    plan->recipe_bytes       = recipe_bytes;
    plan->recipe_map_bytes   = recipe_map_bytes;
    plan->quant_cols_bytes   = quant_cols_bytes;
    plan->max_tensor_cols    = max_tensor_cols;
    plan->max_tiles_c        = max_tiles_c;
    plan->pad_act_cols       = pad_act_cols;
    plan->kv_entries         = kv_entries;
    plan->kv_scale_entries   = kv_scale_entries;
    plan->critical_bytes64   = critical_bytes64;
    plan->all_scales_bytes64 = all_scales_bytes64;
    plan->max_matrix_tiles   = max_matrix_tiles;
    plan->need_xq16          = need_xq16;
    plan->need_xq_eo         = need_xq_eo;
    plan->kv_cache_bytes     = (kv_total_bytes64 <= max_sz) ? (size_t)kv_total_bytes64 : 0u;
    plan->base_arena_bytes   = base_arena_bytes;
    return 0;
}

static int qmx_plan_stream(QmxLayoutPlan *plan, int want_stream, size_t max_ram_bytes, int is_external) {
    uint32_t stream_tile_cap = 256u;
    int pin_all_scales_in_arena = 0;
    int use_double_buf = 0;
#if defined(QMX_ENABLE_THREADS) && !defined(QMX_NO_THREADS) && !defined(QMX_NO_MALLOC)
    if (want_stream && !is_external && !plan->use_parallel_io &&
        (max_ram_bytes == 0u || max_ram_bytes >= 16u * 1024u * 1024u)) {
        use_double_buf = 1;
    }
#else
    (void)is_external;
#endif

    if (max_ram_bytes > 0u && max_ram_bytes <= 49152u) {
        stream_tile_cap = 2u;
    } else if (max_ram_bytes > 0u && max_ram_bytes <= 196608u) {
        stream_tile_cap = 16u;
        pin_all_scales_in_arena = 1;
    } else if (max_ram_bytes > 0u && max_ram_bytes < 524288u) {
        stream_tile_cap = 64u;
        pin_all_scales_in_arena = 1;
    } else {
        pin_all_scales_in_arena = 1;
        if (max_ram_bytes >= 16u * 1024u * 1024u) {
            uint64_t overhead64 = 0u;
            uint64_t avail_b64 = 0u;
            if (qmx_checked_add_u64((uint64_t)plan->base_arena_bytes, plan->critical_bytes64, &overhead64) == 0 &&
                (uint64_t)max_ram_bytes > overhead64) {
                avail_b64 = (uint64_t)max_ram_bytes - overhead64;
            }
            uint64_t div_b = use_double_buf ? 16ULL : 8ULL;
            uint32_t max_cap = use_double_buf ? 16384u : 32768u;
            uint64_t dyn64 = (avail_b64 / div_b) / 544ULL;
            uint32_t dyn_cap = (dyn64 > (uint64_t)max_cap) ? max_cap : (uint32_t)dyn64;
            if (dyn_cap > plan->max_matrix_tiles) dyn_cap = plan->max_matrix_tiles;
            if (dyn_cap > stream_tile_cap) stream_tile_cap = dyn_cap;
        } else if (max_ram_bytes == 0u) {
            uint32_t big_cap = 16384u;
            if (plan->payload_size_64 >= 64ULL * 1024ULL * 1024ULL) {
                stream_tile_cap = (plan->max_matrix_tiles < big_cap) ? plan->max_matrix_tiles : big_cap;
            } else if (plan->max_matrix_tiles < stream_tile_cap) {
                stream_tile_cap = plan->max_matrix_tiles;
            }
        }
    }
    if (stream_tile_cap < plan->max_tiles_c && (max_ram_bytes == 0u || max_ram_bytes > 49152u)) {
        stream_tile_cap = plan->max_tiles_c;
    }
    if (stream_tile_cap == 0u) stream_tile_cap = 1u;

    if (pin_all_scales_in_arena && max_ram_bytes > 0u &&
        plan->all_scales_bytes64 > (uint64_t)(max_ram_bytes / 2u)) {
        pin_all_scales_in_arena = 0;
    }
    if (pin_all_scales_in_arena && max_ram_bytes == 0u &&
        plan->all_scales_bytes64 > 32ULL * 1024ULL * 1024ULL) {
        pin_all_scales_in_arena = 0;
    }
    if (pin_all_scales_in_arena && sizeof(size_t) < 8u && plan->all_scales_bytes64 > 0x10000000ULL) {
        pin_all_scales_in_arena = 0;
    }

    uint32_t emb_cache_cap = QMX_EMB_CACHE_SIZE;
    if (max_ram_bytes > 0u && max_ram_bytes <= 65536u) {
        emb_cache_cap = 4u;
    } else if (max_ram_bytes > 0u && max_ram_bytes <= 262144u) {
        emb_cache_cap = 16u;
    }

    uint64_t stream_extra64 = 0u;
    if (want_stream) {
        if (qmx_add_aligned_u64(&stream_extra64, plan->critical_bytes64, QMX_CACHE_ALIGN) != 0) return -1;
        if (pin_all_scales_in_arena &&
            qmx_add_aligned_u64(&stream_extra64, plan->all_scales_bytes64, QMX_CACHE_ALIGN) != 0) {
            return -1;
        }
        if (qmx_add_aligned_u64(&stream_extra64, (uint64_t)stream_tile_cap * 32u, QMX_CACHE_ALIGN) != 0 ||
            qmx_add_aligned_u64(&stream_extra64, (uint64_t)stream_tile_cap * 512u, QMX_CACHE_ALIGN) != 0 ||
            (use_double_buf && qmx_add_aligned_u64(&stream_extra64, (uint64_t)stream_tile_cap * 512u, QMX_CACHE_ALIGN) != 0) ||
            qmx_add_aligned_u64(&stream_extra64, (uint64_t)emb_cache_cap * (uint64_t)sizeof(int32_t), QMX_CACHE_ALIGN) != 0 ||
            qmx_add_aligned_u64(&stream_extra64, (uint64_t)emb_cache_cap * (uint64_t)sizeof(uint32_t), QMX_CACHE_ALIGN) != 0 ||
            qmx_add_aligned_u64(&stream_extra64, (uint64_t)emb_cache_cap * (uint64_t)plan->header.hidden_dim * (uint64_t)sizeof(float), QMX_CACHE_ALIGN) != 0 ||
            qmx_checked_add_u64(stream_extra64, 512u, &stream_extra64) != 0) {
            return -1;
        }
    }

    const uint64_t max_sz = (uint64_t)(~(size_t)0) - (uint64_t)QMX_CACHE_ALIGN;
    uint64_t total_arena64 = 0u;
    if (qmx_checked_add_u64((uint64_t)plan->base_arena_bytes, stream_extra64, &total_arena64) != 0 ||
        total_arena64 > max_sz) {
        return -1;
    }

    plan->stream_tile_cap         = stream_tile_cap;
    plan->emb_cache_cap           = emb_cache_cap;
    plan->pin_all_scales_in_arena = pin_all_scales_in_arena;
    plan->use_double_buf          = use_double_buf;
    plan->stream_extra_bytes      = (size_t)stream_extra64;
    return 0;
}

size_t qmx_calc_arena_size(const QmxReader *reader, const QmxLoadParams *params, int is_xip) {
    if (!reader || !reader->read || reader->size < sizeof(QmxHeader)) return 0u;
    QmxLoadParams p = params ? *params : qmx_load_params_default();
    QmxSource src;
    memset(&src, 0, sizeof(src));
    src.reader      = *reader;
    src.total_slice = reader->size;

    QmxLayoutPlan plan;
    int kv_type = qmx_normalize_kv_type((int)p.kv_type);
    int need_xq16  = qmx_plan_needs_xq16(p.backend, p.max_ram_bytes, 1);
    int need_xq_eo = qmx_plan_needs_xq_eo(p.backend, p.max_ram_bytes, 1);
    if (qmx_plan_base(&src, p.override_max_seq, kv_type, need_xq16, need_xq_eo, &plan) != 0) return 0u;
    if (qmx_plan_stream(&plan, is_xip ? 0 : 1, p.max_ram_bytes, 1) != 0) return 0u;
    return plan.base_arena_bytes + plan.stream_extra_bytes + QMX_CACHE_ALIGN;
}

size_t qmx_calc_arena_size_memory(const void *cartridge_mem, size_t cartridge_size, const QmxLoadParams *params) {
    if (!cartridge_mem || cartridge_size < sizeof(QmxHeader)) return 0u;
    QmxLoadParams p = params ? *params : qmx_load_params_default();
    QmxSource src;
    memset(&src, 0, sizeof(src));
    src.mem         = (const uint8_t *)cartridge_mem;
    src.total_slice = (uint64_t)cartridge_size;

    QmxLayoutPlan plan;
    int kv_type = qmx_normalize_kv_type((int)p.kv_type);
    int need_xq16  = qmx_plan_needs_xq16(p.backend, p.max_ram_bytes, 1);
    int need_xq_eo = qmx_plan_needs_xq_eo(p.backend, p.max_ram_bytes, 1);
    if (qmx_plan_base(&src, p.override_max_seq, kv_type, need_xq16, need_xq_eo, &plan) != 0) return 0u;
    if (qmx_plan_stream(&plan, 0, p.max_ram_bytes, 1) != 0) return 0u;
    return plan.base_arena_bytes + QMX_CACHE_ALIGN;
}

static int alloc_kv_cache_into_arena(QmxModel *model, QmxArena *target_arena, const QmxLayoutPlan *plan) {
    QmxRunState *s = &model->state;
    if (model->kv_type == (int)QMX_KV_Q8) {
        s->key_cache_q8   = (int8_t *)qmx_arena_alloc(target_arena, plan->kv_entries * sizeof(int8_t), QMX_CACHE_ALIGN);
        s->value_cache_q8 = (int8_t *)qmx_arena_alloc(target_arena, plan->kv_entries * sizeof(int8_t), QMX_CACHE_ALIGN);
        s->key_scales     = (float *)qmx_arena_alloc(target_arena, plan->kv_scale_entries * sizeof(float), QMX_CACHE_ALIGN);
        s->value_scales   = (float *)qmx_arena_alloc(target_arena, plan->kv_scale_entries * sizeof(float), QMX_CACHE_ALIGN);
        return (s->value_scales != NULL && !target_arena->failed) ? 0 : -1;
    } else if (model->kv_type == (int)QMX_KV_FP16) {
        s->key_cache_f16   = (uint16_t *)qmx_arena_alloc(target_arena, plan->kv_entries * sizeof(uint16_t), QMX_CACHE_ALIGN);
        s->value_cache_f16 = (uint16_t *)qmx_arena_alloc(target_arena, plan->kv_entries * sizeof(uint16_t), QMX_CACHE_ALIGN);
        return (s->value_cache_f16 != NULL && !target_arena->failed) ? 0 : -1;
    } else {
        s->key_cache   = (float *)qmx_arena_alloc(target_arena, plan->kv_entries * sizeof(float), QMX_CACHE_ALIGN);
        s->value_cache = (float *)qmx_arena_alloc(target_arena, plan->kv_entries * sizeof(float), QMX_CACHE_ALIGN);
        return (s->value_cache != NULL && !target_arena->failed) ? 0 : -1;
    }
}

static int qmx_load_internal(QmxModel *model, QmxSource *src, const QmxLoadParams *params) {
    QmxLoadParams p = params ? *params : qmx_load_params_default();
    memset(model, 0, sizeof(QmxModel));
    model->kv_type = qmx_normalize_kv_type((int)p.kv_type);
    model->use_kv8 = (model->kv_type == (int)QMX_KV_Q8) ? 1 : 0;
    model->last_stream_layer = -1;
    model->num_threads = 1;
    qmx_bind_backend_ops(model, p.backend);

    QmxLayoutPlan plan;
    int need_xq16  = qmx_plan_needs_xq16(model->backend, p.max_ram_bytes, p.arena_buf != NULL);
    int need_xq_eo = qmx_plan_needs_xq_eo(model->backend, p.max_ram_bytes, p.arena_buf != NULL);
    if (qmx_plan_base(src, p.override_max_seq, model->kv_type, need_xq16, need_xq_eo, &plan) != 0) {
        return -1;
    }

    model->header            = plan.header;
    model->orig_max_seq_len  = plan.orig_max_seq_len;
    model->max_dim           = plan.max_dim;
    model->head_dim          = plan.head_dim;
    model->rotary_dim        = plan.rotary_dim;
    model->q_dim             = plan.q_dim;
    model->kv_dim            = plan.kv_dim;
    model->att_buf_dim       = plan.att_buf_dim;
    model->sliding_window    = plan.sliding_window;
    model->swa_pattern       = plan.swa_pattern;
    model->has_critical_ext  = plan.has_critical_ext;
    model->has_model_meta    = plan.has_model_meta;
    model->model_meta        = plan.model_meta;
    model->has_moe           = plan.has_moe;
    model->moe_cfg           = plan.moe_cfg;
    model->has_ple           = plan.has_ple;
    model->ple_cfg           = plan.ple_cfg;
    model->max_head_dim      = plan.max_head_dim;
    model->max_rotary_dim    = plan.max_rotary_dim;
    model->max_kv_dim        = plan.max_kv_dim;
    model->has_rope_profiles = plan.has_rope_profiles;
    model->num_rope_profiles = plan.num_rope_profiles;
    memcpy(model->rope_profiles, plan.rope_profiles, sizeof(model->rope_profiles));
    model->has_layer_desc    = plan.has_layer_desc;
    model->has_recipe_table  = plan.has_recipe_table;
    model->num_recipes       = plan.num_recipes;
    for (uint32_t r = 0u; r < (uint32_t)plan.num_recipes; r++) {
        model->recipes[r].start = plan.recipe_entries[r].start;
        model->recipes[r].count = plan.recipe_entries[r].count;
    }
    model->kv_cache_bytes    = plan.kv_cache_bytes;
    model->emb_scale         = plan.emb_scale;
    model->logit_softcap     = plan.logit_softcap;
    model->attn_softcap      = plan.attn_softcap;
    model->payload_offset_64 = plan.payload_offset_64;
    model->payload_size_64   = plan.payload_size_64;

    QmxHeader *h = &model->header;
    int want_stream = 0;

    if (src->mem != NULL) {
        if ((((uintptr_t)(src->mem + (size_t)plan.payload_offset_64)) & 3u) != 0u) {
            return -1;
        }
        model->payload_mem      = (void *)(uintptr_t)(src->mem + (size_t)plan.payload_offset_64);
        model->payload_mem_size = (size_t)plan.payload_size_64;
        model->is_xip           = 1;
        want_stream             = 0;
    } else {
        want_stream = p.force_stream ? 1 : 0;
        if (p.arena_buf != NULL) {
            want_stream = 1;
        }
        uint64_t total_ram64 = 0u;
        if (!want_stream && p.max_ram_bytes > 0u &&
            (qmx_checked_add_u64(plan.payload_size_64, (uint64_t)plan.base_arena_bytes, &total_ram64) != 0 ||
             total_ram64 > (uint64_t)p.max_ram_bytes)) {
            want_stream = 1;
        }
#if QMX_HAS_MMAP || QMX_HAS_WIN32_MMAP || !defined(QMX_NO_MALLOC)
        int fits_va = (sizeof(size_t) >= 8u) || (plan.payload_size_64 <= 0x40000000ULL);
        if (!want_stream && fits_va) {
#if QMX_HAS_MMAP
            if (src->mmap_path != NULL && src->mmap_base_offset == 0u &&
                (plan.payload_offset_64 % QMX_PAGE_ALIGN) == 0u) {
                int fd = open(src->mmap_path, O_RDONLY);
                if (fd >= 0) {
                    void *mapped = mmap(NULL, (size_t)plan.payload_size_64, PROT_READ, MAP_PRIVATE,
                                        fd, (off_t)plan.payload_offset_64);
                    close(fd);
                    if (mapped != MAP_FAILED) {
#if defined(POSIX_MADV_WILLNEED)
                        (void)posix_madvise(mapped, (size_t)plan.payload_size_64, POSIX_MADV_WILLNEED);
#endif
                        model->payload_map_base = mapped;
                        model->payload_mem = mapped;
                        model->payload_mem_size = (size_t)plan.payload_size_64;
                        model->is_mmap = 1;
                    }
                }
            }
#elif QMX_HAS_WIN32_MMAP
            if (src->mmap_path != NULL && plan.payload_size_64 > 0u) {
                uint64_t abs_pay_off = src->mmap_base_offset + plan.payload_offset_64;
                SYSTEM_INFO si;
                GetSystemInfo(&si);
                uint64_t gran = (si.dwAllocationGranularity > 0u) ? (uint64_t)si.dwAllocationGranularity : 65536ULL;
                uint64_t map_off = (abs_pay_off / gran) * gran;
                uint64_t delta   = abs_pay_off - map_off;
                uint64_t map_len64 = delta + plan.payload_size_64;
                if ((delta & 3ULL) == 0ULL &&
                    abs_pay_off >= src->mmap_base_offset &&
                    map_len64 >= plan.payload_size_64 &&
                    (sizeof(size_t) >= 8u || map_len64 <= 0x7FFFFFFFULL)) {
                    HANDLE hf = CreateFileA(src->mmap_path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
                                            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, NULL);
                    if (hf != INVALID_HANDLE_VALUE) {
                        HANDLE hm = CreateFileMappingA(hf, NULL, PAGE_READONLY, 0, 0, NULL);
                        if (hm != NULL) {
                            void *mapped = MapViewOfFile(hm, FILE_MAP_READ,
                                                         (DWORD)(map_off >> 32),
                                                         (DWORD)(map_off & 0xFFFFFFFFULL),
                                                         (SIZE_T)map_len64);
                            CloseHandle(hm);
                            if (mapped != NULL) {
                                model->payload_map_base = mapped;
                                model->payload_mem      = (uint8_t *)mapped + (size_t)delta;
                                model->payload_mem_size = (size_t)plan.payload_size_64;
                                model->is_mmap          = 1;
                            }
                        }
                        CloseHandle(hf);
                    }
                }
            }
#endif
#ifndef QMX_NO_MALLOC
            if (!model->payload_mem && plan.payload_size_64 <= (uint64_t)(~(size_t)0)) {
                model->payload_mem = malloc((size_t)plan.payload_size_64);
                if (model->payload_mem) {
                    if (qmx_src_read(src, plan.payload_offset_64, model->payload_mem, (size_t)plan.payload_size_64) == 0) {
                        model->payload_mem_size = (size_t)plan.payload_size_64;
                    } else {
                        free(model->payload_mem);
                        model->payload_mem = NULL;
                    }
                }
            }
#endif
            if (!model->payload_mem) {
                want_stream = 1;
            }
        } else if (!fits_va) {
            want_stream = 1;
        }
#else
        want_stream = 1;
#endif
    }

    model->stream_mode = want_stream;
    plan.use_parallel_io = (src->mmap_path != NULL && (QMX_HAS_PREAD || QMX_HAS_WIN32_PREAD)) ? 1 : 0;
    if (qmx_plan_stream(&plan, want_stream, p.max_ram_bytes, p.arena_buf != NULL) != 0) { qmx_free(model); return -1; }

    if (model->stream_mode) {
        model->reader = src->reader;
        src->reader.close = NULL;
    }

    int defer_kv = 0;
#if !defined(QMX_NO_PLUGINS) && !defined(QMX_NO_MALLOC)
    if (p.arena_buf == NULL && p.accel && p.accel[0] != '\0' &&
        strcmp(p.accel, "off") != 0 && strcmp(p.accel, "none") != 0 &&
        qmx_plugin_find_accel(p.accel) != NULL) {
        defer_kv = 1;
    }
#endif
    size_t kv_save = (defer_kv && plan.base_arena_bytes > plan.kv_cache_bytes + 4u * QMX_CACHE_ALIGN)
                   ? plan.kv_cache_bytes : 0u;
    size_t need_arena = (plan.base_arena_bytes - kv_save) + plan.stream_extra_bytes;
    if (p.arena_buf != NULL) {
        if (qmx_arena_init_external(&model->arena, p.arena_buf, p.arena_size) != 0 ||
            model->arena.capacity < need_arena) {
            qmx_free(model);
            return -1;
        }
    } else {
        if (qmx_arena_init(&model->arena, need_arena) != 0) {
            qmx_free(model);
            return -1;
        }
    }

    model->recipe = (QmxInstruction *)qmx_arena_alloc(&model->arena, plan.recipe_bytes, QMX_CACHE_ALIGN);
    model->tensors = (QmxTensor *)qmx_arena_alloc(&model->arena, (size_t)h->tensor_count * sizeof(QmxTensor), QMX_CACHE_ALIGN);
    model->recipe_tensors = (const QmxTensor **)qmx_arena_alloc(&model->arena, plan.recipe_map_bytes, QMX_CACHE_ALIGN);
    model->recipe_quant_cols = (uint32_t *)qmx_arena_alloc(&model->arena, plan.quant_cols_bytes, QMX_CACHE_ALIGN);
    model->recipe_fuse = (uint8_t *)qmx_arena_alloc(&model->arena, (size_t)h->recipe_count, QMX_CACHE_ALIGN);
    if (plan.has_moe) {
        model->layer_moe = (QmxLayerMoE *)qmx_arena_alloc(&model->arena, (size_t)h->num_layers * sizeof(QmxLayerMoE), QMX_CACHE_ALIGN);
        if (!model->layer_moe) {
            qmx_free(model);
            return -1;
        }
        memset(model->layer_moe, 0, (size_t)h->num_layers * sizeof(QmxLayerMoE));
    }
    if (plan.has_ple) {
        size_t ple_total = (size_t)h->num_layers * (size_t)plan.ple_cfg.ple_dim;
        model->layer_ple     = (QmxLayerPle *)qmx_arena_alloc(&model->arena, (size_t)h->num_layers * sizeof(QmxLayerPle), QMX_CACHE_ALIGN);
        model->state.ple_buf = (float *)qmx_arena_alloc(&model->arena, ple_total * sizeof(float), QMX_CACHE_ALIGN);
        model->state.ple_tmp = (float *)qmx_arena_alloc(&model->arena, ple_total * sizeof(float), QMX_CACHE_ALIGN);
        if (!model->layer_ple || !model->state.ple_buf || !model->state.ple_tmp) {
            qmx_free(model);
            return -1;
        }
        memset(model->layer_ple, 0, (size_t)h->num_layers * sizeof(QmxLayerPle));
    }
    if (plan.has_layer_desc) {
        model->layer_cfg = (QmxLayerCfg *)qmx_arena_alloc(&model->arena, (size_t)h->num_layers * sizeof(QmxLayerCfg), QMX_CACHE_ALIGN);
        if (!model->layer_cfg) {
            qmx_free(model);
            return -1;
        }
        memset(model->layer_cfg, 0, (size_t)h->num_layers * sizeof(QmxLayerCfg));
        size_t cur_kv_off   = 0u;
        size_t cur_sc_off   = 0u;
        size_t cur_tmap_off = 0u;
        for (uint32_t l = 0u; l < h->num_layers; l++) {
            QmxExtLayerDesc ld;
            if (qmx_src_read(src, plan.layer_desc_off64 + (uint64_t)l * sizeof(ld), &ld, sizeof(ld)) != 0) {
                qmx_free(model);
                return -1;
            }
            QmxLayerCfg *lc = &model->layer_cfg[l];
            lc->recipe_id       = ld.recipe_id;
            lc->rope_profile_id = ld.rope_profile_id;
            lc->kv_src_layer    = ld.kv_src_layer;
            lc->head_dim        = (ld.head_dim > 0u) ? ld.head_dim : (uint16_t)model->head_dim;
            lc->num_kv_heads    = (ld.num_kv_heads > 0u) ? ld.num_kv_heads : h->num_kv_heads;
            lc->rotary_dim      = (model->has_rope_profiles && model->rope_profiles[ld.rope_profile_id].rotary_dim > 0u)
                                ? model->rope_profiles[ld.rope_profile_id].rotary_dim
                                : ((ld.head_dim > 0u) ? lc->head_dim : (uint16_t)model->rotary_dim);
            lc->rope_flags      = model->has_rope_profiles ? model->rope_profiles[ld.rope_profile_id].flags : 0u;
            lc->q_dim           = (uint32_t)h->num_heads * (uint32_t)lc->head_dim;
            lc->kv_dim          = (uint32_t)lc->num_kv_heads * (uint32_t)lc->head_dim;
            lc->layer_flags     = ld.layer_flags;

            if (ld.swa_window == QMX_SWA_INHERIT) {
                uint32_t sw = model->sliding_window;
                if (sw > 0u && model->swa_pattern >= 2u && (((l + 1u) % (uint32_t)model->swa_pattern) == 0u)) {
                    sw = 0u;
                }
                lc->swa_window = sw;
            } else {
                lc->swa_window = ld.swa_window;
            }

            if (ld.kv_src_layer != 0xFFFFu) {
                lc->is_kv_shared = 1u;
                lc->kv_off       = model->layer_cfg[ld.kv_src_layer].kv_off;
                lc->kv_scale_off = model->layer_cfg[ld.kv_src_layer].kv_scale_off;
            } else {
                lc->is_kv_shared = 0u;
                lc->kv_off       = cur_kv_off;
                lc->kv_scale_off = cur_sc_off;
                cur_kv_off      += (size_t)h->max_seq_len * (size_t)lc->kv_dim;
                cur_sc_off      += (size_t)h->max_seq_len * (size_t)lc->num_kv_heads;
            }
            lc->tensor_map_off = cur_tmap_off;
            cur_tmap_off      += (size_t)model->recipes[ld.recipe_id].count;
        }
    }
    if (!model->recipe || !model->tensors || !model->recipe_tensors || !model->recipe_quant_cols || !model->recipe_fuse) {
        qmx_free(model);
        return -1;
    }

    if (qmx_src_read(src, (uint64_t)h->recipe_offset, model->recipe, plan.recipe_bytes) != 0) {
        qmx_free(model);
        return -1;
    }

    const uint8_t *pay_base_ptr = (const uint8_t *)model->payload_mem;
    QmxTensorDesc batch[QMX_DESC_BATCH];
    for (uint32_t base_i = 0; base_i < h->tensor_count; base_i += QMX_DESC_BATCH) {
        uint32_t cnt = h->tensor_count - base_i;
        if (cnt > QMX_DESC_BATCH) cnt = QMX_DESC_BATCH;
        uint64_t off = (uint64_t)h->tensor_dir_offset + (uint64_t)base_i * (uint64_t)sizeof(QmxTensorDesc);
        if (qmx_src_read(src, off, batch, (size_t)cnt * sizeof(QmxTensorDesc)) != 0) {
            qmx_free(model);
            return -1;
        }
        for (uint32_t k = 0; k < cnt; k++) {
            QmxTensor *t = &model->tensors[base_i + k];
            t->tensor_id     = batch[k].tensor_id;
            t->layer_idx     = batch[k].layer_idx;
            t->quant_type    = batch[k].quant_type;
            t->pin_priority  = batch[k].pin_priority;
            t->tile_rows     = batch[k].tile_rows;
            t->rows          = batch[k].rows;
            t->cols          = batch[k].cols;
            t->scales_offset = plan.is_v11
                             ? (((uint64_t)batch[k].scales_offset_hi << 32u) | (uint64_t)batch[k].scales_offset)
                             : (uint64_t)batch[k].scales_offset;
            t->data_offset   = plan.is_v11
                             ? (((uint64_t)batch[k].data_offset_hi << 32u) | (uint64_t)batch[k].data_offset)
                             : (uint64_t)batch[k].data_offset;
            t->data_size     = (uint64_t)batch[k].data_size;
            if (pay_base_ptr != NULL) {
                t->scales = (t->quant_type == QMX_QUANT_FP32) ? NULL : (const float *)(pay_base_ptr + (size_t)t->scales_offset);
                t->data = (const void *)(pay_base_ptr + (size_t)t->data_offset);
                model->pinned_tensors++;
            } else {
                t->scales = NULL;
                t->data = NULL;
            }
        }
    }

    if (validate_and_bind_recipe(model, plan.max_tensor_cols) != 0) {
        qmx_free(model);
        return -1;
    }

    uint32_t dim       = h->hidden_dim;
    uint32_t inter_dim = h->intermediate_dim;
    uint32_t half_rot  = (model->max_rotary_dim / 2u) * (uint32_t)(model->num_rope_profiles ? model->num_rope_profiles : 1u);
    uint32_t vocab_sz  = h->vocab_size;

    QmxRunState *s = &model->state;
    s->slots[QMX_BUF_X]       = (float *)qmx_arena_alloc(&model->arena, (size_t)dim * sizeof(float), QMX_CACHE_ALIGN);
    s->slots[QMX_BUF_XB]      = (float *)qmx_arena_alloc(&model->arena, (size_t)model->att_buf_dim * sizeof(float), QMX_CACHE_ALIGN);
    s->slots[QMX_BUF_XB2]     = (float *)qmx_arena_alloc(&model->arena, (size_t)dim * sizeof(float), QMX_CACHE_ALIGN);
    s->slots[QMX_BUF_Q]       = (float *)qmx_arena_alloc(&model->arena, (size_t)model->att_buf_dim * sizeof(float), QMX_CACHE_ALIGN);
    s->slots[QMX_BUF_K]       = (float *)qmx_arena_alloc(&model->arena, (size_t)plan.kv_slot_d * sizeof(float), QMX_CACHE_ALIGN);
    s->slots[QMX_BUF_V]       = (float *)qmx_arena_alloc(&model->arena, (size_t)plan.kv_slot_d * sizeof(float), QMX_CACHE_ALIGN);
    s->slots[QMX_BUF_HB_GATE] = (float *)qmx_arena_alloc(&model->arena, (size_t)inter_dim * sizeof(float), QMX_CACHE_ALIGN);
    s->slots[QMX_BUF_HB_UP]   = (float *)qmx_arena_alloc(&model->arena, (size_t)inter_dim * sizeof(float), QMX_CACHE_ALIGN);

    s->xq            = (int8_t *)qmx_arena_alloc(&model->arena, plan.pad_act_cols * sizeof(int8_t), QMX_CACHE_ALIGN);
    s->xq16          = plan.need_xq16
                     ? (int16_t *)qmx_arena_alloc(&model->arena, plan.pad_act_cols * sizeof(int16_t), QMX_CACHE_ALIGN)
                     : NULL;
    s->xq_eo         = plan.need_xq_eo
                     ? (int8_t *)qmx_arena_alloc(&model->arena, plan.pad_act_cols * sizeof(int8_t), QMX_CACHE_ALIGN)
                     : NULL;
    s->x_sums        = plan.need_xq_eo
                     ? (int32_t *)qmx_arena_alloc(&model->arena, (size_t)plan.max_tiles_c * sizeof(int32_t), QMX_CACHE_ALIGN)
                     : NULL;
    s->x_scales      = (float *)qmx_arena_alloc(&model->arena, (size_t)plan.max_tiles_c * sizeof(float), QMX_CACHE_ALIGN);
    s->rope_inv_freq = (float *)qmx_arena_alloc(&model->arena, (size_t)half_rot * sizeof(float), QMX_CACHE_ALIGN);
    s->rope_cos      = (float *)qmx_arena_alloc(&model->arena, (size_t)half_rot * sizeof(float), QMX_CACHE_ALIGN);
    s->rope_sin      = (float *)qmx_arena_alloc(&model->arena, (size_t)half_rot * sizeof(float), QMX_CACHE_ALIGN);
    s->logits        = (float *)qmx_arena_alloc(&model->arena, (size_t)vocab_sz * sizeof(float), QMX_CACHE_ALIGN);

    if (!defer_kv) {
        if (alloc_kv_cache_into_arena(model, &model->arena, &plan) != 0) {
            qmx_free(model);
            return -1;
        }
    }
    if (model->arena.failed) { qmx_free(model); return -1; }

    if (model->stream_mode) {
        s->stream_tile_cap   = plan.stream_tile_cap;
        s->stream_scales_buf = (float *)qmx_arena_alloc(&model->arena, (size_t)plan.stream_tile_cap * 32u, QMX_CACHE_ALIGN);
        s->stream_data_buf   = (uint8_t *)qmx_arena_alloc(&model->arena, (size_t)plan.stream_tile_cap * 512u, QMX_CACHE_ALIGN);
        s->stream_data_buf2  = plan.use_double_buf
                             ? (uint8_t *)qmx_arena_alloc(&model->arena, (size_t)plan.stream_tile_cap * 512u, QMX_CACHE_ALIGN)
                             : NULL;
        s->emb_cache_cap     = plan.emb_cache_cap;
        s->emb_cache_tokens  = (int32_t *)qmx_arena_alloc(&model->arena, (size_t)plan.emb_cache_cap * sizeof(int32_t), QMX_CACHE_ALIGN);
        s->emb_cache_lru     = (uint32_t *)qmx_arena_alloc(&model->arena, (size_t)plan.emb_cache_cap * sizeof(uint32_t), QMX_CACHE_ALIGN);
        s->emb_cache_vecs    = (float *)qmx_arena_alloc(&model->arena, (size_t)plan.emb_cache_cap * dim * sizeof(float), QMX_CACHE_ALIGN);
        if (!s->emb_cache_vecs || model->arena.failed) { qmx_free(model); return -1; }

        for (uint32_t i = 0; i < plan.emb_cache_cap; i++) {
            s->emb_cache_tokens[i] = -1;
            s->emb_cache_lru[i] = 0;
        }

        uint64_t pay_base = model->payload_offset_64;
        for (uint32_t i = 0; i < h->tensor_count; i++) {
            if (model->tensors[i].pin_priority == QMX_PIN_CRITICAL) {
                if (pin_tensor_from_reader(model, &model->reader, pay_base, model->arena.base_ptr,
                                           &model->tensors[i], &model->arena.offset, model->arena.capacity) != 0) {
                    qmx_free(model);
                    return -1;
                }
            }
        }

        if (plan.pin_all_scales_in_arena) {
            for (uint32_t i = 0; i < h->tensor_count; i++) {
                if (model->tensors[i].scales == NULL && model->tensors[i].quant_type != QMX_QUANT_FP32) {
                    if (pin_tensor_scales_from_reader(&model->reader, pay_base, model->arena.base_ptr,
                                                      &model->tensors[i], &model->arena.offset, model->arena.capacity) != 0) {
                        qmx_free(model);
                        return -1;
                    }
                }
            }
        }

#ifndef QMX_NO_MALLOC
        size_t reserved_kv = defer_kv ? plan.kv_cache_bytes : 0u;
        uint64_t used_ram64 = (uint64_t)model->arena.offset + (uint64_t)reserved_kv + 2048ULL;
        if (p.arena_buf == NULL && (uint64_t)p.max_ram_bytes > used_ram64) {
            size_t spare_budget = (size_t)((uint64_t)p.max_ram_bytes - (uint64_t)model->arena.offset - (uint64_t)reserved_kv);
            if (spare_budget > (~(size_t)0u) - QMX_CACHE_ALIGN) {
                spare_budget = (~(size_t)0u) - QMX_CACHE_ALIGN;
            }
            uint64_t unpinned_need64 = 0u;
            for (uint32_t i = 0; i < h->tensor_count; i++) {
                if (model->tensors[i].data == NULL) {
                    if (model->tensors[i].quant_type != QMX_QUANT_FP32 && model->tensors[i].scales == NULL) {
                        unpinned_need64 = ((unpinned_need64 + (uint64_t)(QMX_CACHE_ALIGN - 1u)) & ~(uint64_t)(QMX_CACHE_ALIGN - 1u))
                                        + qmx_matrix_scales_bytes_ex(model->tensors[i].rows, model->tensors[i].cols, model->tensors[i].quant_type);
                    }
                    unpinned_need64 = ((unpinned_need64 + (uint64_t)(QMX_CACHE_ALIGN - 1u)) & ~(uint64_t)(QMX_CACHE_ALIGN - 1u))
                                    + model->tensors[i].data_size;
                    if (unpinned_need64 > (uint64_t)spare_budget) {
                        unpinned_need64 = (uint64_t)spare_budget;
                        break;
                    }
                }
            }
            size_t unpinned_need = (size_t)unpinned_need64;
            if (unpinned_need > 0u && spare_budget > QMX_CACHE_ALIGN && spare_budget - QMX_CACHE_ALIGN > unpinned_need) {
                spare_budget = unpinned_need + QMX_CACHE_ALIGN;
            }
            model->pin_pool = (unpinned_need > 0u) ? (uint8_t *)malloc(spare_budget + QMX_CACHE_ALIGN) : NULL;
            if (model->pin_pool) {
                uintptr_t raw_addr = (uintptr_t)model->pin_pool;
                uintptr_t al_addr = (raw_addr + (QMX_CACHE_ALIGN - 1u)) & ~(uintptr_t)(QMX_CACHE_ALIGN - 1u);
                uint8_t *pin_base = (uint8_t *)al_addr;
                size_t pool_off = 0;
                for (uint8_t prio = QMX_PIN_LATENCY_SENS; prio <= QMX_PIN_STREAM_ONLY; prio++) {
                    for (uint32_t i = 0; i < h->tensor_count; i++) {
                        if (model->tensors[i].data == NULL && model->tensors[i].pin_priority == prio) {
                            (void)pin_tensor_from_reader(model, &model->reader, pay_base, pin_base,
                                                         &model->tensors[i], &pool_off, spare_budget);
                        }
                    }
                }
                model->pin_pool_size = pool_off;
            }
        }
#endif
    }

    init_rope_inv_freq(model);

#if !defined(QMX_NO_PLUGINS) && !defined(QMX_NO_MALLOC)
    if (p.accel && p.accel[0] != '\0' &&
        strcmp(p.accel, "off") != 0 && strcmp(p.accel, "none") != 0) {
        const QmxPluginDesc *plg = qmx_plugin_find_accel(p.accel);
        if (plg && plg->api.accel.vtable) {
            const QmxAccelVTable *vt = plg->api.accel.vtable;
            QmxAccelTensorView *tv = (QmxAccelTensorView *)calloc(h->tensor_count, sizeof(QmxAccelTensorView));
            QmxAccelLayerView  *lv = (QmxAccelLayerView *)calloc(h->num_layers, sizeof(QmxAccelLayerView));
            if (tv && lv) {
                for (uint32_t i = 0; i < h->tensor_count; i++) {
                    const QmxTensor *t = &model->tensors[i];
                    tv[i].layer_idx          = t->layer_idx;
                    tv[i].tensor_id          = t->tensor_id;
                    tv[i].quant_type         = t->quant_type;
                    tv[i].pin_priority       = t->pin_priority;
                    tv[i].reserved           = 0u;
                    tv[i].rows               = t->rows;
                    tv[i].cols               = t->cols;
                    tv[i].data               = t->data;
                    tv[i].data_size          = (size_t)t->data_size;
                    tv[i].scales             = t->scales;
                    tv[i].scales_size        = (size_t)qmx_matrix_scales_bytes_ex(t->rows, t->cols, t->quant_type);
                    tv[i].data_file_offset   = model->payload_offset_64 + t->data_offset;
                    tv[i].scales_file_offset = model->payload_offset_64 + t->scales_offset;
                }

                uint8_t def_rope_flags = ((h->flags & QMX_FLAG_ROPE_SPLIT_HALF) != 0u)
                                       ? QMX_ROPE_PROF_SPLIT_HALF : QMX_ROPE_PROF_INTERLEAVED;
                for (uint32_t l = 0u; l < h->num_layers; l++) {
                    if (model->layer_cfg) {
                        const QmxLayerCfg *lc = &model->layer_cfg[l];
                        lv[l].recipe_id       = lc->recipe_id;
                        lv[l].rope_profile_id = lc->rope_profile_id;
                        lv[l].is_kv_shared    = lc->is_kv_shared;
                        lv[l].rope_flags      = lc->rope_flags;
                        lv[l].kv_src_layer    = lc->kv_src_layer;
                        lv[l].head_dim        = lc->head_dim;
                        lv[l].rotary_dim      = lc->rotary_dim;
                        lv[l].num_kv_heads    = lc->num_kv_heads;
                        lv[l].q_dim           = lc->q_dim;
                        lv[l].kv_dim          = lc->kv_dim;
                        lv[l].inter_dim       = lc->inter_dim;
                        lv[l].swa_window      = lc->swa_window;
                        lv[l].layer_flags     = lc->layer_flags;
                    } else {
                        uint32_t sw = model->sliding_window;
                        if (sw > 0u && model->swa_pattern >= 2u && (((l + 1u) % (uint32_t)model->swa_pattern) == 0u)) {
                            sw = 0u;
                        }
                        lv[l].recipe_id       = 0u;
                        lv[l].rope_profile_id = 0u;
                        lv[l].is_kv_shared    = 0u;
                        lv[l].rope_flags      = def_rope_flags;
                        lv[l].kv_src_layer    = 0xFFFFu;
                        lv[l].head_dim        = (uint16_t)model->head_dim;
                        lv[l].rotary_dim      = (uint16_t)model->rotary_dim;
                        lv[l].num_kv_heads    = h->num_kv_heads;
                        lv[l].q_dim           = model->q_dim;
                        lv[l].kv_dim          = model->kv_dim;
                        lv[l].inter_dim       = h->intermediate_dim;
                        lv[l].swa_window      = sw;
                        lv[l].layer_flags     = 0u;
                    }
                }

                QmxAccelRecipeView rec_views[QMX_MAX_RECIPES];
                uint32_t n_rec = model->num_recipes ? (uint32_t)model->num_recipes : 1u;
                for (uint32_t r = 0u; r < n_rec && r < QMX_MAX_RECIPES; r++) {
                    rec_views[r].start = model->recipes[r].start;
                    rec_views[r].count = model->recipes[r].count;
                }

                QmxExtRopeProfile def_rp;
                memset(&def_rp, 0, sizeof(def_rp));
                def_rp.theta        = h->rope_theta;
                def_rp.scale_factor = (h->version >= QMX_VERSION_1_1 && h->rope_scale_factor > 0.0f) ? h->rope_scale_factor : 1.0f;
                def_rp.rotary_dim   = (uint16_t)model->rotary_dim;
                def_rp.scale_type   = (h->version >= QMX_VERSION_1_1) ? h->rope_scale_type : 0u;
                def_rp.flags        = def_rope_flags;
                def_rp.freq_dim     = (uint16_t)model->rotary_dim;

                QmxAccelModelViewV2 mv2;
                memset(&mv2, 0, sizeof(mv2));
                mv2.struct_size         = (uint32_t)sizeof(QmxAccelModelViewV2);
                mv2.base.struct_size    = (uint32_t)sizeof(QmxAccelModelView);
                mv2.base.header         = &model->header;
                mv2.base.recipe         = model->recipe;
                mv2.base.recipe_count   = h->recipe_count;
                mv2.base.tensors        = tv;
                mv2.base.tensor_count   = h->tensor_count;
                mv2.base.max_seq_len    = h->max_seq_len;
                mv2.base.head_dim       = model->head_dim;
                mv2.base.rotary_dim     = model->rotary_dim;
                mv2.base.q_dim          = model->q_dim;
                mv2.base.kv_dim         = model->kv_dim;
                mv2.base.kv_type        = (QmxKvType)model->kv_type;
                mv2.base.rope_inv_freq  = model->state.rope_inv_freq;
                mv2.base.rope_half_dim  = model->rotary_dim / 2u;
                mv2.base.reader         = model->stream_mode ? &model->reader : NULL;

                mv2.payload_base        = model->stream_mode ? NULL : model->payload_mem;
                mv2.payload_size        = model->stream_mode ? 0u : model->payload_mem_size;
                mv2.payload_file_offset = model->payload_offset_64;
                mv2.max_head_dim        = model->max_head_dim;
                mv2.max_rotary_dim      = model->max_rotary_dim;
                mv2.max_kv_dim          = model->max_kv_dim;
                mv2.att_buf_dim         = model->att_buf_dim;
                mv2.rope_stride         = (model->max_rotary_dim > 0u ? model->max_rotary_dim : model->rotary_dim) / 2u;
                mv2.num_rope_profiles   = model->has_rope_profiles ? (uint32_t)model->num_rope_profiles : 1u;
                mv2.rope_profiles       = model->has_rope_profiles ? model->rope_profiles : &def_rp;
                mv2.num_recipes         = n_rec;
                mv2.recipes             = rec_views;
                mv2.num_layers          = h->num_layers;
                mv2.layers              = lv;
                mv2.sliding_window      = model->sliding_window;
                mv2.swa_pattern         = model->swa_pattern;
                mv2.has_moe             = model->has_moe;
                mv2.has_ple             = model->has_ple;
                mv2.emb_scale           = model->emb_scale;
                mv2.logit_softcap       = model->logit_softcap;
                mv2.attn_softcap        = model->attn_softcap;
                mv2.moe_cfg             = model->moe_cfg;
                mv2.ple_cfg             = model->ple_cfg;
                mv2.arch_name           = model->has_model_meta ? model->model_meta.arch_name : NULL;

                QmxAccelHostOps hops;
                hops.struct_size    = (uint32_t)sizeof(QmxAccelHostOps);
                hops.exec_rope_attn = qmx_vm_accel_host_rope_attn;

                QmxAccelInstance inst = NULL;
                QmxAccelBindResult res;
                memset(&res, 0, sizeof(res));
                int v12_bind = (vt->api_version >= QMX_ACCEL_API_VERSION_1_2 && vt->bind_model_v2 != NULL);
                int bind_rc = v12_bind
                            ? vt->bind_model_v2(plg->plugin_ctx, &mv2, &hops, model, p.accel_opts, &inst, &res)
                            : vt->bind_model(plg->plugin_ctx, &mv2.base, &hops, model, p.accel_opts, &inst, &res);
                if (bind_rc == 0 && inst != NULL) {
                    if (res.struct_size == (uint32_t)sizeof(QmxAccelBindResult) &&
                        res.layer_begin <= res.layer_end && res.layer_end <= h->num_layers &&
                        (!model->has_critical_ext || v12_bind || (res.owns_matmul_only && vt->exec_matmul))) {
                        model->accel_vtable       = vt;
                        model->accel_plugin_ctx   = plg->plugin_ctx;
                        model->accel_inst         = inst;
                        model->accel_api_version  = vt->api_version;
                        model->accel_layer_begin  = res.layer_begin;
                        model->accel_layer_end    = res.layer_end;
                        model->accel_owns_kv      = res.owns_kv_cache ? 1u : 0u;
                        model->accel_owns_lm_head = (res.owns_lm_head && vt->exec_lm_head) ? 1u : 0u;
                        model->accel_owns_matmul  = (res.owns_matmul_only && vt->exec_matmul) ? 1u : 0u;
                        if (model->accel_owns_matmul) {
                            model->qkv_fuse_valid = 0u;
                            for (uint32_t r = 0u; r < QMX_MAX_RECIPES; r++) model->recipes[r].qkv_fuse_valid = 0u;
                            if (model->recipe_fuse) memset(model->recipe_fuse, 0, h->recipe_count);
                        }
                    } else if (vt->unbind_model) {
                        vt->unbind_model(plg->plugin_ctx, inst);
                    }
                }
            }
            free(lv);
            free(tv);
        }
    }

    if (defer_kv) {
        int gpu_owns_all_kv = (model->accel_inst != NULL && model->accel_owns_kv &&
                               model->accel_layer_begin == 0u && model->accel_layer_end == h->num_layers);
        if (gpu_owns_all_kv) {
            model->kv_cache_bytes = 0u;
        } else {
            uint64_t kv_cap64 = 0u;
            if (qmx_checked_add_u64((uint64_t)plan.kv_cache_bytes, 4ULL * (uint64_t)QMX_CACHE_ALIGN, &kv_cap64) != 0 ||
                kv_cap64 > (uint64_t)(~(size_t)0u) ||
                qmx_arena_init(&model->kv_arena, (size_t)kv_cap64) != 0 ||
                alloc_kv_cache_into_arena(model, &model->kv_arena, &plan) != 0) {
                qmx_free(model);
                return -1;
            }
        }
    }
#endif
    return 0;
}

static int qmx_verify_crc_header_bounds(const QmxHeader *h, uint64_t total_slice, uint64_t *out_end) {
    if (!h || total_slice < (uint64_t)sizeof(QmxHeader)) return -1;
    if (h->magic != QMX_MAGIC ||
        (h->version != QMX_VERSION_1_0 && h->version != QMX_VERSION_1_1 && h->version != QMX_VERSION_1_2)) {
        return -1;
    }
    if (h->header_crc32 != 0u) {
        QmxHeader tmp = *h;
        tmp.header_crc32 = 0u;
        if (qmx_crc32(&tmp, sizeof(QmxHeader)) != h->header_crc32) return -1;
    }
    int is_v11 = (h->version >= QMX_VERSION_1_1);
    uint64_t rec_sz = 0u, rec_end = 0u;
    uint64_t tdir_sz = 0u, tdir_end = 0u;
    uint64_t tok_off = is_v11
                     ? (((uint64_t)h->tokenizer_offset_hi << 32u) | (uint64_t)h->tokenizer_offset)
                     : (uint64_t)h->tokenizer_offset;
    uint64_t tok_end = 0u;
    uint64_t pay_off = is_v11
                     ? (((uint64_t)h->payload_offset_hi << 32u) | (uint64_t)h->payload_offset)
                     : (uint64_t)h->payload_offset;
    uint64_t pay_sz  = is_v11
                     ? (((uint64_t)h->payload_size_hi << 32u) | (uint64_t)h->payload_size)
                     : (uint64_t)h->payload_size;
    uint64_t pay_end = 0u;

    if (qmx_checked_mul_u64((uint64_t)h->recipe_count, (uint64_t)sizeof(QmxInstruction), &rec_sz) != 0 ||
        qmx_checked_add_u64((uint64_t)h->recipe_offset, rec_sz, &rec_end) != 0 ||
        qmx_checked_mul_u64((uint64_t)h->tensor_count, (uint64_t)sizeof(QmxTensorDesc), &tdir_sz) != 0 ||
        qmx_checked_add_u64((uint64_t)h->tensor_dir_offset, tdir_sz, &tdir_end) != 0 ||
        qmx_checked_add_u64(pay_off, pay_sz, &pay_end) != 0) {
        return -1;
    }
    if (h->tokenizer_size > 0u) {
        if (qmx_checked_add_u64(tok_off, (uint64_t)h->tokenizer_size, &tok_end) != 0) return -1;
    }
    uint64_t ext_end = 0u;
    if (h->version >= QMX_VERSION_1_2 && h->ext_blocks > 0u) {
        uint64_t ext_sz = (uint64_t)h->ext_blocks * 64u;
        if (qmx_checked_add_u64((uint64_t)h->ext_offset, ext_sz, &ext_end) != 0) return -1;
    }
    uint64_t end = (uint64_t)sizeof(QmxHeader);
    if (rec_end > end)  end = rec_end;
    if (tdir_end > end) end = tdir_end;
    if (tok_end > end)  end = tok_end;
    if (ext_end > end)  end = ext_end;
    if (pay_end > end)  end = pay_end;
    if (end > total_slice) return -1;
    *out_end = end;
    return 0;
}

int qmx_verify_crc_reader(const QmxReader *reader, uint32_t *out_stored, uint32_t *out_calc) {
    if (out_stored) *out_stored = 0u;
    if (out_calc)   *out_calc   = 0u;
    if (!reader || !reader->read || reader->size < (uint64_t)sizeof(QmxHeader)) return -1;

    QmxHeader h;
    if (reader->read(reader->ctx, 0u, &h, sizeof(QmxHeader)) != 0) return -1;

    uint64_t cart_end = 0u;
    if (qmx_verify_crc_header_bounds(&h, reader->size, &cart_end) != 0) return -1;

    if (out_stored) *out_stored = h.file_crc32;
    if (h.file_crc32 == 0u) return 1;

#if defined(QMX_NO_MALLOC) || defined(__DJGPP__)
    uint8_t buf[512];
#else
    uint8_t buf[4096];
#endif
    uint32_t crc = 0xFFFFFFFFu;
    uint64_t pos = (uint64_t)sizeof(QmxHeader);
    while (pos < cart_end) {
        uint64_t rem = cart_end - pos;
        size_t chunk = (rem > (uint64_t)sizeof(buf)) ? sizeof(buf) : (size_t)rem;
        if (reader->read(reader->ctx, pos, buf, chunk) != 0) return -1;
        crc = qmx_crc32_update(crc, buf, chunk);
        pos += (uint64_t)chunk;
    }
    crc = ~crc;
    if (out_calc) *out_calc = crc;
    return (crc == h.file_crc32) ? 0 : -1;
}

int qmx_verify_crc_memory(const void *cartridge_mem, size_t cartridge_size,
                          uint32_t *out_stored, uint32_t *out_calc) {
    if (out_stored) *out_stored = 0u;
    if (out_calc)   *out_calc   = 0u;
    if (!cartridge_mem || cartridge_size < sizeof(QmxHeader)) return -1;

    QmxHeader h;
    memcpy(&h, cartridge_mem, sizeof(QmxHeader));

    uint64_t cart_end = 0u;
    if (qmx_verify_crc_header_bounds(&h, (uint64_t)cartridge_size, &cart_end) != 0) return -1;

    if (out_stored) *out_stored = h.file_crc32;
    if (h.file_crc32 == 0u) return 1;

    const uint8_t *base = (const uint8_t *)cartridge_mem;
    uint32_t crc = qmx_crc32(base + sizeof(QmxHeader), (size_t)(cart_end - (uint64_t)sizeof(QmxHeader)));
    if (out_calc) *out_calc = crc;
    return (crc == h.file_crc32) ? 0 : -1;
}

int qmx_load_from_reader(QmxModel *model, QmxReader reader, const QmxLoadParams *params) {
    if (!model || !reader.read || reader.size < sizeof(QmxHeader)) {
        if (reader.close) reader.close(reader.ctx);
        return -1;
    }
    QmxSource src;
    memset(&src, 0, sizeof(src));
    src.reader      = reader;
    src.total_slice = reader.size;
    int rc = qmx_load_internal(model, &src, params);
    if (src.reader.close) {
        src.reader.close(src.reader.ctx);
    }
    return rc;
}

int qmx_load_from_memory_ex(QmxModel *model, const void *cartridge_mem, size_t cartridge_size,
                            const QmxLoadParams *params) {
    if (!model || !cartridge_mem || cartridge_size < sizeof(QmxHeader)) return -1;
    QmxSource src;
    memset(&src, 0, sizeof(src));
    src.mem         = (const uint8_t *)cartridge_mem;
    src.total_slice = (uint64_t)cartridge_size;
    return qmx_load_internal(model, &src, params);
}

int qmx_load_from_memory(QmxModel *model, const void *cartridge_mem, size_t cartridge_size,
                         uint32_t override_max_seq, QmxBackend backend, int kv_mode) {
    QmxLoadParams p = qmx_load_params_default();
    p.override_max_seq = override_max_seq;
    p.backend          = backend;
    p.kv_type          = (QmxKvType)qmx_normalize_kv_type(kv_mode);
    return qmx_load_from_memory_ex(model, cartridge_mem, cartridge_size, &p);
}

#ifndef QMX_NO_STDIO

typedef struct {
    FILE    *fp;
    uint64_t base_offset;
    uint64_t size;
    uint64_t cur_pos;
    int      pos_valid;
    int      has_native_io;
#if QMX_HAS_PREAD
    int      fd;
#elif QMX_HAS_WIN32_PREAD
    HANDLE   hfile;
    HANDLE   ev_pool[QMX_WIN32_EV_POOL];
    volatile LONG ev_mask;
#endif
} QmxFileReaderCtx;

#if QMX_HAS_WIN32_PREAD
static int qmx_win32_acquire_ev(QmxFileReaderCtx *fc, HANDLE *out_ev) {
    for (int tries = 0; tries < 64; tries++) {
        LONG old_m = InterlockedCompareExchange(&fc->ev_mask, 0, 0);
        uint32_t avail = ~(uint32_t)old_m;
        if (avail == 0u) break;
        int idx = 0;
        while (idx < QMX_WIN32_EV_POOL && ((avail >> idx) & 1u) == 0u) idx++;
        if (idx < QMX_WIN32_EV_POOL) {
            LONG new_m = (LONG)((uint32_t)old_m | (1u << idx));
            if (InterlockedCompareExchange(&fc->ev_mask, new_m, old_m) == old_m) {
                *out_ev = fc->ev_pool[idx];
                return idx;
            }
        }
    }
    return -1;
}

static void qmx_win32_release_ev(QmxFileReaderCtx *fc, int idx) {
    uint32_t bit = 1u << idx;
    for (;;) {
        LONG old_m = InterlockedCompareExchange(&fc->ev_mask, 0, 0);
        LONG new_m = (LONG)((uint32_t)old_m & ~bit);
        if (InterlockedCompareExchange(&fc->ev_mask, new_m, old_m) == old_m) break;
    }
}
#endif

static int qmx_file_reader_read(void *ctx, uint64_t offset, void *dst, size_t size) {
    QmxFileReaderCtx *fc = (QmxFileReaderCtx *)ctx;
    if (!fc) return -1;
    if (!qmx_range_valid64(offset, (uint64_t)size, fc->size)) return -1;
    if (size == 0u) return 0;
    uint64_t abs_off = fc->base_offset + offset;

#if QMX_HAS_PREAD
    if (fc->has_native_io) {
        uint8_t *out_p = (uint8_t *)dst;
        size_t rem = size;
        uint64_t cur = abs_off;
        while (rem > 0u) {
            ssize_t got = pread(fc->fd, out_p, rem, (off_t)cur);
            if (got < 0) {
                if (errno == EINTR) continue;
                return -1;
            }
            if (got == 0) return -1;
            out_p += (size_t)got;
            cur   += (uint64_t)got;
            rem   -= (size_t)got;
        }
        return 0;
    }
#elif QMX_HAS_WIN32_PREAD
    if (fc->has_native_io) {
        HANDLE ev = NULL;
        int ev_idx = qmx_win32_acquire_ev(fc, &ev);
        int temp_ev = 0;
        if (ev_idx < 0) {
            ev = CreateEventA(NULL, TRUE, FALSE, NULL);
            if (!ev) return -1;
            temp_ev = 1;
        }
        uint8_t *out_p = (uint8_t *)dst;
        size_t rem = size;
        uint64_t cur = abs_off;
        int rc = 0;
        while (rem > 0u) {
            DWORD want = (rem > 0x40000000u) ? (DWORD)0x40000000u : (DWORD)rem;
            OVERLAPPED ov;
            memset(&ov, 0, sizeof(ov));
            ov.Offset     = (DWORD)(cur & 0xFFFFFFFFULL);
            ov.OffsetHigh = (DWORD)(cur >> 32);
            ov.hEvent     = ev;
            DWORD nread = 0;
            BOOL ok = ReadFile(fc->hfile, out_p, want, &nread, &ov);
            if (!ok) {
                if (GetLastError() == ERROR_IO_PENDING) {
                    ok = GetOverlappedResult(fc->hfile, &ov, &nread, TRUE);
                }
            }
            if (!ok || nread == 0u) {
                rc = -1;
                break;
            }
            out_p += (size_t)nread;
            cur   += (uint64_t)nread;
            rem   -= (size_t)nread;
        }
        if (temp_ev) CloseHandle(ev);
        else qmx_win32_release_ev(fc, ev_idx);
        return rc;
    }
#endif

    if (!fc->fp) return -1;
    if (!fc->pos_valid || fc->cur_pos != abs_off) {
        if (qmx_fseek64(fc->fp, (int64_t)abs_off, SEEK_SET) != 0) {
            fc->pos_valid = 0;
            return -1;
        }
        fc->cur_pos = abs_off;
        fc->pos_valid = 1;
    }
    if (fread(dst, 1, size, fc->fp) != size) {
        fc->pos_valid = 0;
        return -1;
    }
    fc->cur_pos += (uint64_t)size;
    return 0;
}

static void qmx_file_reader_close(void *ctx) {
    QmxFileReaderCtx *fc = (QmxFileReaderCtx *)ctx;
    if (!fc) return;
#if QMX_HAS_PREAD
    if (fc->has_native_io && fc->fd >= 0) {
        close(fc->fd);
        fc->fd = -1;
        fc->has_native_io = 0;
    }
#elif QMX_HAS_WIN32_PREAD
    if (fc->has_native_io) {
        if (fc->hfile && fc->hfile != INVALID_HANDLE_VALUE) {
            CloseHandle(fc->hfile);
            fc->hfile = INVALID_HANDLE_VALUE;
        }
        for (int i = 0; i < QMX_WIN32_EV_POOL; i++) {
            if (fc->ev_pool[i]) {
                CloseHandle(fc->ev_pool[i]);
                fc->ev_pool[i] = NULL;
            }
        }
        fc->has_native_io = 0;
    }
#endif
    if (fc->fp) fclose(fc->fp);
#ifndef QMX_NO_MALLOC
    free(fc);
#endif
}

int qmx_verify_crc_file(const char *path, uint64_t base_offset, uint64_t slice_size,
                        uint32_t *out_stored, uint32_t *out_calc) {
    if (out_stored) *out_stored = 0u;
    if (out_calc)   *out_calc   = 0u;
    if (!path) return -1;

    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    int64_t fsz = qmx_file_size64(f);
    if (fsz < 0 || !qmx_range_valid64(base_offset, (uint64_t)sizeof(QmxHeader), (uint64_t)fsz)) {
        fclose(f);
        return -1;
    }

    uint64_t total_slice = (slice_size > 0u && qmx_range_valid64(base_offset, slice_size, (uint64_t)fsz))
                         ? slice_size
                         : ((uint64_t)fsz - base_offset);

    QmxFileReaderCtx fc;
    memset(&fc, 0, sizeof(fc));
    fc.fp          = f;
    fc.base_offset = base_offset;
    fc.size        = total_slice;
    fc.pos_valid   = 0;

    QmxReader rd;
    rd.read  = qmx_file_reader_read;
    rd.close = NULL;
    rd.ctx   = &fc;
    rd.size  = total_slice;

    int rc = qmx_verify_crc_reader(&rd, out_stored, out_calc);
    fclose(f);
    return rc;
}

int qmx_load_ex(QmxModel *model, const char *path, uint64_t base_offset, uint64_t slice_size,
                const QmxLoadParams *params) {
#ifdef QMX_NO_MALLOC
    (void)model; (void)path; (void)base_offset; (void)slice_size; (void)params;
    return -1;
#else
    if (!model || !path) return -1;
    QmxLoadParams p = params ? *params : qmx_load_params_default();
    FILE *f = fopen(path, "rb");
    if (!f) return -1;

    size_t init_vbuf = 65536u;
    if (p.max_ram_bytes > 0u && p.max_ram_bytes <= 65536u) {
        init_vbuf = 4096u;
    } else if (p.max_ram_bytes > 0u && p.max_ram_bytes <= 262144u) {
        init_vbuf = 16384u;
    } else if (p.max_ram_bytes >= 16u * 1024u * 1024u) {
        init_vbuf = 1048576u;
    }
    setvbuf(f, NULL, _IOFBF, init_vbuf);

    int64_t fsz = qmx_file_size64(f);
    if (fsz < 0 || !qmx_range_valid64(base_offset, (uint64_t)sizeof(QmxHeader), (uint64_t)fsz)) {
        fclose(f);
        return -1;
    }

    uint64_t total_slice = (slice_size > 0u && qmx_range_valid64(base_offset, slice_size, (uint64_t)fsz))
                         ? slice_size
                         : ((uint64_t)fsz - base_offset);

    QmxFileReaderCtx *fc = (QmxFileReaderCtx *)calloc(1, sizeof(QmxFileReaderCtx));
    if (!fc) {
        fclose(f);
        return -1;
    }
    fc->fp          = f;
    fc->base_offset = base_offset;
    fc->size        = total_slice;
    fc->pos_valid   = 0;

    QmxSource src;
    memset(&src, 0, sizeof(src));
    src.reader.read      = qmx_file_reader_read;
    src.reader.close     = qmx_file_reader_close;
    src.reader.ctx       = fc;
    src.reader.size      = total_slice;
    src.total_slice      = total_slice;
    src.mmap_path        = path;
    src.mmap_base_offset = base_offset;

    int rc = qmx_load_internal(model, &src, &p);
    if (src.reader.close) {
        src.reader.close(src.reader.ctx);
    }

    if (rc == 0 && model->stream_mode && model->reader.read == qmx_file_reader_read && model->reader.ctx != NULL) {
        QmxFileReaderCtx *active_fc = (QmxFileReaderCtx *)model->reader.ctx;
        int upgraded = 0;
#if QMX_HAS_PREAD
        int fd = open(path, O_RDONLY);
        if (fd >= 0) {
#if defined(POSIX_FADV_SEQUENTIAL) && !defined(__APPLE__)
            (void)posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif
            active_fc->fd = fd;
            active_fc->has_native_io = 1;
            if (active_fc->fp) {
                fclose(active_fc->fp);
                active_fc->fp = NULL;
            }
            model->reader_thread_safe = 1;
            upgraded = 1;
        }
#elif QMX_HAS_WIN32_PREAD
        HANDLE hf = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
                                FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED | FILE_FLAG_SEQUENTIAL_SCAN,
                                NULL);
        if (hf != INVALID_HANDLE_VALUE) {
            int ev_ok = 1;
            for (int ei = 0; ei < QMX_WIN32_EV_POOL; ei++) {
                active_fc->ev_pool[ei] = CreateEventA(NULL, TRUE, FALSE, NULL);
                if (!active_fc->ev_pool[ei]) {
                    ev_ok = 0;
                    break;
                }
            }
            if (ev_ok) {
                active_fc->hfile = hf;
                active_fc->ev_mask = 0;
                active_fc->has_native_io = 1;
                if (active_fc->fp) {
                    fclose(active_fc->fp);
                    active_fc->fp = NULL;
                }
                model->reader_thread_safe = 1;
                upgraded = 1;
            } else {
                for (int ei = 0; ei < QMX_WIN32_EV_POOL; ei++) {
                    if (active_fc->ev_pool[ei]) {
                        CloseHandle(active_fc->ev_pool[ei]);
                        active_fc->ev_pool[ei] = NULL;
                    }
                }
                CloseHandle(hf);
            }
        }
#endif
        if (!upgraded && model->state.stream_tile_cap >= 2048u && init_vbuf < 1048576u) {
            FILE *f2 = fopen(path, "rb");
            if (f2) {
                setvbuf(f2, NULL, _IOFBF, 1048576u);
                if (active_fc->fp) fclose(active_fc->fp);
                active_fc->fp = f2;
                active_fc->pos_valid = 0;
            }
        }
    }
    return rc;
#endif
}

int qmx_load(QmxModel *model, const char *path, uint32_t override_max_seq,
             QmxBackend backend, int kv_mode, int force_stream, size_t max_ram_bytes) {
    return qmx_load_from_offset(model, path, 0u, 0u, override_max_seq, backend, kv_mode, force_stream, max_ram_bytes);
}

int qmx_load_from_offset(QmxModel *model, const char *path, uint64_t base_offset, uint64_t slice_size,
                         uint32_t override_max_seq, QmxBackend backend,
                         int kv_mode, int force_stream, size_t max_ram_bytes) {
    QmxLoadParams p = qmx_load_params_default();
    p.override_max_seq = override_max_seq;
    p.backend          = backend;
    p.kv_type          = (QmxKvType)qmx_normalize_kv_type(kv_mode);
    p.force_stream     = force_stream;
    p.max_ram_bytes    = max_ram_bytes;
    return qmx_load_ex(model, path, base_offset, slice_size, &p);
}

#endif

void qmx_get_model_info(const QmxModel *model, QmxModelInfo *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!model) return;
    out->hidden_dim       = model->header.hidden_dim;
    out->intermediate_dim = model->header.intermediate_dim;
    out->num_layers       = model->header.num_layers;
    out->num_heads        = model->header.num_heads;
    out->num_kv_heads     = model->header.num_kv_heads;
    out->head_dim         = model->head_dim;
    out->rotary_dim       = model->rotary_dim;
    out->vocab_size       = model->header.vocab_size;
    out->max_seq_len      = model->header.max_seq_len;
    out->orig_max_seq_len = model->orig_max_seq_len;
    out->sliding_window   = model->sliding_window;
    out->primary_quant    = model->header.primary_quant;
    out->kv_type          = (QmxKvType)model->kv_type;
    out->backend          = model->backend;
    out->backend_name     = qmx_backend_name(model->backend);
    out->stream_mode      = model->stream_mode;
    out->is_mmap          = model->is_mmap;
    out->is_xip           = model->is_xip;
    out->tensor_count     = model->header.tensor_count;
    out->tokenizer_offset = (model->header.version >= QMX_VERSION_1_1)
                          ? (((uint64_t)model->header.tokenizer_offset_hi << 32u) | (uint64_t)model->header.tokenizer_offset)
                          : (uint64_t)model->header.tokenizer_offset;
    out->tokenizer_size   = (uint64_t)model->header.tokenizer_size;
    out->num_threads      = model->num_threads;
    if (model->has_model_meta) {
        strncpy(out->arch_name, model->model_meta.arch_name, sizeof(out->arch_name) - 1u);
        out->arch_name[sizeof(out->arch_name) - 1u] = '\0';
        out->chat_template_hint = model->model_meta.chat_template_hint;
    }
}

void qmx_get_stats(const QmxModel *model, QmxStats *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!model) return;
    size_t kv_bytes = model->kv_cache_bytes;
    out->arena_used        = model->arena.offset
#ifndef QMX_NO_MALLOC
                           + model->kv_arena.offset
#endif
                           ;
    out->arena_capacity    = model->arena.capacity
#ifndef QMX_NO_MALLOC
                           + model->kv_arena.capacity
#endif
                           ;
    out->kv_cache_bytes    = kv_bytes;
    out->pin_pool_bytes    = model->pin_pool_size;
    out->pinned_tensors    = model->pinned_tensors;
    out->tensor_count      = model->header.tensor_count;
    out->disk_reads        = model->disk_reads;
    out->disk_bytes_read   = model->disk_bytes_read;
    out->emb_cache_hits    = model->emb_cache_hits;
    out->emb_cache_misses  = model->emb_cache_misses;
    out->last_stream_layer = model->last_stream_layer;
}

void qmx_reset_stats(QmxModel *model) {
    if (!model) return;
    model->disk_reads        = 0u;
    model->disk_bytes_read   = 0u;
    model->emb_cache_hits    = 0u;
    model->emb_cache_misses  = 0u;
    model->last_stream_layer = -1;
}

void qmx_accel_format_status(const QmxModel *model, char *dst, size_t dst_cap) {
    if (!dst || dst_cap == 0u) return;
    dst[0] = '\0';
#if !defined(QMX_NO_PLUGINS) && !defined(QMX_NO_MALLOC)
    if (model && model->accel_inst && model->accel_vtable) {
        const QmxAccelVTable *avt = (const QmxAccelVTable *)model->accel_vtable;
        if (avt->format_status) {
            avt->format_status(model->accel_plugin_ctx, model->accel_inst, dst, dst_cap);
        }
    }
#else
    (void)model;
#endif
}

int qmx_accel_kv_truncate(QmxModel *model, int new_len) {
#if !defined(QMX_NO_PLUGINS) && !defined(QMX_NO_MALLOC)
    if (model && model->accel_inst && model->accel_vtable && model->accel_owns_kv) {
        const QmxAccelVTable *avt = (const QmxAccelVTable *)model->accel_vtable;
        if (avt->kv_truncate) {
            return avt->kv_truncate(model->accel_plugin_ctx, model->accel_inst, new_len);
        }
    }
#else
    (void)model; (void)new_len;
#endif
    return 0;
}

void qmx_free(QmxModel *model) {
    if (!model) return;
#if !defined(QMX_NO_PLUGINS) && !defined(QMX_NO_MALLOC)
    if (model->accel_inst && model->accel_vtable) {
        const QmxAccelVTable *avt = (const QmxAccelVTable *)model->accel_vtable;
        if (avt->unbind_model) avt->unbind_model(model->accel_plugin_ctx, model->accel_inst);
    }
    model->accel_inst       = NULL;
    model->accel_vtable     = NULL;
    model->accel_plugin_ctx = NULL;
    if (model->accel_x_buf) {
        free(model->accel_x_buf);
        model->accel_x_buf = NULL;
        model->accel_x_cap = 0u;
    }
#endif
    if (model->pool) {
        qmx_pool_destroy(model->pool);
        model->pool = NULL;
    }
#ifndef QMX_NO_MALLOC
    if (model->batch_ws) {
        free(model->batch_ws);
        model->batch_ws = NULL;
        model->batch_ws_cap = 0;
    }
    if (model->ple_batch_ws) {
        free(model->ple_batch_ws);
        model->ple_batch_ws = NULL;
        model->ple_batch_cap = 0u;
    }
#endif
    qmx_arena_free(&model->arena);
#ifndef QMX_NO_MALLOC
    qmx_arena_free(&model->kv_arena);
    if (model->pin_pool) {
        free(model->pin_pool);
        model->pin_pool = NULL;
    }
#endif
    if (model->reader.close) {
        model->reader.close(model->reader.ctx);
    }
    memset(&model->reader, 0, sizeof(model->reader));
    if (model->payload_mem && !model->is_xip) {
#if QMX_HAS_WIN32_MMAP
        if (model->is_mmap) UnmapViewOfFile(model->payload_map_base ? model->payload_map_base : model->payload_mem);
#ifndef QMX_NO_MALLOC
        else free(model->payload_mem);
#endif
#elif QMX_HAS_MMAP
        if (model->is_mmap) munmap(model->payload_map_base ? model->payload_map_base : model->payload_mem, model->payload_mem_size);
#ifndef QMX_NO_MALLOC
        else free(model->payload_mem);
#endif
#elif !defined(QMX_NO_MALLOC)
        free(model->payload_mem);
#endif
    }
    model->payload_mem = NULL;
    model->payload_map_base = NULL;
}
