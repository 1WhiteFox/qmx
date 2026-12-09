/*
 * Copyright 2026 1WhiteFox
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef QMX_ACCEL_H
#define QMX_ACCEL_H

#include "qmx.h"

#ifdef __cplusplus
extern "C" {
#endif

#define QMX_ACCEL_API_VERSION 0x00010000u

typedef void *QmxAccelInstance;

typedef struct {
    uint16_t    layer_idx;          /* 0xFFFF for global tensors (tok_emb, rms_final, lm_head) */
    uint16_t    tensor_id;          /* QmxTensorId */
    uint8_t     quant_type;         /* QmxQuantType */
    uint8_t     pin_priority;       /* QMX_PIN_* */
    uint16_t    reserved;
    uint32_t    rows;
    uint32_t    cols;
    const void *data;               /* NULL in STREAM mode -> read via model_view->reader */
    size_t      data_size;
    const void *scales;             /* NULL for FP32 or unpinned STREAM tensors */
    size_t      scales_size;
    uint64_t    data_file_offset;   /* Absolute byte offset in cartridge */
    uint64_t    scales_file_offset; /* Absolute byte offset in cartridge */
} QmxAccelTensorView;

typedef struct {
    uint32_t                  struct_size;
    const QmxHeader          *header;
    const QmxInstruction     *recipe;
    uint32_t                  recipe_count;
    const QmxAccelTensorView *tensors;
    uint32_t                  tensor_count;
    uint32_t                  max_seq_len;
    uint32_t                  head_dim;
    uint32_t                  rotary_dim;
    uint32_t                  q_dim;
    uint32_t                  kv_dim;
    QmxKvType                 kv_type;
    const float              *rope_inv_freq;
    uint32_t                  rope_half_dim;
    const QmxReader          *reader; /* Non-NULL in STREAM mode */
} QmxAccelModelView;

typedef struct {
    uint32_t struct_size;
    /* Optional callback for Tier-0 / hybrid accelerators:
     * runs QMX RoPE (incl. YaRN/Llama3) + CPU KV-cache write + FlashAttention (GQA/SWA/softcap).
     * q_batch: [batch_size * q_dim], k_batch/v_batch: [batch_size * kv_dim],
     * attn_out_batch: [batch_size * q_dim].
     */
    int (*exec_rope_attn)(void *host_ctx,
                          uint32_t layer_idx,
                          float *q_batch,
                          float *k_batch,
                          float *v_batch,
                          float *attn_out_batch,
                          int batch_size,
                          int base_pos);
} QmxAccelHostOps;

typedef struct {
    uint32_t struct_size;
    uint32_t layer_begin;      /* Inclusive: [layer_begin .. layer_end) offloaded to accel */
    uint32_t layer_end;        /* Exclusive */
    uint8_t  owns_kv_cache;    /* 1 if accel stores KV for [layer_begin..layer_end) on device */
    uint8_t  owns_lm_head;     /* 1 if accel executes rms_final + lm_head + logit_softcap */
    uint8_t  owns_matmul_only; /* 1 if accel intercepts per-op MATMUL instead of full layers */
    uint8_t  reserved;
} QmxAccelBindResult;

typedef struct QmxAccelVTable {
    uint32_t struct_size;
    uint32_t api_version; /* QMX_ACCEL_API_VERSION */

    int (*bind_model)(void *plugin_ctx,
                      const QmxAccelModelView *model_view,
                      const QmxAccelHostOps   *host_ops,
                      void                    *host_ctx,
                      const char              *opts,
                      QmxAccelInstance        *out_inst,
                      QmxAccelBindResult      *out_res);

    void (*unbind_model)(void *plugin_ctx, QmxAccelInstance inst);

    int (*exec_layers)(void *plugin_ctx,
                       QmxAccelInstance inst,
                       uint32_t layer_begin,
                       uint32_t layer_end,
                       float *x_io,
                       int batch_size,
                       int base_pos,
                       int keep_on_device);

    int (*exec_lm_head)(void *plugin_ctx,
                        QmxAccelInstance inst,
                        const float *x_host_or_null,
                        int token_index_in_batch,
                        float *out_logits);

    int (*exec_matmul)(void *plugin_ctx,
                       QmxAccelInstance inst,
                       uint32_t tensor_idx,
                       const float *x_f32,
                       float *out_f32,
                       int batch_size,
                       int accumulate);

    int (*kv_shift)(void *plugin_ctx,
                    QmxAccelInstance inst,
                    int cur_pos,
                    int shift,
                    int sink_count);

    int (*kv_truncate)(void *plugin_ctx,
                       QmxAccelInstance inst,
                       int new_len);

    void (*format_status)(void *plugin_ctx,
                          QmxAccelInstance inst,
                          char *dst,
                          size_t dst_cap);
} QmxAccelVTable;

#ifdef __cplusplus
}
#endif

#endif
