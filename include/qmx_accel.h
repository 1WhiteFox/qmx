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

#define QMX_ACCEL_API_VERSION     0x00010000u
#define QMX_ACCEL_API_VERSION_1_2 0x00010200u

typedef void *QmxAccelInstance;

typedef struct {
    uint16_t    layer_idx;          /* 0xFFFF for global tensors (tok_emb, rms_final, lm_head, ple_*) */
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

/* Immutable ABI v1.0 / v1.1 ModelView (kept untouched for binary compatibility) */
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

/* ABI v1.2 per-recipe slice inside base.recipe */
typedef struct {
    uint16_t start;
    uint16_t count;
} QmxAccelRecipeView;

/* ABI v1.2 resolved per-layer topology (always length == header->num_layers) */
typedef struct {
    uint8_t  recipe_id;
    uint8_t  rope_profile_id;
    uint8_t  is_kv_shared;
    uint8_t  rope_flags;            /* QMX_ROPE_PROF_* */
    uint16_t kv_src_layer;          /* 0xFFFF if layer owns its KV cache */
    uint16_t head_dim;
    uint16_t rotary_dim;
    uint16_t num_kv_heads;
    uint32_t q_dim;
    uint32_t kv_dim;
    uint32_t inter_dim;
    uint32_t swa_window;
    uint32_t layer_flags;
} QmxAccelLayerView;

/* ABI v1.2 extended ModelView (MoE, Gemma 4 PLE/p-RoPE/Shared KV, UMA payload_base) */
typedef struct {
    uint32_t                  struct_size;
    QmxAccelModelView         base;
    const void               *payload_base;       /* Non-NULL in RAM/mmap/XIP mode (UMA Zero-Copy) */
    size_t                    payload_size;
    uint64_t                  payload_file_offset;
    uint32_t                  max_head_dim;
    uint32_t                  max_rotary_dim;
    uint32_t                  max_kv_dim;
    uint32_t                  att_buf_dim;
    uint32_t                  rope_stride;        /* Floats per RoPE profile in base.rope_inv_freq */
    uint32_t                  num_rope_profiles;
    const QmxExtRopeProfile  *rope_profiles;
    uint32_t                  num_recipes;
    const QmxAccelRecipeView *recipes;
    uint32_t                  num_layers;
    const QmxAccelLayerView  *layers;
    uint32_t                  sliding_window;
    uint8_t                   swa_pattern;
    uint8_t                   has_moe;
    uint8_t                   has_ple;
    uint8_t                   reserved;
    float                     emb_scale;
    float                     logit_softcap;
    float                     attn_softcap;
    QmxExtMoEConfig           moe_cfg;
    QmxExtPleConfig           ple_cfg;
    const char               *arch_name;
} QmxAccelModelViewV2;

/* Device enumeration record for probe_devices() (CLI / Web UI) */
typedef struct {
    char     name[96];
    char     backend[24];           /* e.g. "vulkan", "d3d11", "opencl", "gl2", "d3d9", "cpu" */
    uint8_t  tier;                  /* 0=Fragment, 1=BasicCompute, 2=ModernCompute, 3=NPU */
    uint8_t  is_unified;            /* 1 if Unified Memory (iGPU / SoC) */
    uint16_t device_index;
    uint64_t vram_total_bytes;
    uint64_t vram_avail_bytes;
} QmxAccelDeviceInfo;

typedef struct {
    uint32_t struct_size;
    /* Optional callback for Tier-0 / hybrid accelerators:
     * runs per-layer QMX RoPE (incl. p-RoPE/YaRN/Llama3) + CPU KV-cache write + FlashAttention.
     * q_batch: [batch_size * layer.q_dim], k_batch/v_batch: [batch_size * layer.kv_dim] (NULL allowed if shared KV),
     * attn_out_batch: [batch_size * layer.q_dim].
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
    uint32_t api_version; /* QMX_ACCEL_API_VERSION or QMX_ACCEL_API_VERSION_1_2 */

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

    /* --- ABI v1.2 extensions (valid when api_version >= QMX_ACCEL_API_VERSION_1_2) --- */
    int (*bind_model_v2)(void *plugin_ctx,
                         const QmxAccelModelViewV2 *mv2,
                         const QmxAccelHostOps     *host_ops,
                         void                      *host_ctx,
                         const char                *opts,
                         QmxAccelInstance          *out_inst,
                         QmxAccelBindResult        *out_res);

    int (*exec_layers_v2)(void *plugin_ctx,
                          QmxAccelInstance inst,
                          uint32_t layer_begin,
                          uint32_t layer_end,
                          float *x_io,
                          const float *ple_io, /* Contiguous [batch_size][num_layers][ple_dim] or NULL */
                          int batch_size,
                          int base_pos,
                          int keep_on_device);

    int (*probe_devices)(void *plugin_ctx,
                         QmxAccelDeviceInfo *out_devs,
                         int max_devs);
} QmxAccelVTable;

#define QMX_ACCEL_VTABLE_SIZE_1_0 ((uint32_t)offsetof(QmxAccelVTable, bind_model_v2))

#ifdef __cplusplus
}
#endif

#endif
