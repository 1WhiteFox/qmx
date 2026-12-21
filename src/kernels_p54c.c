/*
 * Copyright 2026 1WhiteFox
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../include/qmx_kernels.h"

#if defined(QMX_ENABLE_BACKEND_P54C)

static void p54c_prepare_act(const float * QMX_RESTRICT x,
                             int8_t      * QMX_RESTRICT xq,
                             int16_t     * QMX_RESTRICT xq16,
                             float       * QMX_RESTRICT x_scales,
                             uint32_t cols) {
    (void)xq16;
    qmx_quantize_activations_q8(x, xq, x_scales, cols);
}

static void p54c_build_bin_lut(const int8_t * QMX_RESTRICT xp, int16_t lut[8][16]) {
    for (uint32_t g = 0u; g < 8u; g++) {
        int16_t x0 = (int16_t)xp[g * 4u + 0u];
        int16_t x1 = (int16_t)xp[g * 4u + 1u];
        int16_t x2 = (int16_t)xp[g * 4u + 2u];
        int16_t x3 = (int16_t)xp[g * 4u + 3u];
        int16_t *t = lut[g];
        t[0]  = (int16_t)(-x0 - x1 - x2 - x3);
        t[1]  = (int16_t)( x0 - x1 - x2 - x3);
        t[2]  = (int16_t)(-x0 + x1 - x2 - x3);
        t[3]  = (int16_t)( x0 + x1 - x2 - x3);
        t[4]  = (int16_t)(-x0 - x1 + x2 - x3);
        t[5]  = (int16_t)( x0 - x1 + x2 - x3);
        t[6]  = (int16_t)(-x0 + x1 + x2 - x3);
        t[7]  = (int16_t)( x0 + x1 + x2 - x3);
        t[8]  = (int16_t)(-x0 - x1 - x2 + x3);
        t[9]  = (int16_t)( x0 - x1 - x2 + x3);
        t[10] = (int16_t)(-x0 + x1 - x2 + x3);
        t[11] = (int16_t)( x0 + x1 - x2 + x3);
        t[12] = (int16_t)(-x0 - x1 + x2 + x3);
        t[13] = (int16_t)( x0 - x1 + x2 + x3);
        t[14] = (int16_t)(-x0 + x1 + x2 + x3);
        t[15] = (int16_t)( x0 + x1 + x2 + x3);
    }
}

static void p54c_build_tern_lut(const int8_t * QMX_RESTRICT xp, int16_t lut[16][16]) {
    for (uint32_t g = 0u; g < 16u; g++) {
        int16_t x0 = (int16_t)xp[g * 2u + 0u];
        int16_t x1 = (int16_t)xp[g * 2u + 1u];
        int16_t *t = lut[g];
        t[0]  = 0;
        t[1]  = x0;
        t[2]  = (int16_t)(-x0);
        t[3]  = 0;
        t[4]  = x1;
        t[5]  = (int16_t)(x0 + x1);
        t[6]  = (int16_t)(-x0 + x1);
        t[7]  = x1;
        t[8]  = (int16_t)(-x1);
        t[9]  = (int16_t)(x0 - x1);
        t[10] = (int16_t)(-x0 - x1);
        t[11] = (int16_t)(-x1);
        t[12] = 0;
        t[13] = x0;
        t[14] = (int16_t)(-x0);
        t[15] = 0;
    }
}

static void p54c_matmul_tiled(float         * QMX_RESTRICT out,
                              const int8_t  * QMX_RESTRICT xq,
                              const int16_t * QMX_RESTRICT xq16,
                              const float   * QMX_RESTRICT x_scales,
                              const QmxTensor *w,
                              int accumulate) {
    (void)xq16;
    uint32_t orig_rows = w->rows;
    uint32_t orig_cols = w->cols;
    uint32_t pad_r = (uint32_t)qmx_align_up(orig_rows, QMX_TILE_ROWS);
    uint32_t pad_c = (uint32_t)qmx_align_up(orig_cols, QMX_TILE_COLS);
    uint32_t n_tr = pad_r / QMX_TILE_ROWS;
    uint32_t n_tc = pad_c / QMX_TILE_COLS;
    uint8_t qtype = w->quant_type;
    int is_row_scaled = (qtype == QMX_QUANT_Q4_ROW32 || qtype == QMX_QUANT_Q8_ROW32);
    uint8_t base_qtype = (qtype == QMX_QUANT_Q4_ROW32) ? QMX_QUANT_Q4_SYM
                       : (qtype == QMX_QUANT_Q8_ROW32) ? QMX_QUANT_Q8_SYM : qtype;
    size_t tile_bytes = qmx_tile_data_bytes(qtype);
    const uint8_t *base_data = (const uint8_t *)w->data;
    const uint16_t *scales_f16 = (const uint16_t *)(const void *)w->scales;

    float   tile_acc[QMX_TILE_ROWS];
    int32_t dots[QMX_TILE_ROWS];

    for (uint32_t tr = 0u; tr < n_tr; tr++) {
        uint32_t r_base = tr * QMX_TILE_ROWS;
        uint32_t rem_rows = (orig_rows - r_base < QMX_TILE_ROWS) ? (orig_rows - r_base) : QMX_TILE_ROWS;
        if (accumulate) {
            for (uint32_t lr = 0u; lr < rem_rows; lr++) tile_acc[lr] = out[r_base + lr];
        } else {
            for (uint32_t lr = 0u; lr < rem_rows; lr++) tile_acc[lr] = 0.0f;
        }

        for (uint32_t tc = 0u; tc < n_tc; tc++) {
            uint32_t tile_idx = tr * n_tc + tc;
            const uint8_t *tile_ptr = base_data + (size_t)tile_idx * tile_bytes;
            const int8_t  *xq_ptr   = xq + (size_t)tc * QMX_TILE_COLS;

            if (base_qtype == QMX_QUANT_Q4_SYM) {
                int32_t x32[32];
                int32_t sum_x = 0;
                for (uint32_t k = 0u; k < 32u; k++) {
                    int32_t xv = (int32_t)xq_ptr[k];
                    x32[k] = xv;
                    sum_x += xv;
                }
                int32_t bias = 8 * sum_x;
                for (uint32_t lr = 0u; lr < rem_rows; lr++) {
                    const uint8_t *rp = tile_ptr + (size_t)lr * 16u;
                    int32_t acc0 = 0;
                    int32_t acc1 = 0;
                    for (uint32_t b = 0u; b < 16u; b += 2u) {
                        uint32_t p0 = rp[b];
                        uint32_t p1 = rp[b + 1u];
                        const int32_t *x0 = x32 + b * 2u;
                        acc0 += (int32_t)(p0 & 0x0Fu) * x0[0] + (int32_t)(p0 >> 4u) * x0[1];
                        acc1 += (int32_t)(p1 & 0x0Fu) * x0[2] + (int32_t)(p1 >> 4u) * x0[3];
                    }
                    dots[lr] = (acc0 + acc1) - bias;
                }
            } else if (base_qtype == QMX_QUANT_Q8_SYM) {
                int32_t x32[32];
                for (uint32_t k = 0u; k < 32u; k++) x32[k] = (int32_t)xq_ptr[k];
                for (uint32_t lr = 0u; lr < rem_rows; lr++) {
                    const int8_t *wp = (const int8_t *)(tile_ptr + (size_t)lr * 32u);
                    int32_t acc0 = 0;
                    int32_t acc1 = 0;
                    for (uint32_t i = 0u; i < 32u; i += 8u) {
                        acc0 += (int32_t)wp[i + 0u] * x32[i + 0u] + (int32_t)wp[i + 1u] * x32[i + 1u]
                              + (int32_t)wp[i + 2u] * x32[i + 2u] + (int32_t)wp[i + 3u] * x32[i + 3u];
                        acc1 += (int32_t)wp[i + 4u] * x32[i + 4u] + (int32_t)wp[i + 5u] * x32[i + 5u]
                              + (int32_t)wp[i + 6u] * x32[i + 6u] + (int32_t)wp[i + 7u] * x32[i + 7u];
                    }
                    dots[lr] = acc0 + acc1;
                }
            } else if (base_qtype == QMX_QUANT_TERNARY_158) {
                int16_t tlut[16][16];
                p54c_build_tern_lut(xq_ptr, tlut);
                for (uint32_t lr = 0u; lr < rem_rows; lr++) {
                    const uint8_t *rp = tile_ptr + (size_t)lr * 8u;
                    int32_t acc0 = 0;
                    int32_t acc1 = 0;
                    for (uint32_t b = 0u; b < 8u; b++) {
                        uint32_t p = rp[b];
                        acc0 += (int32_t)tlut[b * 2u + 0u][p & 0x0Fu];
                        acc1 += (int32_t)tlut[b * 2u + 1u][p >> 4u];
                    }
                    dots[lr] = acc0 + acc1;
                }
            } else if (base_qtype == QMX_QUANT_BINARY_1BIT) {
                int16_t blut[8][16];
                p54c_build_bin_lut(xq_ptr, blut);
                for (uint32_t lr = 0u; lr < rem_rows; lr++) {
                    const uint8_t *rp = tile_ptr + (size_t)lr * 4u;
                    uint32_t p0 = rp[0], p1 = rp[1], p2 = rp[2], p3 = rp[3];
                    int32_t acc0 = (int32_t)blut[0][p0 & 0x0Fu] + (int32_t)blut[1][p0 >> 4u]
                                 + (int32_t)blut[2][p1 & 0x0Fu] + (int32_t)blut[3][p1 >> 4u];
                    int32_t acc1 = (int32_t)blut[4][p2 & 0x0Fu] + (int32_t)blut[5][p2 >> 4u]
                                 + (int32_t)blut[6][p3 & 0x0Fu] + (int32_t)blut[7][p3 >> 4u];
                    dots[lr] = acc0 + acc1;
                }
            } else {
                for (uint32_t lr = 0u; lr < rem_rows; lr++) dots[lr] = 0;
            }

            float x_sc = x_scales[tc];
            if (is_row_scaled) {
                const uint16_t *row_sc = scales_f16 + (size_t)tile_idx * QMX_TILE_ROWS;
                for (uint32_t lr = 0u; lr < rem_rows; lr++) {
                    tile_acc[lr] += (float)dots[lr] * (qmx_fp16_to_fp32(row_sc[lr]) * x_sc);
                }
            } else {
                float tile_comb_scale = w->scales[tile_idx] * x_sc;
                for (uint32_t lr = 0u; lr < rem_rows; lr++) {
                    tile_acc[lr] += (float)dots[lr] * tile_comb_scale;
                }
            }
        }

        for (uint32_t lr = 0u; lr < rem_rows; lr++) {
            out[r_base + lr] = tile_acc[lr];
        }
    }
}

static float p54c_dot_f32(const float * QMX_RESTRICT a,
                          const float * QMX_RESTRICT b,
                          uint32_t n) {
    float s0 = 0.0f;
    float s1 = 0.0f;
    uint32_t i = 0;
    for (; i + 3u < n; i += 4u) {
        s0 += a[i] * b[i] + a[i + 1u] * b[i + 1u];
        s1 += a[i + 2u] * b[i + 2u] + a[i + 3u] * b[i + 3u];
    }
    for (; i < n; i++) s0 += a[i] * b[i];
    return s0 + s1;
}

static void p54c_saxpy_f32(float       * QMX_RESTRICT y,
                           float a,
                           const float * QMX_RESTRICT x,
                           uint32_t n) {
    uint32_t i = 0;
    for (; i + 3u < n; i += 4u) {
        y[i]      += a * x[i];
        y[i + 1u] += a * x[i + 1u];
        y[i + 2u] += a * x[i + 2u];
        y[i + 3u] += a * x[i + 3u];
    }
    for (; i < n; i++) y[i] += a * x[i];
}

static int32_t p54c_dot_q8(const int8_t  * QMX_RESTRICT q8,
                           const int16_t * QMX_RESTRICT q16,
                           const int8_t  * QMX_RESTRICT k8,
                           uint32_t n) {
    (void)q16;
    int32_t acc0 = 0;
    int32_t acc1 = 0;
    uint32_t i = 0;
    for (; i + 3u < n; i += 4u) {
        acc0 += (int32_t)q8[i] * k8[i] + (int32_t)q8[i + 1u] * k8[i + 1u];
        acc1 += (int32_t)q8[i + 2u] * k8[i + 2u] + (int32_t)q8[i + 3u] * k8[i + 3u];
    }
    for (; i < n; i++) acc0 += (int32_t)q8[i] * k8[i];
    return acc0 + acc1;
}

const QmxBackendOps qmx_ops_p54c = {
    "P54C",
    p54c_prepare_act,
    p54c_matmul_tiled,
    qmx_rmsnorm_scalar,
    p54c_dot_f32,
    p54c_saxpy_f32,
    p54c_dot_q8,
    qmx_rmsnorm_quant_scalar,
    qmx_swiglu_quant_scalar,
    qmx_f16_to_f32_scalar,
    qmx_f32_to_f16_scalar,
    NULL,
    NULL,
    NULL,
    NULL,
    NULL
};

#endif
