/*
 * Copyright 2026 1WhiteFox
 * SPDX-License-Identifier: Apache-2.0
 *
 * Regression tests covering deep C99 audit findings:
 *  - 32-bit overflow guards in matrix size calculators
 *  - Unaligned XIP payload rejection (ARMv6-M / Cortex-M0+ safety)
 *  - EO backend NULL xq_eo_batch handling (SSSE3/SSE4.1/SSE4.2/AVX/AVX2/AVX-512)
 *  - dot_q8 signed -128 edge case across all supported SIMD backends
 *  - Zero-size rmsnorm / rmsnorm_quant guards
 *  - Batch-4 Q4/Q8 & low-bit Ternary/Binary equivalence after hot-loop optimizations
 *  - Scalar activation/RMSNorm/SwiGLU quantization on non-multiple-of-32 lengths
 *  - Tokenizer & JSON grammar "<0x" / "<0xA" NUL over-read guard
 *  - Stop-sequence long-piece handling
 *  - Plugin backend unregister clearing g_custom_ops (no UAF)
 *  - Non-destructive layer profiler descriptor getter
 *  - JSON grammar schema error preservation & empty value rejection
 *  - Accel exec_layers failure hook balance & failed kv_shift propagation
 *  - i386 deliberately misaligned stack test for SSE2/SSSE3 entry points
 */

#include "../include/qmx.h"
#include "../include/qmx_runtime.h"
#include "../include/qmx_kernels.h"
#include "../include/qmx_tokenizer.h"
#include "../include/qmx_sampler.h"
#include "../include/qmx_plugin.h"
#include "../plugins/qmx_plugin_json_grammar.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern const QmxPluginDesc *qmx_plugin_profiler_desc(void);
extern uint64_t qmx_plugin_profiler_steps(void);
extern uint64_t qmx_plugin_profiler_layer_calls(uint32_t layer_idx);

static int g_failures = 0;

#define EXPECT(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "[FAIL] %s (line %d)\n", (msg), __LINE__); \
        g_failures++; \
    } \
} while (0)

static uint16_t reg_f32_to_f16(float f) {
    QmxFloatBits fb;
    fb.f = f;
    uint32_t sign = (fb.u >> 16u) & 0x8000u;
    int32_t exp = (int32_t)((fb.u >> 23u) & 0xFFu) - 127 + 15;
    uint32_t mant = fb.u & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x00800000u) >> (uint32_t)(1 - exp);
        return (uint16_t)(sign | ((mant + 0x00001000u) >> 13u));
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    uint32_t rounded = ((uint32_t)exp << 10u) + ((mant + 0x00001000u) >> 13u);
    if (rounded >= 0x7C00u) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | rounded);
}

static void test_32bit_size_calculators(void) {
    uint64_t d_q4 = qmx_matrix_data_bytes(0xFFFFFFF1u, 32u, QMX_QUANT_Q4_SYM);
    uint64_t s_r32 = qmx_matrix_scales_bytes_ex(0xFFFFFFF1u, 32u, QMX_QUANT_Q4_ROW32);
    size_t s_leg = qmx_matrix_scales_bytes(0xFFFFFFF1u, 32u);

    EXPECT(d_q4 > 0xFFFFFFFFULL, "qmx_matrix_data_bytes must not wrap to 0 on huge rows");
    EXPECT(s_r32 > 0xFFFFFFFFULL, "qmx_matrix_scales_bytes_ex must not wrap to 0 on huge rows");
    EXPECT(s_leg > 0u, "qmx_matrix_scales_bytes must saturate instead of wrapping to 0");

    uint64_t d_cols = qmx_matrix_data_bytes(16u, 0xFFFFFFE1u, QMX_QUANT_Q8_SYM);
    EXPECT(d_cols > 0xFFFFFFFFULL, "qmx_matrix_data_bytes must not wrap to 0 on huge cols");
}

static void test_align_up_and_moe_overflow(void) {
    const size_t sz_max = ~(size_t)0u;
    size_t out = 0u;

    /* align == 0 */
    EXPECT(qmx_align_up_checked(17u, 0u, &out) == -1, "qmx_align_up_checked rejects align=0");
    EXPECT(qmx_align_up_checked(0u, 0u, &out) == -1, "qmx_align_up_checked rejects val=0, align=0");
    EXPECT(qmx_align_up(17u, 0u) == 17u, "qmx_align_up(17, 0) returns val without div-by-zero");
    EXPECT(qmx_align_up_checked(17u, 16u, NULL) == -1, "qmx_align_up_checked rejects NULL out");

    /* align == 1 */
    EXPECT(qmx_align_up_checked(17u, 1u, &out) == 0 && out == 17u, "qmx_align_up_checked align=1");
    EXPECT(qmx_align_up_checked(sz_max, 1u, &out) == 0 && out == sz_max, "qmx_align_up_checked(SIZE_MAX, 1)");
    EXPECT(qmx_align_up(17u, 1u) == 17u, "qmx_align_up align=1");
    EXPECT(qmx_align_up(sz_max, 1u) == sz_max, "qmx_align_up(SIZE_MAX, 1)");

    /* Normal alignment */
    EXPECT(qmx_align_up_checked(0u, 16u, &out) == 0 && out == 0u, "qmx_align_up_checked(0, 16) == 0");
    EXPECT(qmx_align_up_checked(16u, 16u, &out) == 0 && out == 16u, "qmx_align_up_checked(16, 16) == 16");
    EXPECT(qmx_align_up_checked(17u, 16u, &out) == 0 && out == 32u, "qmx_align_up_checked(17, 16) == 32");
    EXPECT(qmx_align_up(17u, 16u) == 32u, "qmx_align_up(17, 16) == 32");

    /* Overflow near SIZE_MAX */
    EXPECT(qmx_align_up_checked(sz_max, 16u, &out) == -1, "qmx_align_up_checked(SIZE_MAX, 16) overflows");
    EXPECT(qmx_align_up(sz_max, 16u) == sz_max, "qmx_align_up(SIZE_MAX, 16) saturates");
    EXPECT(qmx_align_up_checked(sz_max - 1u, 16u, &out) == -1, "qmx_align_up_checked(SIZE_MAX-1, 16) overflows");
    EXPECT(qmx_align_up(sz_max - 1u, 16u) == sz_max, "qmx_align_up(SIZE_MAX-1, 16) saturates");

    /* Exact multiple near SIZE_MAX must NOT falsely saturate or fail */
    size_t max_mult16 = sz_max - (sz_max % 16u);
    EXPECT(qmx_align_up_checked(max_mult16, 16u, &out) == 0 && out == max_mult16,
           "qmx_align_up_checked exact multiple near SIZE_MAX succeeds");
    EXPECT(qmx_align_up(max_mult16, 16u) == max_mult16,
           "qmx_align_up exact multiple near SIZE_MAX does not falsely saturate");
    EXPECT(qmx_align_up_checked(sz_max - 1u, 2u, &out) == 0 && out == sz_max - 1u,
           "qmx_align_up_checked(SIZE_MAX-1, 2) succeeds when even");
    EXPECT(qmx_align_up(sz_max - 1u, 2u) == sz_max - 1u,
           "qmx_align_up(SIZE_MAX-1, 2) returns exact value without false saturation");

    /* MoE 64-bit stride overflow guard (matching qmx_model.c QMX_OP_MOE_FFN) */
    uint64_t stride64 = 0u, rows64 = 0u;
    EXPECT(qmx_align_up64_checked(0xFFFFFFF1ULL, QMX_TILE_ROWS, &stride64) == 0 && stride64 > 0xFFFFFFFFULL,
           "MoE stride alignment past UINT32_MAX detected in 64-bit");
    EXPECT(qmx_align_up64_checked(0x01000001ULL, QMX_TILE_ROWS, &stride64) == 0 &&
           qmx_checked_mul_u64(256ULL, stride64, &rows64) == 0 && rows64 > 0xFFFFFFFFULL,
           "MoE num_experts * aligned_dim overflow past UINT32_MAX detected in 64-bit");
    EXPECT(qmx_checked_mul_u64(0xFFFFFFFFFFFFFFFFULL, 2ULL, &rows64) == -1,
           "qmx_checked_mul_u64 catches 64-bit overflow");
}

static void test_unaligned_xip_rejected(const char *model_path) {
    FILE *f = fopen(model_path, "rb");
    EXPECT(f != NULL, "open test model for XIP alignment test");
    if (!f) return;
    fseek(f, 0, SEEK_END);
    long fsz = ftell(f);
    fseek(f, 0, SEEK_SET);
    EXPECT(fsz > 64, "model size > 64");
    if (fsz <= 64) { fclose(f); return; }

    uint8_t *raw = (uint8_t *)malloc((size_t)fsz + 16u);
    EXPECT(raw != NULL, "alloc XIP buffer");
    if (!raw) { fclose(f); return; }

    /* Aligned copy (offset 0 from malloc, >= 8B aligned) */
    size_t nread = fread(raw, 1u, (size_t)fsz, f);
    fclose(f);
    EXPECT(nread == (size_t)fsz, "read full model");

    QmxModel ok_m;
    int rc_ok = qmx_load_from_memory(&ok_m, raw, (size_t)fsz, 0u, QMX_BACKEND_SCALAR, (int)QMX_KV_FP32);
    EXPECT(rc_ok == 0, "4B-aligned XIP buffer loads cleanly");
    if (rc_ok == 0) qmx_free(&ok_m);

    /* Shift by +1 byte to force unaligned payload pointer */
    memmove(raw + 1u, raw, (size_t)fsz);
    QmxModel bad_m;
    int rc_bad = qmx_load_from_memory(&bad_m, raw + 1u, (size_t)fsz, 0u, QMX_BACKEND_SCALAR, (int)QMX_KV_FP32);
    EXPECT(rc_bad != 0, "unaligned (+1B) XIP buffer must be rejected");
    if (rc_bad == 0) qmx_free(&bad_m);

    free(raw);
}

static int backend_supported_on_host(QmxBackend b) {
    if (b == QMX_BACKEND_SCALAR) return 1;
    if (qmx_get_backend_ops(b) == &qmx_ops_scalar) return 0;
    switch (b) {
        case QMX_BACKEND_P54C:
#if defined(__i386__) || defined(__x86_64__)
            return 1;
#else
            return 0;
#endif
        case QMX_BACKEND_MMX:      return qmx_cpu_has_mmx();
        case QMX_BACKEND_3DNOW:    return qmx_cpu_has_3dnow();
        case QMX_BACKEND_SSE:      return qmx_cpu_has_sse();
        case QMX_BACKEND_SSE2:     return qmx_cpu_has_sse2();
        case QMX_BACKEND_SSE3:     return qmx_cpu_has_sse3();
        case QMX_BACKEND_SSSE3:    return qmx_cpu_has_ssse3();
        case QMX_BACKEND_SSE41:    return qmx_cpu_has_sse41();
        case QMX_BACKEND_SSE42:    return qmx_cpu_has_sse42();
        case QMX_BACKEND_AVX:      return qmx_cpu_has_avx();
        case QMX_BACKEND_AVX2:     return qmx_cpu_has_avx2();
        case QMX_BACKEND_AVX512:   return qmx_cpu_has_avx512();
        case QMX_BACKEND_NEON:     return qmx_cpu_has_neon();
        case QMX_BACKEND_NEON_DOT: return qmx_cpu_has_neon_dot();
        default:                   return 0;
    }
}

static void test_dot_q8_min_i8_and_rmsnorm_zero(void) {
    enum { N = 37 };
    int8_t  q8[N];
    int16_t q16[N];
    int8_t  k8[N];

    for (int i = 0; i < N; i++) {
        if (i == 0)      { q8[i] = -1;   k8[i] = -128; }
        else if (i == 1) { q8[i] = -128; k8[i] = -128; }
        else if (i == 2) { q8[i] = -128; k8[i] = -128; }
        else if (i == 3) { q8[i] = -128; k8[i] =  127; }
        else if (i == 16){ q8[i] = -1;   k8[i] = -128; }
        else if (i == 17){ q8[i] = -128; k8[i] = -1;   }
        else             { q8[i] = (int8_t)((i * 19) % 255 - 128); k8[i] = (int8_t)((i * 37) % 255 - 128); }
        q16[i] = (int16_t)q8[i];
    }

    int32_t ref = 0;
    for (int i = 0; i < N; i++) ref += (int32_t)q8[i] * (int32_t)k8[i];

    static const QmxBackend list[] = {
        QMX_BACKEND_SCALAR, QMX_BACKEND_P54C, QMX_BACKEND_MMX, QMX_BACKEND_3DNOW,
        QMX_BACKEND_SSE, QMX_BACKEND_SSE2, QMX_BACKEND_SSE3, QMX_BACKEND_SSSE3,
        QMX_BACKEND_SSE41, QMX_BACKEND_SSE42, QMX_BACKEND_AVX, QMX_BACKEND_AVX2,
        QMX_BACKEND_AVX512, QMX_BACKEND_NEON, QMX_BACKEND_NEON_DOT
    };
    float dummy_x[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
    float dummy_w[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
    float dummy_o[4] = { 0 };
    int8_t dummy_q[32];
    int16_t dummy_q16[32];
    float dummy_sc[1];

    for (size_t bi = 0; bi < sizeof(list) / sizeof(list[0]); bi++) {
        QmxBackend b = list[bi];
        if (!backend_supported_on_host(b)) continue;
        const QmxBackendOps *ops = qmx_get_backend_ops(b);
        if (ops->dot_q8) {
            int32_t got = ops->dot_q8(q8, q16, k8, N);
            if (got != ref) {
                fprintf(stderr, "[FAIL] dot_q8(-128) mismatch on %s: got=%d ref=%d\n",
                        qmx_backend_name(b), got, ref);
                g_failures++;
            }
        }
        /* Zero-size rmsnorm & rmsnorm_quant must not crash or divide by zero */
        if (ops->rmsnorm) ops->rmsnorm(dummy_o, dummy_x, dummy_w, 0u, 1e-5f);
        if (ops->rmsnorm_quant) ops->rmsnorm_quant(dummy_x, dummy_w, dummy_q, dummy_q16, dummy_sc, 0u, 1e-5f);
    }
}

static void test_eo_batch_null_and_simd_kernels(void) {
    EXPECT(qmx_backend_needs_xq_eo(QMX_BACKEND_SSSE3) == 1, "SSSE3 needs xq_eo");
    EXPECT(qmx_backend_needs_xq_eo(QMX_BACKEND_SSE41) == 1, "SSE4.1 needs xq_eo");
    EXPECT(qmx_backend_needs_xq_eo(QMX_BACKEND_SSE42) == 1, "SSE4.2 needs xq_eo");
    EXPECT(qmx_backend_needs_xq_eo(QMX_BACKEND_AVX)   == 1, "AVX needs xq_eo");
    EXPECT(qmx_backend_needs_xq_eo(QMX_BACKEND_AVX2)  == 1, "AVX2 needs xq_eo");
    EXPECT(qmx_backend_needs_xq_eo(QMX_BACKEND_AVX512)== 1, "AVX-512 needs xq_eo");

    /* Build small deterministic Q4_ROW32, Q8_ROW32, TERNARY_158, BINARY_1BIT tensors (32x64) */
    const uint32_t rows = 32u, cols = 64u;
    const uint32_t n_tr = rows / QMX_TILE_ROWS;
    const uint32_t n_tc = cols / QMX_TILE_COLS;
    const uint32_t n_tiles = n_tr * n_tc;

    float x_in[4][64];
    int8_t  xq[4][64];
    int16_t xq16[4][64];
    int8_t  xq_eo[4][64];
    int32_t xsums[4][2];
    float   xsc[4][2];
    uint32_t rng = 0x12345678u;

    for (int b = 0; b < 4; b++) {
        for (uint32_t c = 0; c < cols; c++) {
            rng = rng * 1664525u + 1013904223u;
            x_in[b][c] = ((float)((int32_t)(rng >> 8u) - 8388608)) / 8388608.0f;
        }
        qmx_ops_scalar.prepare_act(x_in[b], xq[b], xq16[b], xsc[b], cols);
    }

    static const uint8_t qtypes[] = {
        QMX_QUANT_Q4_ROW32, QMX_QUANT_Q8_ROW32, QMX_QUANT_TERNARY_158, QMX_QUANT_BINARY_1BIT
    };
    static const QmxBackend backends[] = {
        QMX_BACKEND_SSSE3, QMX_BACKEND_SSE41, QMX_BACKEND_SSE42,
        QMX_BACKEND_AVX, QMX_BACKEND_AVX2, QMX_BACKEND_AVX512
    };

    for (size_t qi = 0; qi < sizeof(qtypes) / sizeof(qtypes[0]); qi++) {
        uint8_t qt = qtypes[qi];
        int is_rs = (qt == QMX_QUANT_Q4_ROW32 || qt == QMX_QUANT_Q8_ROW32);
        size_t dbytes = (size_t)n_tiles * qmx_tile_data_bytes(qt);
        size_t sbytes = (size_t)n_tiles * (is_rs ? (QMX_TILE_ROWS * sizeof(uint16_t)) : sizeof(float));
        uint8_t *wdata = (uint8_t *)malloc(dbytes);
        uint8_t *wsc   = (uint8_t *)malloc(sbytes);
        EXPECT(wdata && wsc, "alloc test tensor");
        for (size_t i = 0; i < dbytes; i++) {
            rng = rng * 1664525u + 1013904223u;
            wdata[i] = (uint8_t)(rng >> 24u);
        }
        if (is_rs) {
            uint16_t *h16 = (uint16_t *)(void *)wsc;
            for (size_t i = 0; i < (size_t)n_tiles * QMX_TILE_ROWS; i++) {
                h16[i] = reg_f32_to_f16(0.125f + 0.01f * (float)(i & 7u));
            }
        } else {
            float *sf = (float *)(void *)wsc;
            for (uint32_t i = 0; i < n_tiles; i++) sf[i] = 0.25f + 0.05f * (float)i;
        }

        QmxTensor wt;
        memset(&wt, 0, sizeof(wt));
        wt.data = wdata;
        wt.scales = (const float *)(const void *)wsc;
        wt.rows = rows;
        wt.cols = cols;
        wt.quant_type = qt;
        wt.tile_rows = QMX_TILE_ROWS;

        float ref[4][32];
        for (int b = 0; b < 4; b++) {
            qmx_ops_scalar.matmul_tiled(ref[b], xq[b], xq16[b], xsc[b], &wt, 0);
        }

        for (size_t bi = 0; bi < sizeof(backends) / sizeof(backends[0]); bi++) {
            QmxBackend bk = backends[bi];
            if (!backend_supported_on_host(bk)) continue;
            const QmxBackendOps *ops = qmx_get_backend_ops(bk);

            /* 1. Single-row matmul_tiled (covers lowbit qmx_load_u32_le/u64_le) */
            float out_s[32];
            ops->matmul_tiled(out_s, xq[0], xq16[0], xsc[0], &wt, 0);
            for (uint32_t r = 0; r < rows; r++) {
                if (fabsf(out_s[r] - ref[0][r]) > 1e-3f) {
                    fprintf(stderr, "[FAIL] matmul_tiled qt=%u bk=%s r=%u got=%.5f ref=%.5f\n",
                            qt, qmx_backend_name(bk), r, (double)out_s[r], (double)ref[0][r]);
                    g_failures++;
                    break;
                }
            }

            /* 2. matmul_tiled_batch with valid EO AND with NULL per-element EO pointers! */
            if (ops->prepare_act_eo && ops->matmul_tiled_batch) {
                for (int b = 0; b < 4; b++) {
                    ops->prepare_act_eo(xq[b], xq_eo[b], xsums[b], cols);
                }
                float out_b[4][32];
                float   *dst_p[4] = { out_b[0], out_b[1], out_b[2], out_b[3] };
                int8_t  *xq_p[4]  = { xq[0], xq[1], xq[2], xq[3] };
                int8_t  *eo_p[4]  = { xq_eo[0], xq_eo[1], xq_eo[2], xq_eo[3] };
                int32_t *xs_p[4]  = { xsums[0], xsums[1], xsums[2], xsums[3] };
                float   *sc_p[4]  = { xsc[0], xsc[1], xsc[2], xsc[3] };

                ops->matmul_tiled_batch(dst_p, xq_p, eo_p, xs_p, sc_p, 4, &wt, 0);
                for (int b = 0; b < 4; b++) {
                    for (uint32_t r = 0; r < rows; r++) {
                        if (fabsf(out_b[b][r] - ref[b][r]) > 1e-3f) {
                            fprintf(stderr, "[FAIL] matmul_batch qt=%u bk=%s b=%d r=%u got=%.5f ref=%.5f\n",
                                    qt, qmx_backend_name(bk), b, r, (double)out_b[b][r], (double)ref[b][r]);
                            g_failures++;
                            break;
                        }
                    }
                }

                /* Regression: non-NULL outer array containing NULL per-batch EO pointers must NOT SIGSEGV */
                int8_t  *null_eo[4] = { NULL, NULL, NULL, NULL };
                int32_t *null_xs[4] = { NULL, NULL, NULL, NULL };
                memset(out_b, 0, sizeof(out_b));
                ops->matmul_tiled_batch(dst_p, xq_p, null_eo, null_xs, sc_p, 4, &wt, 0);
                for (int b = 0; b < 4; b++) {
                    for (uint32_t r = 0; r < rows; r++) {
                        if (fabsf(out_b[b][r] - ref[b][r]) > 1e-3f) {
                            fprintf(stderr, "[FAIL] matmul_batch(NULL eo) qt=%u bk=%s b=%d r=%u\n",
                                    qt, qmx_backend_name(bk), b, r);
                            g_failures++;
                            break;
                        }
                    }
                }
            }
        }

        free(wdata);
        free(wsc);
    }

    /* Check sse41_dot_f32 optimization matches scalar */
    if (backend_supported_on_host(QMX_BACKEND_SSE41)) {
        const QmxBackendOps *s41 = qmx_get_backend_ops(QMX_BACKEND_SSE41);
        float d_ref = qmx_ops_scalar.dot_f32(x_in[0], x_in[1], 63u);
        float d_got = s41->dot_f32(x_in[0], x_in[1], 63u);
        EXPECT(fabsf(d_got - d_ref) < 1e-4f, "sse41_dot_f32 matches scalar on non-multiple length");
    }
}

static void test_scalar_quant_non_multiple32(void) {
    static const uint32_t lens[] = { 1u, 17u, 32u, 35u, 63u, 64u };
    for (size_t li = 0; li < sizeof(lens) / sizeof(lens[0]); li++) {
        uint32_t n = lens[li];
        uint32_t pad = (uint32_t)qmx_align_up(n, QMX_TILE_COLS);
        float x[64], w[64], g[64], u[64];
        int8_t xq[64];
        int16_t xq16[64];
        float sc[2];
        for (uint32_t i = 0; i < n; i++) {
            x[i] = ((float)((int)i - 20)) * 0.25f;
            w[i] = 1.0f + 0.05f * (float)i;
            g[i] = 0.1f * (float)((int)i - 10);
            u[i] = 0.2f * (float)((int)i - 5);
        }
        memset(xq, 0x55, sizeof(xq));
        memset(xq16, 0x55, sizeof(xq16));
        qmx_quantize_activations_q8(x, xq, sc, n);
        for (uint32_t i = n; i < pad; i++) EXPECT(xq[i] == 0, "quant tail zero padded");

        memset(xq, 0x55, sizeof(xq));
        memset(xq16, 0x55, sizeof(xq16));
        qmx_rmsnorm_quant_scalar(x, w, xq, xq16, sc, n, 1e-5f);
        for (uint32_t i = 0; i < pad; i++) EXPECT((int16_t)xq[i] == xq16[i], "rmsnorm_quant xq==xq16");
        for (uint32_t i = n; i < pad; i++) EXPECT(xq[i] == 0, "rmsnorm_quant tail zero");

        memset(xq, 0x55, sizeof(xq));
        memset(xq16, 0x55, sizeof(xq16));
        qmx_swiglu_quant_scalar(g, u, xq, xq16, sc, n);
        for (uint32_t i = n; i < pad; i++) EXPECT(xq[i] == 0 && xq16[i] == 0, "swiglu_quant tail zero");
    }
}

static void test_tokenizer_short_hex_and_stop_seq(void) {
    /* Allocate exact 4-byte string_pool "<0x\0" on heap so ASan catches any OOB read at p[5]/p[6] */
    char *pool = (char *)malloc(4u);
    uint32_t *offs = (uint32_t *)malloc(sizeof(uint32_t));
    EXPECT(pool && offs, "alloc tiny tokenizer pool");
    memcpy(pool, "<0x", 4u);
    offs[0] = 0u;

    QmxTokenizer tok;
    memset(&tok, 0, sizeof(tok));
    tok.header.vocab_size = 1u;
    tok.header.bos_id = -1;
    tok.string_pool = pool;
    tok.vocab_offsets = offs;

    const char *dec = qmx_tokenizer_decode(&tok, -1, 0);
    EXPECT(dec != NULL && strcmp(dec, "<0x") == 0, "qmx_tokenizer_decode handles '<0x' without OOB");

    /* Same check through plugin_json_grammar */
    qmx_plugin_json_grammar_init(&tok);
    (void)qmx_plugin_json_grammar_advance_token(0);
    qmx_plugin_json_grammar_init(NULL);

    free(pool);
    free(offs);

    /* Stop sequence regression: plen > window_cap / 2 */
    char win[32];
    strcpy(win, "abcdefghijklmno");
    int stopped = qmx_check_stop_sequence(win, sizeof(win), "0123456789012345678<|im_end|>", 0);
    EXPECT(stopped == 1, "qmx_check_stop_sequence detects stop marker in long piece");
}

static void test_json_grammar_schema_preservation(void) {
    const char *good_schema = "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\"}},\"required\":[\"a\"]}";
    EXPECT(qmx_plugin_json_grammar_set_schema_ex(good_schema, 1) == 0, "valid schema loads");

    /* Malformed empty value after unknown key must fail AND preserve previous schema */
    const char *bad_schema = "{\"unknown\":,\"type\":\"string\"}";
    EXPECT(qmx_plugin_json_grammar_set_schema_ex(bad_schema, 1) != 0, "malformed empty value rejected");

    /* Previous valid schema must still be active */
    EXPECT(qmx_plugin_json_grammar_validate_text_schema("{\"a\":42}", good_schema, 1) == 1, "valid JSON matches schema");
    qmx_plugin_json_grammar_clear_schema();
}

static void test_plugin_backend_unregister_and_profiler(void) {
    static QmxBackendOps dummy_ops;
    dummy_ops = qmx_ops_scalar;
    dummy_ops.name = "AuditDummy";

    QmxPluginDesc desc;
    memset(&desc, 0, sizeof(desc));
    desc.abi_version = QMX_PLUGIN_ABI_VERSION;
    desc.struct_size = (uint32_t)sizeof(QmxPluginDesc);
    desc.kind = QMX_PLUGIN_BACKEND;
    desc.name = "audit_dummy_backend";
    desc.version = "1.0";
    desc.api.backend.slot = QMX_BACKEND_MCU32;
    desc.api.backend.ops  = &dummy_ops;

    EXPECT(qmx_plugin_register(&desc) == 0, "register custom backend plugin");
    EXPECT(qmx_get_backend_ops(QMX_BACKEND_MCU32) == &dummy_ops, "custom backend active");
    EXPECT(qmx_plugin_unregister("audit_dummy_backend") == 0, "unregister custom backend plugin");
    EXPECT(qmx_get_backend_ops(QMX_BACKEND_MCU32) != &dummy_ops, "custom backend cleared after unregister");

    /* Profiler descriptor getter must NOT wipe accumulated stats */
    const QmxPluginDesc *prof = qmx_plugin_profiler_desc();
    EXPECT(qmx_plugin_register(prof) == 0, "register profiler");
    qmx_plugin_emit_hook(QMX_HOOK_STEP_END, 0u, 1, 0, -1);
    EXPECT(qmx_plugin_profiler_steps() == 1u, "profiler counted 1 step");
    (void)qmx_plugin_profiler_desc();
    EXPECT(qmx_plugin_profiler_steps() == 1u, "qmx_plugin_profiler_desc() must not wipe stats");
    EXPECT(qmx_plugin_unregister("layer_profiler") == 0, "unregister profiler");
}

/* Mock failing accelerator to verify balanced LAYER_BEGIN/END hooks and kv_shift failure propagation */
static int g_hook_begins = 0;
static int g_hook_ends = 0;

static void audit_hook_cb(QmxPluginEventKind ev, uint32_t layer_idx, int batch_size, int pos, int token_id, void *ctx) {
    (void)layer_idx; (void)batch_size; (void)pos; (void)token_id; (void)ctx;
    if (ev == QMX_HOOK_LAYER_BEGIN) g_hook_begins++;
    else if (ev == QMX_HOOK_LAYER_END) g_hook_ends++;
}

static int fail_accel_bind(void *pctx, const QmxAccelModelView *mv, const QmxAccelHostOps *hops,
                           void *hctx, const char *opts, QmxAccelInstance *out_inst, QmxAccelBindResult *out_res) {
    (void)pctx; (void)hops; (void)hctx; (void)opts;
    if (!mv || !out_inst || !out_res) return -1;
    *out_inst = (QmxAccelInstance)(uintptr_t)0x1234u;
    memset(out_res, 0, sizeof(*out_res));
    out_res->struct_size   = (uint32_t)sizeof(QmxAccelBindResult);
    out_res->layer_begin   = 0u;
    out_res->layer_end     = (mv->header->num_layers > 1u) ? (mv->header->num_layers - 1u) : mv->header->num_layers;
    out_res->owns_kv_cache = 1u;
    return 0;
}

static void fail_accel_unbind(void *pctx, QmxAccelInstance inst) { (void)pctx; (void)inst; }

static int fail_accel_exec_layers(void *pctx, QmxAccelInstance inst, uint32_t lb, uint32_t le,
                                  float *x_io, int bs, int base_pos, int keep_dev) {
    (void)pctx; (void)inst; (void)lb; (void)le; (void)x_io; (void)bs; (void)base_pos; (void)keep_dev;
    return -1; /* force GPU failure */
}

static int fail_accel_kv_shift(void *pctx, QmxAccelInstance inst, int cur_pos, int shift, int sink) {
    (void)pctx; (void)inst; (void)cur_pos; (void)shift; (void)sink;
    return -1; /* force kv_shift failure */
}

static void test_accel_failure_hooks_and_kv_shift(const char *model_path) {
    static QmxAccelVTable vt;
    memset(&vt, 0, sizeof(vt));
    vt.api_version = QMX_ACCEL_API_VERSION;
    vt.struct_size = (uint32_t)sizeof(QmxAccelVTable);
    vt.bind_model  = fail_accel_bind;
    vt.unbind_model = fail_accel_unbind;
    vt.exec_layers = fail_accel_exec_layers;
    vt.kv_shift    = fail_accel_kv_shift;

    QmxPluginDesc adesc;
    memset(&adesc, 0, sizeof(adesc));
    adesc.abi_version = QMX_PLUGIN_ABI_VERSION;
    adesc.struct_size = (uint32_t)sizeof(QmxPluginDesc);
    adesc.kind = QMX_PLUGIN_ACCEL;
    adesc.name = "audit_fail_accel";
    adesc.version = "1.0";
    adesc.api.accel.accel_kind = "audit_fail";
    adesc.api.accel.vtable = &vt;

    QmxPluginDesc hdesc;
    memset(&hdesc, 0, sizeof(hdesc));
    hdesc.abi_version = QMX_PLUGIN_ABI_VERSION;
    hdesc.struct_size = (uint32_t)sizeof(QmxPluginDesc);
    hdesc.kind = QMX_PLUGIN_HOOK;
    hdesc.name = "audit_hook_balance";
    hdesc.version = "1.0";
    hdesc.api.hook.on_event = audit_hook_cb;

    g_hook_begins = 0;
    g_hook_ends = 0;
    EXPECT(qmx_plugin_register(&adesc) == 0, "register failing accel");
    EXPECT(qmx_plugin_register(&hdesc) == 0, "register hook balance checker");

    QmxLoadParams lp = qmx_load_params_default();
    lp.accel = "audit_fail_accel";
    lp.backend = QMX_BACKEND_SCALAR;
    QmxModel m;
    int rc = qmx_load_ex(&m, model_path, 0u, 0u, &lp);
    EXPECT(rc == 0, "load model with partial failing accel");
    if (rc == 0) {
        (void)qmx_forward(&m, 1, 0);
        EXPECT(g_hook_begins == g_hook_ends && g_hook_begins > 0,
               "LAYER_BEGIN and LAYER_END hooks stay balanced on accel failure");

        int new_pos = qmx_shift_kv_cache(&m, 8, 4);
        EXPECT(new_pos == 0, "qmx_shift_kv_cache returns 0 when accel kv_shift fails");
        qmx_free(&m);
    }

    EXPECT(qmx_plugin_unregister("audit_hook_balance") == 0, "unregister hook checker");
    EXPECT(qmx_plugin_unregister("audit_fail_accel") == 0, "unregister failing accel");
}

#if defined(__i386__) && (defined(__GNUC__) || defined(__clang__))
typedef void (*MatmulFn)(float * QMX_RESTRICT, const int8_t * QMX_RESTRICT,
                         const int16_t * QMX_RESTRICT, const float * QMX_RESTRICT,
                         const QmxTensor *, int);

__attribute__((noinline))
static void call_with_misaligned_stack_impl(const uintptr_t *argv) {
    /* Invoke fn with %esp shifted by argv[7] (0, 4, 8, 12) to hit every mod-16
     * stack alignment on i386 (mimicking Win32/DOS 4-byte stack ABI). */
    __asm__ volatile (
        "subl 28(%0), %%esp\n\t"
        "pushl 24(%0)\n\t"
        "pushl 20(%0)\n\t"
        "pushl 16(%0)\n\t"
        "pushl 12(%0)\n\t"
        "pushl 8(%0)\n\t"
        "pushl 4(%0)\n\t"
        "call *0(%0)\n\t"
        "addl $24, %%esp\n\t"
        "addl 28(%0), %%esp\n\t"
        :
        : "r"(argv)
        : "eax", "ecx", "edx", "memory", "cc"
    );
}

static void call_with_misaligned_stack(MatmulFn fn, float *out, const int8_t *xq,
                                       const int16_t *xq16, const float *xsc,
                                       const QmxTensor *w, int acc, int misalign_bytes) {
    uintptr_t argv[8];
    argv[0] = (uintptr_t)fn;
    argv[1] = (uintptr_t)out;
    argv[2] = (uintptr_t)xq;
    argv[3] = (uintptr_t)xq16;
    argv[4] = (uintptr_t)xsc;
    argv[5] = (uintptr_t)w;
    argv[6] = (uintptr_t)acc;
    argv[7] = (uintptr_t)misalign_bytes;
    call_with_misaligned_stack_impl(argv);
}

static void test_i386_misaligned_stack(void) {
    uint8_t wdata[256];
    float   wsc[1] = { 0.5f };
    memset(wdata, 0x99, sizeof(wdata));
    QmxTensor wt;
    memset(&wt, 0, sizeof(wt));
    wt.data = wdata;
    wt.scales = wsc;
    wt.rows = 16u;
    wt.cols = 32u;
    wt.quant_type = QMX_QUANT_Q4_SYM;
    wt.tile_rows = 16u;

    int8_t  xq[32];
    int16_t xq16[32];
    float   xsc[1] = { 0.25f };
    float   ref[16], out[16];
    for (int i = 0; i < 32; i++) { xq[i] = (int8_t)(i - 16); xq16[i] = xq[i]; }
    qmx_ops_scalar.matmul_tiled(ref, xq, xq16, xsc, &wt, 0);

    static const QmxBackend simd_bks[] = {
        QMX_BACKEND_SSE2, QMX_BACKEND_SSE3, QMX_BACKEND_SSSE3,
        QMX_BACKEND_AVX2, QMX_BACKEND_AVX512
    };
    for (size_t bi = 0; bi < sizeof(simd_bks) / sizeof(simd_bks[0]); bi++) {
        if (!backend_supported_on_host(simd_bks[bi])) continue;
        const QmxBackendOps *ops = qmx_get_backend_ops(simd_bks[bi]);
        for (int shift = 0; shift <= 12; shift += 4) {
            memset(out, 0, sizeof(out));
            call_with_misaligned_stack(ops->matmul_tiled, out, xq, xq16, xsc, &wt, 0, shift);
            for (int r = 0; r < 16; r++) {
                EXPECT(fabsf(out[r] - ref[r]) < 1e-3f, "i386 misaligned stack SIMD matmul matches");
            }
        }
    }
}
#endif

int main(int argc, char **argv) {
    const char *model_path = (argc > 1) ? argv[1] : "test_q4.qmx";

    test_32bit_size_calculators();
    test_align_up_and_moe_overflow();
    test_unaligned_xip_rejected(model_path);
    test_dot_q8_min_i8_and_rmsnorm_zero();
    test_eo_batch_null_and_simd_kernels();
    test_scalar_quant_non_multiple32();
    test_tokenizer_short_hex_and_stop_seq();
    test_json_grammar_schema_preservation();
    test_plugin_backend_unregister_and_profiler();
    test_accel_failure_hooks_and_kv_shift(model_path);

    /* Review Focus #3: MMX emms batching across all 6 quant types with partial n_tc (3, 5) and rows % 16 != 0 (13) */
    if (backend_supported_on_host(QMX_BACKEND_MMX)) {
        const QmxBackendOps *mops = qmx_get_backend_ops(QMX_BACKEND_MMX);
        static const uint8_t mmx_qts[6] = {
            QMX_QUANT_Q4_SYM, QMX_QUANT_Q4_ROW32,
            QMX_QUANT_Q8_SYM, QMX_QUANT_Q8_ROW32,
            QMX_QUANT_TERNARY_158, QMX_QUANT_BINARY_1BIT
        };
        uint32_t cols_cases[2] = { 96u, 160u }; /* n_tc = 3 (not mult of 4) and 5 */
        for (size_t qi = 0; qi < 6u; qi++) {
            uint8_t qt = mmx_qts[qi];
            int is_rs = (qt == QMX_QUANT_Q4_ROW32 || qt == QMX_QUANT_Q8_ROW32);
            for (int ci = 0; ci < 2; ci++) {
                uint32_t cols = cols_cases[ci];
                uint32_t n_tc = cols / 32u;
                uint8_t  wdata[5 * 512];
                float    wsc_f32[5];
                uint16_t wsc_f16[5 * 16];
                int8_t   xq[160];
                int16_t  xq16[160];
                float    xsc[5];
                size_t dbytes = (size_t)n_tc * qmx_tile_data_bytes(qt);
                for (size_t i = 0; i < dbytes; i++) wdata[i] = (uint8_t)((i * 37u + 13u + qi * 7u) & 0xFFu);
                for (uint32_t t = 0; t < n_tc; t++) {
                    wsc_f32[t] = 0.25f + 0.05f * (float)t;
                    xsc[t] = 0.5f;
                    for (uint32_t lr = 0; lr < 16u; lr++) {
                        wsc_f16[t * 16u + lr] = reg_f32_to_f16(0.20f + 0.02f * (float)lr);
                    }
                }
                for (uint32_t i = 0; i < cols; i++) { xq[i] = (int8_t)((int)(i % 29u) - 14); xq16[i] = xq[i]; }
                QmxTensor wt;
                memset(&wt, 0, sizeof(wt));
                wt.data = wdata;
                wt.scales = is_rs ? (const float *)(const void *)wsc_f16 : wsc_f32;
                wt.rows = 13u; /* non-multiple of 16 */
                wt.cols = cols;
                wt.quant_type = qt;
                wt.tile_rows = 16u;
                float ref[16], out[16];
                for (int r = 0; r < 16; r++) { ref[r] = 777.0f; out[r] = 777.0f; }
                qmx_ops_scalar.matmul_tiled(ref, xq, xq16, xsc, &wt, 0);
                mops->matmul_tiled(out, xq, xq16, xsc, &wt, 0);
                volatile float fpu_probe = 1.25f;
                float fpu_sum = fpu_probe + 2.75f;
                EXPECT(fabsf(fpu_sum - 4.0f) < 1e-6f, "FPU stack clean after MMX partial-batch EMMS");
                for (int r = 0; r < 13; r++) {
                    EXPECT(fabsf(out[r] - ref[r]) < 1e-3f, "MMX partial n_tc & rem_rows matches scalar");
                }
                for (int r = 13; r < 16; r++) {
                    EXPECT(out[r] == 777.0f, "MMX does not overwrite past orig_rows");
                }
            }
        }
    }

    /* Sampler argmax / sample_ex edge cases: NaN, +Inf, -Inf, tie-breaking, -FLT_MAX, all-NaN, 4-way unroll tail */
    {
        union { uint32_t u; float f; } u_nan, u_pinf, u_ninf;
        u_nan.u  = 0x7FC00001u;
        u_pinf.u = 0x7F800000u;
        u_ninf.u = 0xFF800000u;

        /* 1. All non-finite vector returns 0 cleanly */
        float all_bad[9];
        for (int i = 0; i < 9; i++) all_bad[i] = (i % 3 == 0) ? u_nan.f : ((i % 3 == 1) ? u_pinf.f : u_ninf.f);
        uint32_t rng = 42u;
        EXPECT(qmx_sample_argmax(all_bad, 9u) == 0, "qmx_sample_argmax returns 0 on all-NaN/Inf vector");
        EXPECT(qmx_sample_ex(all_bad, 9u, 0.8f, 4, 0.9f, 0.05f, &rng) == 0, "qmx_sample_ex returns 0 on all-NaN/Inf vector");

        /* 2. First finite element is -FLT_MAX at index 5 preceded by NaN/+Inf */
        float neg_max[8];
        for (int i = 0; i < 8; i++) neg_max[i] = (i & 1) ? u_nan.f : u_pinf.f;
        neg_max[5] = -3.402823466e+38f;
        EXPECT(qmx_sample_argmax(neg_max, 8u) == 5, "qmx_sample_argmax selects finite -FLT_MAX over NaN/+Inf");

        /* 3. Mixed NaN/+Inf/-Inf + exact tie-breaking + 4-way unroll + remainder tail (n=257) */
        float v257[257];
        for (int i = 0; i < 257; i++) v257[i] = -10.0f + (float)(i % 13) * 0.25f;
        v257[0]   = u_nan.f;
        v257[1]   = u_pinf.f;
        v257[2]   = u_ninf.f;
        v257[37]  = 12.5f;   /* earliest maximum */
        v257[128] = u_pinf.f;
        v257[129] = u_nan.f;
        v257[193] = 12.5f;   /* tie with index 37 -> must keep 37 */
        v257[255] = u_ninf.f;
        v257[256] = 12.5f;   /* tail element tie -> must keep 37 */
        EXPECT(qmx_sample_argmax(v257, 257u) == 37, "qmx_sample_argmax preserves earliest-index tie-break across unroll & tail");

        v257[256] = 15.0f;   /* strict max in remainder tail */
        EXPECT(qmx_sample_argmax(v257, 257u) == 256, "qmx_sample_argmax finds strict maximum in remainder tail");

        /* 4. qmx_sample_ex ignores NaN/+Inf/-Inf when count == k and is deterministic */
        uint32_t rng1 = 1337u, rng2 = 1337u;
        int s1 = qmx_sample_ex(v257, 257u, 0.7f, 4, 0.95f, 0.05f, &rng1);
        int s2 = qmx_sample_ex(v257, 257u, 0.7f, 4, 0.95f, 0.05f, &rng2);
        EXPECT(s1 == s2 && s1 >= 0 && s1 < 257, "qmx_sample_ex deterministic and in-bounds");
        EXPECT(s1 == 256 || s1 == 37 || s1 == 193, "qmx_sample_ex picks only finite top candidates, ignoring NaN/Inf");
    }

    /* Streaming planner extreme max_ram_bytes overflow check (32-bit/64-bit safe) */
    {
        QmxLoadParams lp = qmx_load_params_default();
        lp.backend = QMX_BACKEND_SCALAR;
        lp.force_stream = 1;
        lp.max_ram_bytes = (~(size_t)0u) - 32u;
        QmxModel ms;
        int rc = qmx_load_ex(&ms, model_path, 0u, 0u, &lp);
        EXPECT(rc == 0, "qmx_load_ex handles extreme max_ram_bytes in stream planner without wrap");
        if (rc == 0) {
            float *lg = qmx_forward(&ms, 1, 0);
            EXPECT(lg != NULL, "forward succeeds with extreme max_ram_bytes stream plan");
            qmx_free(&ms);
        }
    }
#if defined(__i386__) && (defined(__GNUC__) || defined(__clang__))
    test_i386_misaligned_stack();
#endif

    if (g_failures == 0) {
        printf("[PASS] QMX audit regression suite passed (0 failures)!\n");
        return 0;
    }
    fprintf(stderr, "[FAIL] test_audit_regressions had %d failure(s)\n", g_failures);
    return 1;
}
