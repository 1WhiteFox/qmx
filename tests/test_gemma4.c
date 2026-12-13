/*
 * Copyright 2026 1WhiteFox
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../include/qmx.h"
#include "../include/qmx_runtime.h"
#include "../include/qmx_kernels.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static int g_failures = 0;

#define EXPECT(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "[FAIL] %s (line %d)\n", (msg), __LINE__); \
        g_failures++; \
    } \
} while (0)

static float max_abs_diff(const float *a, const float *b, uint32_t n) {
    float md = 0.0f;
    for (uint32_t i = 0u; i < n; i++) {
        float d = fabsf(a[i] - b[i]);
        if (d > md) md = d;
    }
    return md;
}

int main(int argc, char **argv) {
    const char *path = (argc > 1) ? argv[1] : "test_gemma4.qmx";
    printf("=== QMX v1.2 Gemma 4 (p-RoPE, k_eq_v, v_norm, Shared KV, Double-Wide MLP, PLE) Suite ===\n");

    uint32_t stored = 0u, calc = 0u;
    EXPECT(qmx_verify_crc_file(path, 0u, 0u, &stored, &calc) == 0 && stored == calc,
           "Gemma 4 v1.2 cartridge passes CRC32");

    QmxLoadParams lp = qmx_load_params_default();
    lp.override_max_seq = 64u;
    lp.backend          = QMX_BACKEND_SCALAR;
    lp.kv_type          = QMX_KV_FP32;

    QmxModel m_ref;
    EXPECT(qmx_load_ex(&m_ref, path, 0u, 0u, &lp) == 0, "Load Gemma 4 cartridge (RAM FP32)");
    if (g_failures) return 1;

    EXPECT(m_ref.has_ple == 1u && m_ref.ple_cfg.ple_dim == 32u, "PLE TLV parsed");
    EXPECT(m_ref.has_recipe_table == 1u && m_ref.num_recipes == 3u, "3 Gemma 4 recipes parsed (sliding, global k_eq_v, shared-KV)");
    EXPECT((m_ref.rope_profiles[1].flags & QMX_ROPE_PROF_PROPORTIONAL) != 0u &&
           m_ref.rope_profiles[1].rotary_dim == 16u && m_ref.rope_profiles[1].freq_dim == 32u,
           "Global layer uses proportional p-RoPE (16/32)");
    EXPECT(qmx_find_tensor(&m_ref, 1u, QMX_TID_ATTN_V) == NULL, "Global L1 k_eq_v stores no separate V weight");
    EXPECT(qmx_find_tensor(&m_ref, 2u, QMX_TID_ATTN_K) == NULL && qmx_find_tensor(&m_ref, 3u, QMX_TID_ATTN_K) == NULL,
           "Shared-KV layers L2/L3 store no K/V weights");
    EXPECT(m_ref.layer_cfg[0].inter_dim == 96u && m_ref.layer_cfg[2].inter_dim == 192u,
           "Double-Wide MLP per-layer inter_dim (96 -> 192 on shared-KV layers)");

    QmxStats st0;
    qmx_get_stats(&m_ref, &st0);
    size_t expected_kv = 2u * 64u * (32u + 64u) * sizeof(float);
    EXPECT(st0.kv_cache_bytes == expected_kv, "Shared KV saves 50% KV allocation on L2/L3");

    uint32_t V = m_ref.header.vocab_size;
    float *ref_b1 = (float *)malloc((size_t)V * sizeof(float));
    const int seq[6] = { 1, 23, 55, 88, 12, 104 };

    float *l_ref = NULL;
    for (int i = 0; i < 6; i++) {
        l_ref = qmx_forward(&m_ref, seq[i], i);
        EXPECT(l_ref != NULL && !isnan(l_ref[0]), "B=1 sequential forward finite");
    }
    memcpy(ref_b1, l_ref, (size_t)V * sizeof(float));

    {
        QmxModel m_bat;
        EXPECT(qmx_load_ex(&m_bat, path, 0u, 0u, &lp) == 0, "Load for B=6 batch prefill");
        float *l_b = qmx_forward_batch(&m_bat, seq, 6, 0, NULL);
        float d = max_abs_diff(ref_b1, l_b, V);
        EXPECT(d < 1e-5f, "Gemma 4 B=6 batch prefill matches B=1 bit-accurately");
        printf("  -> B=6 vs B=1 diff: %.2e\n", (double)d);
        qmx_free(&m_bat);
    }

    {
        QmxModel m_simd, m_str;
        QmxLoadParams lp_a = lp;
        lp_a.backend = QMX_BACKEND_AUTO;
        EXPECT(qmx_load_ex(&m_simd, path, 0u, 0u, &lp_a) == 0, "Load Auto SIMD");
        qmx_set_num_threads(&m_simd, 4);
        float *l_a = qmx_forward_batch(&m_simd, seq, 6, 0, NULL);
        float d_a = max_abs_diff(ref_b1, l_a, V);
        EXPECT(d_a < 0.15f, "Gemma 4 Auto SIMD 4T matches Scalar");

        lp_a.force_stream  = 1;
        lp_a.max_ram_bytes = 0u;
        EXPECT(qmx_load_ex(&m_str, path, 0u, 0u, &lp_a) == 0, "Load Auto SIMD STREAM (PLE streamed row-by-row)");
        qmx_set_num_threads(&m_str, 4);
        EXPECT(m_str.ple_emb_tensor && m_str.ple_emb_tensor->data == NULL, "PLE table stays unpinned on disk in STREAM mode");
        float *l_s = qmx_forward_batch(&m_str, seq, 6, 0, NULL);
        float d_s = max_abs_diff(l_a, l_s, V);
        EXPECT(d_s < 1e-5f, "Gemma 4 MT STREAM matches MT RAM bit-accurately");
        printf("  -> Auto SIMD (%s, 4T): ram_diff=%.2e, stream_diff=%.2e\n",
               m_simd.ops ? m_simd.ops->name : "Scalar", (double)d_a, (double)d_s);
        qmx_free(&m_simd);
        qmx_free(&m_str);
    }

    {
        EXPECT(qmx_shift_kv_cache_ex(&m_ref, 6, 2, 2) == 4, "FP32 p-RoPE KV shift ok");
        float *after_f32 = qmx_forward(&m_ref, 71, 4);
        EXPECT(after_f32 != NULL && !isnan(after_f32[0]), "Post-shift logits finite");

        QmxModel m_f16;
        QmxLoadParams lp16 = lp; lp16.kv_type = QMX_KV_FP16;
        EXPECT(qmx_load_ex(&m_f16, path, 0u, 0u, &lp16) == 0, "Load Gemma 4 FP16 KV");
        (void)qmx_forward_batch(&m_f16, seq, 6, 0, NULL);
        EXPECT(qmx_shift_kv_cache_ex(&m_f16, 6, 2, 2) == 4, "FP16 p-RoPE KV shift ok");
        float *after_f16 = qmx_forward(&m_f16, 71, 4);
        float d16 = max_abs_diff(after_f32, after_f16, V);
        EXPECT(d16 < 0.05f, "Post-shift FP16 KV matches FP32 on p-RoPE + Shared KV");
        printf("  -> Post-shift (p-RoPE + sinks=2) FP16 vs FP32 diff: %.2e\n", (double)d16);
        qmx_free(&m_f16);
    }

    free(ref_b1);
    qmx_free(&m_ref);

    if (g_failures == 0) {
        printf("[PASS] QMX v1.2 Gemma 4 (p-RoPE, k_eq_v, v_norm, Shared KV, Double-Wide MLP, streamed PLE) passed!\n");
        return 0;
    }
    fprintf(stderr, "[FAIL] test_gemma4 had %d failure(s)\n", g_failures);
    return 1;
}
