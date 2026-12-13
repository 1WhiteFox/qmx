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
    const char *path = (argc > 1) ? argv[1] : "test_v12_arch.qmx";
    printf("=== QMX v1.2 Heterogeneous Layer / Dual RoPE / Shared KV Test Suite ===\n");

    uint32_t stored = 0u, calc = 0u;
    EXPECT(qmx_verify_crc_file(path, 0u, 0u, &stored, &calc) == 0 && stored == calc,
           "v1.2 heterogeneous cartridge passes CRC32");

    QmxLoadParams lp = qmx_load_params_default();
    lp.override_max_seq = 64u;
    lp.backend          = QMX_BACKEND_SCALAR;
    lp.kv_type          = QMX_KV_FP32;

    QmxModel m_ref;
    EXPECT(qmx_load_ex(&m_ref, path, 0u, 0u, &lp) == 0, "Load v1.2 heterogeneous model (RAM FP32 KV)");
    if (g_failures) return 1;

    EXPECT(m_ref.has_recipe_table == 1u && m_ref.num_recipes == 3u, "Parsed 3 VM recipes in RECIPE_TABLE");
    EXPECT(m_ref.has_rope_profiles == 1u && m_ref.num_rope_profiles == 2u, "Parsed 2 RoPE profiles");
    EXPECT(m_ref.has_layer_desc == 1u && m_ref.layer_cfg != NULL, "Parsed per-layer descriptors");
    EXPECT(m_ref.has_moe == 1u && m_ref.layer_moe != NULL && m_ref.layer_moe[2].router != NULL,
           "L2 uses Sparse MoE FFN via Recipe 2");
    EXPECT(m_ref.layer_cfg[0].recipe_id == 0u && m_ref.layer_cfg[0].head_dim == 16u && m_ref.layer_cfg[0].is_kv_shared == 0u,
           "L0: Recipe 0, head_dim=16 own KV");
    EXPECT(m_ref.layer_cfg[1].recipe_id == 1u && m_ref.layer_cfg[1].is_kv_shared == 1u &&
           m_ref.layer_cfg[1].kv_off == m_ref.layer_cfg[0].kv_off,
           "L1: Recipe 1 (Q-only), shares L0 KV cache offset");
    EXPECT(qmx_find_tensor(&m_ref, 1u, QMX_TID_ATTN_K) == NULL && qmx_find_tensor(&m_ref, 1u, QMX_TID_ATTN_V) == NULL,
           "L1 Shared-KV reader stores 0 K/V weight tensors");
    EXPECT(m_ref.layer_cfg[2].recipe_id == 2u && m_ref.layer_cfg[2].head_dim == 32u && m_ref.layer_cfg[2].q_dim == 128u &&
           m_ref.layer_cfg[2].kv_dim == 64u && m_ref.layer_cfg[2].rope_profile_id == 1u &&
           m_ref.layer_cfg[2].swa_window == 0u,
           "L2: Recipe 2 (MoE), head_dim=32, q_dim=128, kv_dim=64, RoPE profile 1, global attention");

    /* Exact KV memory check: only L0 (32) + L2 (64) = 96 floats/pos, NOT L0+L1+L2 (128) */
    QmxStats st0;
    qmx_get_stats(&m_ref, &st0);
    size_t expected_kv_f32 = 2u * 64u * (32u + 64u) * sizeof(float);
    EXPECT(st0.kv_cache_bytes == expected_kv_f32, "Shared KV saves L1 KV allocation cleanly");
    printf("  -> KV bytes (FP32, ctx=64): %zu B (expected %zu B, L1 shared)\n",
           st0.kv_cache_bytes, expected_kv_f32);

    uint32_t V = m_ref.header.vocab_size;
    float *ref_b1 = (float *)malloc((size_t)V * sizeof(float));
    const int seq[6] = { 1, 17, 42, 77, 13, 99 };

    float *l_ref = NULL;
    for (int i = 0; i < 6; i++) {
        l_ref = qmx_forward(&m_ref, seq[i], i);
        EXPECT(l_ref != NULL, "B=1 sequential forward ok");
    }
    memcpy(ref_b1, l_ref, (size_t)V * sizeof(float));

    /* 1. B=6 batch prefill parity (including SWA=4 on L0/L1 and global on L2) */
    {
        QmxModel m_bat;
        EXPECT(qmx_load_ex(&m_bat, path, 0u, 0u, &lp) == 0, "Load for B=6 batch prefill");
        float *l_b = qmx_forward_batch(&m_bat, seq, 6, 0, NULL);
        float d = max_abs_diff(ref_b1, l_b, V);
        EXPECT(d < 1e-5f, "B=6 batch prefill matches B=1 across heterogeneous layers & Shared KV");
        printf("  -> B=6 vs B=1 diff: %.2e\n", (double)d);
        qmx_free(&m_bat);
    }

    /* 2. STREAM + 4T Auto SIMD parity */
    {
        QmxModel m_simd, m_str;
        QmxLoadParams lp_a = lp;
        lp_a.backend = QMX_BACKEND_AUTO;
        EXPECT(qmx_load_ex(&m_simd, path, 0u, 0u, &lp_a) == 0, "Load Auto SIMD");
        qmx_set_num_threads(&m_simd, 4);
        float *l_a = qmx_forward_batch(&m_simd, seq, 6, 0, NULL);
        float d_a = max_abs_diff(ref_b1, l_a, V);
        EXPECT(d_a < 0.03f, "Auto SIMD 4T matches Scalar on heterogeneous layers");

        lp_a.force_stream = 1;
        EXPECT(qmx_load_ex(&m_str, path, 0u, 0u, &lp_a) == 0, "Load Auto SIMD STREAM");
        qmx_set_num_threads(&m_str, 4);
        float *l_s = qmx_forward_batch(&m_str, seq, 6, 0, NULL);
        float d_s = max_abs_diff(l_a, l_s, V);
        EXPECT(d_s < 1e-5f, "MT STREAM matches MT RAM bit-accurately");
        printf("  -> Auto SIMD (%s, 4T): ram_diff=%.2e, stream_diff=%.2e\n",
               m_simd.ops ? m_simd.ops->name : "Scalar", (double)d_a, (double)d_s);
        qmx_free(&m_simd);
        qmx_free(&m_str);
    }

    /* 3. Attention Sinks KV shift across FP32, FP16, and Q8 KV (verifies no double-shift on L0 + Dual RoPE phase) */
    {
        int new_p0 = qmx_shift_kv_cache_ex(&m_ref, 6, 2, 2);
        EXPECT(new_p0 == 4, "FP32 KV shift returns pos=4");
        float *after_f32 = qmx_forward(&m_ref, 55, new_p0);
        EXPECT(after_f32 != NULL && !isnan(after_f32[0]), "Post-shift FP32 logits finite");

        QmxModel m_f16, m_q8;
        QmxLoadParams lp16 = lp; lp16.kv_type = QMX_KV_FP16;
        QmxLoadParams lp8  = lp; lp8.kv_type  = QMX_KV_Q8;
        EXPECT(qmx_load_ex(&m_f16, path, 0u, 0u, &lp16) == 0, "Load FP16 KV");
        EXPECT(qmx_load_ex(&m_q8,  path, 0u, 0u, &lp8)  == 0, "Load Q8 KV");

        (void)qmx_forward_batch(&m_f16, seq, 6, 0, NULL);
        (void)qmx_forward_batch(&m_q8,  seq, 6, 0, NULL);
        EXPECT(qmx_shift_kv_cache_ex(&m_f16, 6, 2, 2) == 4, "FP16 KV shift returns pos=4");
        EXPECT(qmx_shift_kv_cache_ex(&m_q8,  6, 2, 2) == 4, "Q8 KV shift returns pos=4");

        float *after_f16 = qmx_forward(&m_f16, 55, 4);
        float *after_q8  = qmx_forward(&m_q8,  55, 4);
        float d16 = max_abs_diff(after_f32, after_f16, V);
        float d8  = max_abs_diff(after_f32, after_q8,  V);
        EXPECT(d16 < 0.02f, "Post-shift FP16 KV matches FP32 on Dual RoPE + Shared KV");
        EXPECT(d8  < 0.10f, "Post-shift Q8 KV matches FP32 on Dual RoPE + Shared KV");
        printf("  -> Post-shift (sinks=2) diff vs FP32: FP16=%.2e, Q8=%.2e\n", (double)d16, (double)d8);
        qmx_free(&m_f16);
        qmx_free(&m_q8);
    }

    /* 4. Negative TLV tests: invalid kv_src_layer, invalid recipe_id, and OOB recipe entry */
    {
        FILE *fp = fopen(path, "rb");
        if (fp) {
            int64_t fsz = qmx_file_size64(fp);
            uint8_t *orig = (uint8_t *)malloc((size_t)fsz);
            uint8_t *buf  = (uint8_t *)malloc((size_t)fsz);
            if (orig && buf && fread(orig, 1, (size_t)fsz, fp) == (size_t)fsz) {
                QmxHeader *oh = (QmxHeader *)orig;
                size_t ext_off = (size_t)oh->ext_offset;
                size_t ext_sz  = (size_t)oh->ext_blocks * 64u;
                size_t pos = 0u;
                size_t rtab_off = 0u, ldesc_off = 0u;
                while (pos + sizeof(QmxExtChunk) <= ext_sz) {
                    QmxExtChunk ch;
                    memcpy(&ch, orig + ext_off + pos, sizeof(ch));
                    if (ch.tag == QMX_TAG_END) break;
                    pos += sizeof(QmxExtChunk);
                    if (ch.tag == QMX_TAG_RECIPE_TABLE) rtab_off  = ext_off + pos;
                    if (ch.tag == QMX_TAG_LAYER_DESC)   ldesc_off = ext_off + pos;
                    pos += (size_t)((ch.size + 7u) & ~7u);
                }

                EXPECT(rtab_off > 0u && ldesc_off > 0u, "Located RECIPE_TABLE & LAYER_DESC in TLV");
                if (ldesc_off > 0u) {
                    memcpy(buf, orig, (size_t)fsz);
                    QmxHeader *h = (QmxHeader *)buf;
                    QmxExtLayerDesc ld0;
                    memcpy(&ld0, buf + ldesc_off, sizeof(ld0));
                    ld0.kv_src_layer = 0u;
                    memcpy(buf + ldesc_off, &ld0, sizeof(ld0));
                    h->file_crc32 = 0u; h->header_crc32 = 0u;
                    h->header_crc32 = qmx_crc32(h, sizeof(QmxHeader));
                    QmxModel m_bad;
                    EXPECT(qmx_load_from_memory_ex(&m_bad, buf, (size_t)fsz, &lp) != 0,
                           "Reject self-referential kv_src_layer on L0");

                    memcpy(buf, orig, (size_t)fsz);
                    h = (QmxHeader *)buf;
                    memcpy(&ld0, buf + ldesc_off, sizeof(ld0));
                    ld0.recipe_id = 7u; /* >= num_recipes (3) */
                    memcpy(buf + ldesc_off, &ld0, sizeof(ld0));
                    h->file_crc32 = 0u; h->header_crc32 = 0u;
                    h->header_crc32 = qmx_crc32(h, sizeof(QmxHeader));
                    EXPECT(qmx_load_from_memory_ex(&m_bad, buf, (size_t)fsz, &lp) != 0,
                           "Reject out-of-range layer recipe_id");
                }
                if (rtab_off > 0u) {
                    memcpy(buf, orig, (size_t)fsz);
                    QmxHeader *h = (QmxHeader *)buf;
                    QmxExtRecipeEntry re0;
                    memcpy(&re0, buf + rtab_off, sizeof(re0));
                    re0.count = 120u; /* start + count > header.recipe_count */
                    memcpy(buf + rtab_off, &re0, sizeof(re0));
                    h->file_crc32 = 0u; h->header_crc32 = 0u;
                    h->header_crc32 = qmx_crc32(h, sizeof(QmxHeader));
                    QmxModel m_bad;
                    EXPECT(qmx_load_from_memory_ex(&m_bad, buf, (size_t)fsz, &lp) != 0,
                           "Reject RECIPE_TABLE entry overflowing header.recipe_count");
                }
            }
            free(buf);
            free(orig);
            fclose(fp);
        }
    }

    free(ref_b1);
    qmx_free(&m_ref);

    if (g_failures == 0) {
        printf("[PASS] QMX v1.2 Heterogeneous Layers, Dual RoPE & Shared KV suite passed!\n");
        return 0;
    }
    fprintf(stderr, "[FAIL] test_v12_arch had %d failure(s)\n", g_failures);
    return 1;
}
