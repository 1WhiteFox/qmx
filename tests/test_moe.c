/*
 * Copyright 2026 1WhiteFox
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../include/qmx.h"
#include "../include/qmx_runtime.h"
#include "../include/qmx_plugin.h"
#include "../plugins/qmx_plugin_mock_accel.h"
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
    const char *path = (argc > 1) ? argv[1] : "test_moe_q4.qmx";

    printf("=== QMX v1.2 Sparse MoE Test Suite ===\n");

    /* 0. CRC32 check on v1.2 MoE cartridge */
    {
        uint32_t stored = 0u, calc = 0u;
        EXPECT(qmx_verify_crc_file(path, 0u, 0u, &stored, &calc) == 0 && stored != 0u && stored == calc,
               "MoE v1.2 cartridge passes full CRC32 verification");
    }

    /* 1. RAM Scalar baseline (B=1 sequential) */
    QmxModel m_ref;
    QmxLoadParams lp = qmx_load_params_default();
    lp.override_max_seq = 64u;
    lp.backend          = QMX_BACKEND_SCALAR;
    lp.kv_type          = QMX_KV_FP32;
    EXPECT(qmx_load_ex(&m_ref, path, 0u, 0u, &lp) == 0, "Load MoE cartridge in RAM Scalar mode");
    if (g_failures) return 1;

    EXPECT(m_ref.has_moe == 1u && m_ref.has_critical_ext == 1u, "MoE TLV parsed and flagged critical");
    EXPECT(m_ref.moe_cfg.num_experts == 4u && m_ref.moe_cfg.top_k == 2u, "MoE topology 4 experts / top_k=2");

    uint32_t V = m_ref.header.vocab_size;
    float *ref_b1 = (float *)malloc((size_t)V * sizeof(float));
    EXPECT(ref_b1 != NULL, "Alloc ref logits");

    const int prompt[4] = { 1, 42, 77, 13 };
    float *l_ref = NULL;
    for (int i = 0; i < 4; i++) {
        l_ref = qmx_forward(&m_ref, prompt[i], i);
        EXPECT(l_ref != NULL, "RAM Scalar B=1 forward ok");
    }
    memcpy(ref_b1, l_ref, (size_t)V * sizeof(float));

    /* 2. Batch prefill (B=4) with expert grouping matches B=1 */
    {
        QmxModel m_bat;
        EXPECT(qmx_load_ex(&m_bat, path, 0u, 0u, &lp) == 0, "Load MoE for B=4 batch prefill");
        float *l_bat = qmx_forward_batch(&m_bat, prompt, 4, 0, NULL);
        float d = max_abs_diff(ref_b1, l_bat, V);
        EXPECT(d < 1e-5f, "MoE B=4 grouped batch prefill matches B=1 bit-accurately");
        printf("  -> B=4 vs B=1 diff: %.2e\n", (double)d);
        qmx_free(&m_bat);
    }

    /* 3. STREAM mode: bit-exact parity AND sparse disk reads (< full payload) */
    {
        QmxModel m_str;
        QmxLoadParams lp_s = lp;
        lp_s.force_stream  = 1;
        lp_s.max_ram_bytes = 0u;
        EXPECT(qmx_load_ex(&m_str, path, 0u, 0u, &lp_s) == 0, "Load MoE in STREAM mode");
        qmx_reset_stats(&m_str);
        float *l_s = NULL;
        for (int i = 0; i < 4; i++) {
            l_s = qmx_forward(&m_str, prompt[i], i);
        }
        float d_s = max_abs_diff(ref_b1, l_s, V);
        EXPECT(d_s < 1e-5f, "MoE STREAM B=1 matches RAM bit-accurately");

        qmx_reset_stats(&m_str);
        (void)qmx_forward(&m_str, 99, 4);
        QmxStats st;
        qmx_get_stats(&m_str, &st);
        uint64_t full_banks_bytes = 0u;
        for (uint32_t l = 0u; l < m_str.header.num_layers; l++) {
            full_banks_bytes += m_str.layer_moe[l].gate->data_size
                              + m_str.layer_moe[l].up->data_size
                              + m_str.layer_moe[l].down->data_size;
        }
        EXPECT(st.disk_reads > 0u && st.disk_bytes_read < m_str.payload_size_64,
               "Sparse MoE STREAM reads strictly less than full model payload per token");
        printf("  -> STREAM B=1 diff: %.2e | 1-tok read=%llu B vs full_moe_banks=%llu B (payload=%llu B)\n",
               (double)d_s, (unsigned long long)st.disk_bytes_read,
               (unsigned long long)full_banks_bytes, (unsigned long long)m_str.payload_size_64);
        qmx_free(&m_str);
    }

    /* 4. Multi-threaded (4 threads) + Auto SIMD (AVX-512/AVX2/NEON) RAM & STREAM parity */
    {
        QmxModel m_simd, m_str_mt;
        QmxLoadParams lp_a = lp;
        lp_a.backend = QMX_BACKEND_AUTO;
        EXPECT(qmx_load_ex(&m_simd, path, 0u, 0u, &lp_a) == 0, "Load MoE with Auto SIMD");
        qmx_set_num_threads(&m_simd, 4);
        float *l_a = qmx_forward_batch(&m_simd, prompt, 4, 0, NULL);
        float d_a = max_abs_diff(ref_b1, l_a, V);
        EXPECT(d_a < 1e-3f, "MoE Auto SIMD (4T, B=4) matches Scalar reference");

        lp_a.force_stream = 1;
        EXPECT(qmx_load_ex(&m_str_mt, path, 0u, 0u, &lp_a) == 0, "Load MoE STREAM with Auto SIMD (4T)");
        qmx_set_num_threads(&m_str_mt, 4);
        float *l_sm = qmx_forward_batch(&m_str_mt, prompt, 4, 0, NULL);
        float d_sm = max_abs_diff(l_a, l_sm, V);
        EXPECT(d_sm < 1e-5f, "MoE MT STREAM (4T, B=4) matches MT RAM bit-accurately");
        printf("  -> Auto SIMD (%s, 4T): ram_diff=%.2e, stream_diff=%.2e\n",
               m_simd.ops ? m_simd.ops->name : "Scalar", (double)d_a, (double)d_sm);
        qmx_free(&m_simd);
        qmx_free(&m_str_mt);
    }

    /* 5. Plugin ABI v1.1 safety guard: full-layer v1.1 accel safely falls back to CPU on critical v1.2 MoE */
    {
        qmx_plugin_clear_all();
        EXPECT(qmx_plugin_register(qmx_plugin_mock_accel_desc()) == 0, "Register mock_accel");
        QmxModel m_acc;
        QmxLoadParams lp_acc = lp;
        lp_acc.accel      = "mock";
        lp_acc.accel_opts = "mode=full,layers=all,lm_head=1";
        EXPECT(qmx_load_ex(&m_acc, path, 0u, 0u, &lp_acc) == 0, "Load MoE with v1.1 accel falls back to CPU");
        char st_buf[64];
        qmx_accel_format_status(&m_acc, st_buf, sizeof(st_buf));
        EXPECT(st_buf[0] == '\0', "v1.1 full-layer accel not bound on critical v1.2 MoE cartridge");
        float *l_fb = qmx_forward_batch(&m_acc, prompt, 4, 0, NULL);
        EXPECT(max_abs_diff(ref_b1, l_fb, V) < 1e-5f, "CPU fallback on MoE produces exact logits");
        qmx_free(&m_acc);
        qmx_plugin_clear_all();
    }

    /* 6. Negative test: invalid QMX_TAG_MOE_CONFIG (top_k > num_experts) rejected */
    {
        FILE *fp = fopen(path, "rb");
        EXPECT(fp != NULL, "Open MoE file for negative TLV test");
        if (fp) {
            int64_t fsz = qmx_file_size64(fp);
            uint8_t *buf = (uint8_t *)malloc((size_t)fsz);
            if (buf && fread(buf, 1, (size_t)fsz, fp) == (size_t)fsz) {
                QmxHeader *h = (QmxHeader *)buf;
                size_t moe_off = (size_t)h->ext_offset + sizeof(QmxExtChunk);
                QmxExtMoEConfig bad_mc;
                memcpy(&bad_mc, buf + moe_off, sizeof(bad_mc));
                bad_mc.top_k = (uint16_t)(bad_mc.num_experts + 1u);
                memcpy(buf + moe_off, &bad_mc, sizeof(bad_mc));
                h->file_crc32 = 0u;
                h->header_crc32 = 0u;
                h->header_crc32 = qmx_crc32(h, sizeof(QmxHeader));

                QmxModel m_bad;
                EXPECT(qmx_load_from_memory_ex(&m_bad, buf, (size_t)fsz, &lp) != 0,
                       "Reject MoE TLV with top_k > num_experts");
            }
            free(buf);
            fclose(fp);
        }
    }

    free(ref_b1);
    qmx_free(&m_ref);

    if (g_failures == 0) {
        printf("[PASS] QMX v1.2 Sparse MoE (RAM/STREAM, sparse reads, B=4 grouping, 4T SIMD, ABI guard) passed!\n");
        return 0;
    }
    fprintf(stderr, "[FAIL] test_moe had %d failure(s)\n", g_failures);
    return 1;
}
