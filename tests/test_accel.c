/*
 * Copyright 2026 1WhiteFox
 * SPDX-License-Identifier: Apache-2.0
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "../include/qmx.h"
#include "../include/qmx_runtime.h"
#include "../include/qmx_plugin.h"
#include "../plugins/qmx_plugin_mock_accel.h"

static int g_failures = 0;

#define EXPECT(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "[FAIL] %s (line %d)\n", msg, __LINE__); \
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

typedef struct {
    float   *ref_logits;
    uint32_t vocab;
    int      calls;
    float    max_diff;
} CbCtx;

static int collect_cb(int tok_idx, int pos, const float *logits, uint32_t vocab, void *user) {
    (void)pos;
    CbCtx *c = (CbCtx *)user;
    if (c->ref_logits && c->calls == 0) {
        memcpy(c->ref_logits + (size_t)tok_idx * vocab, logits, (size_t)vocab * sizeof(float));
    } else if (c->ref_logits) {
        float d = max_abs_diff(c->ref_logits + (size_t)tok_idx * vocab, logits, vocab);
        if (d > c->max_diff) c->max_diff = d;
    }
    c->calls++;
    return 0;
}

static int collect_ref_cb(int tok_idx, int pos, const float *logits, uint32_t vocab, void *user) {
    (void)pos;
    CbCtx *c = (CbCtx *)user;
    memcpy(c->ref_logits + (size_t)tok_idx * vocab, logits, (size_t)vocab * sizeof(float));
    c->calls++;
    return 0;
}

static int compare_cb(int tok_idx, int pos, const float *logits, uint32_t vocab, void *user) {
    (void)pos;
    CbCtx *c = (CbCtx *)user;
    float d = max_abs_diff(c->ref_logits + (size_t)tok_idx * vocab, logits, vocab);
    if (d > c->max_diff) c->max_diff = d;
    c->calls++;
    return 0;
}

static void run_parity_suite(const char *model_path, const char *label,
                             const char *accel_name, const char *accel_opts,
                             QmxKvType kv_type, int force_stream,
                             int expect_layers, int expect_head, int expect_host_attn, int expect_matmul) {
    QmxModel m_ref, m_acc;
    QmxLoadParams lp_ref = qmx_load_params_default();
    lp_ref.backend      = QMX_BACKEND_SCALAR;
    lp_ref.kv_type      = kv_type;
    lp_ref.force_stream = force_stream;

    QmxLoadParams lp_acc = lp_ref;
    lp_acc.accel      = accel_name;
    lp_acc.accel_opts = accel_opts;

    qmx_plugin_mock_accel_reset_counters();
    EXPECT(qmx_load_ex(&m_ref, model_path, 0, 0, &lp_ref) == 0, "Load CPU reference model");
    EXPECT(qmx_load_ex(&m_acc, model_path, 0, 0, &lp_acc) == 0, "Load accelerated model");
    if (g_failures) {
        qmx_free(&m_ref);
        qmx_free(&m_acc);
        return;
    }

    QmxModelInfo info;
    qmx_get_model_info(&m_ref, &info);
    uint32_t V = info.vocab_size;

    char status[128];
    qmx_accel_format_status(&m_acc, status, sizeof(status));
    EXPECT(status[0] != '\0', "Accelerator status string is non-empty");

    /* 1. Single-token decode parity + KV accumulation across 6 steps */
    const int seq[6] = { 1, 5, 12, 23, 7, 19 };
    float worst_dec = 0.0f;
    for (int p = 0; p < 6; p++) {
        float *l_ref = qmx_forward(&m_ref, seq[p], p);
        float *l_acc = qmx_forward(&m_acc, seq[p], p);
        float d = max_abs_diff(l_ref, l_acc, V);
        if (d > worst_dec) worst_dec = d;
    }
    EXPECT(worst_dec < 2e-4f, "Decode B=1 parity matches CPU Scalar");

    /* 2. Attention Sinks KV-cache shift parity */
    int pos_r = qmx_shift_kv_cache_ex(&m_ref, 6, 2, 2);
    int pos_a = qmx_shift_kv_cache_ex(&m_acc, 6, 2, 2);
    EXPECT(pos_r == 4 && pos_a == 4, "KV shift returns expected new pos");
    {
        float *l_ref = qmx_forward(&m_ref, 33, 4);
        float *l_acc = qmx_forward(&m_acc, 33, 4);
        float d = max_abs_diff(l_ref, l_acc, V);
        EXPECT(d < 2e-4f, "Post-KV-shift (Attention Sinks) logits match CPU Scalar");
    }

    /* 3. Batch prefill (B=4) + callback (PPL) parity */
    const int batch_toks[4] = { 1, 9, 14, 28 };
    float *ref_all = (float *)calloc(4u * (size_t)V, sizeof(float));
    EXPECT(ref_all != NULL, "Allocate ref logits buffer");
    if (ref_all) {
        int pr = 0, pa = 0;
        CbCtx cr = { ref_all, V, 0, 0.0f };
        CbCtx ca = { ref_all, V, 0, 0.0f };
        (void)collect_cb;
        qmx_accel_kv_truncate(&m_acc, 0);
        qmx_forward_batch_cb(&m_ref, batch_toks, 4, &pr, 0, collect_ref_cb, &cr, NULL);
        qmx_forward_batch_cb(&m_acc, batch_toks, 4, &pa, 0, compare_cb, &ca, NULL);
        EXPECT(pr == 4 && pa == 4, "Batch positions advance identically");
        EXPECT(cr.calls == 4 && ca.calls == 4, "Batch callback invoked for all 4 tokens");
        EXPECT(ca.max_diff < 2e-4f, "Batch prefill (B=4) logits match CPU Scalar");
        free(ref_all);
    }

    const QmxMockAccelCounters *cnt = qmx_plugin_mock_accel_counters();
    if (expect_layers)    EXPECT(cnt->exec_layers_calls > 0u, "exec_layers was invoked");
    if (expect_head)      EXPECT(cnt->exec_lm_head_calls > 0u, "exec_lm_head was invoked");
    if (expect_host_attn) EXPECT(cnt->host_rope_attn_calls > 0u, "host_ops.exec_rope_attn was invoked");
    if (expect_matmul)    EXPECT(cnt->exec_matmul_calls > 0u, "exec_matmul was invoked");

    printf("  -> [%s] %s | worst_dec=%.2e\n", label, status, worst_dec);

    qmx_free(&m_ref);
    qmx_free(&m_acc);
    EXPECT(cnt->unbind_calls == 1u, "unbind_model called cleanly on qmx_free");
}

int main(int argc, char **argv) {
    const char *model_path = (argc > 1) ? argv[1] : "test_q4.qmx";
    const char *plugin_dir = (argc > 2) ? argv[2] : NULL;

    printf("=== QMX Accelerator ABI v1.1 Test Suite ===\n");

    /* 1. Static registration of ABI v1.1 mock_accel */
    EXPECT(qmx_plugin_register(qmx_plugin_mock_accel_desc()) == 0, "Register mock_accel (ABI v1.1)");
    EXPECT(qmx_plugin_find_accel("auto") != NULL, "Find accel by 'auto'");
    EXPECT(qmx_plugin_find_accel("mock") != NULL, "Find accel by kind 'mock'");
    EXPECT(qmx_plugin_find_accel("mock_accel") != NULL, "Find accel by name 'mock_accel'");

    /* Mode 1: Full GPU Resident (all layers + lm_head + device KV) */
    run_parity_suite(model_path, "Full GPU (all + head)", "mock", "mode=full,layers=all,lm_head=1",
                     QMX_KV_FP32, 0, 1, 1, 0, 0);

    /* Mode 2: Partial Hybrid Offload (1 layer on device, rest + head on CPU) */
    run_parity_suite(model_path, "Partial Offload (1L)", "auto", "mode=full,layers=1,lm_head=0",
                     QMX_KV_FP32, 0, 1, 0, 0, 0);

    /* Mode 3: Tier-0 Hybrid (device compute + host_ops.exec_rope_attn on FP32, FP16, Q8 KV) */
    run_parity_suite(model_path, "Tier-0 Hybrid FP32 KV", "mock", "mode=hybrid,layers=all,lm_head=0",
                     QMX_KV_FP32, 0, 1, 0, 1, 0);
    run_parity_suite(model_path, "Tier-0 Hybrid FP16 KV", "mock", "mode=hybrid,layers=all,lm_head=0",
                     QMX_KV_FP16, 0, 1, 0, 1, 0);
    run_parity_suite(model_path, "Tier-0 Hybrid Q8 KV", "mock", "mode=hybrid,layers=all,lm_head=0",
                     QMX_KV_Q8, 0, 1, 0, 1, 0);

    /* Mode 4: MatMul-only (NPU / single-op offload) */
    run_parity_suite(model_path, "MatMul-Only (NPU)", "mock", "mode=matmul",
                     QMX_KV_FP32, 0, 0, 0, 0, 1);

    /* Mode 5: Direct STREAM -> Device upload via model_view->reader */
    run_parity_suite(model_path, "STREAM Direct Upload", "mock", "mode=full,layers=all,lm_head=1",
                     QMX_KV_FP32, 1, 1, 1, 0, 0);

    /* Mode 6: OOM fallback to CPU */
    {
        QmxModel m_ref, m_oom;
        QmxLoadParams lp = qmx_load_params_default();
        lp.backend = QMX_BACKEND_SCALAR;
        EXPECT(qmx_load_ex(&m_ref, model_path, 0, 0, &lp) == 0, "Load CPU ref for OOM test");
        lp.accel      = "mock";
        lp.accel_opts = "fail=oom";
        EXPECT(qmx_load_ex(&m_oom, model_path, 0, 0, &lp) == 0, "OOM bind falls back cleanly to CPU");
        char status[64];
        qmx_accel_format_status(&m_oom, status, sizeof(status));
        EXPECT(status[0] == '\0', "No accel attached after OOM fallback");
        QmxModelInfo info;
        qmx_get_model_info(&m_ref, &info);
        float d = max_abs_diff(qmx_forward(&m_ref, 1, 0), qmx_forward(&m_oom, 1, 0), info.vocab_size);
        EXPECT(d == 0.0f, "OOM fallback matches CPU bit-for-bit");
        qmx_free(&m_ref);
        qmx_free(&m_oom);
    }

    qmx_plugin_clear_all();

    /* 2. Dynamic .so loading of ABI v1.1 accel + ABI v1.0 backwards compat */
    if (plugin_dir && plugin_dir[0] != '\0') {
        char so_path[512];
        snprintf(so_path, sizeof(so_path), "%s/libqmx_mock_accel.so", plugin_dir);
        EXPECT(qmx_plugin_load_shared(so_path) == 0, "dlopen libqmx_mock_accel.so (ABI v1.1)");
        snprintf(so_path, sizeof(so_path), "%s/libqmx_token_ban.so", plugin_dir);
        EXPECT(qmx_plugin_load_shared(so_path) == 0, "dlopen libqmx_token_ban.so (ABI v1.0 compat)");

        QmxModel m_ref, m_so;
        QmxLoadParams lp = qmx_load_params_default();
        lp.backend = QMX_BACKEND_SCALAR;
        EXPECT(qmx_load_ex(&m_ref, model_path, 0, 0, &lp) == 0, "Load CPU ref for .so test");
        lp.accel      = "mock";
        lp.accel_opts = "mode=full,layers=all,lm_head=1";
        EXPECT(qmx_load_ex(&m_so, model_path, 0, 0, &lp) == 0, "Load model via dynamic .so accel");
        char st[128];
        qmx_accel_format_status(&m_so, st, sizeof(st));
        EXPECT(strstr(st, "MockAccel(full") != NULL, "Dynamic .so accel status valid");
        QmxModelInfo info;
        qmx_get_model_info(&m_ref, &info);
        float d = max_abs_diff(qmx_forward(&m_ref, 1, 0), qmx_forward(&m_so, 1, 0), info.vocab_size);
        EXPECT(d < 2e-4f, "Dynamic .so accel logits match CPU Scalar");
        qmx_free(&m_ref);
        qmx_free(&m_so);
        qmx_plugin_unload_all_shared();
    }

    if (g_failures == 0) {
        printf("[PASS] QMX Accelerator ABI v1.1 (Full, Partial, Tier-0 Hybrid FP32/FP16/Q8, MatMul, STREAM, OOM, .so) passed!\n");
        return 0;
    }
    fprintf(stderr, "[FAIL] %d failure(s) in test_accel\n", g_failures);
    return 1;
}
