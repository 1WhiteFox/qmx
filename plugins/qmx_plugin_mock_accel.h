/*
 * Copyright 2026 1WhiteFox
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef QMX_PLUGIN_MOCK_ACCEL_H
#define QMX_PLUGIN_MOCK_ACCEL_H

#include "../include/qmx_plugin.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint64_t bind_calls;
    uint64_t bind_v2_calls;
    uint64_t unbind_calls;
    uint64_t exec_layers_calls;
    uint64_t exec_layers_v2_calls;
    uint64_t exec_lm_head_calls;
    uint64_t exec_matmul_calls;
    uint64_t host_rope_attn_calls;
    uint64_t kv_shift_calls;
    uint64_t kv_truncate_calls;
    uint64_t probe_calls;
} QmxMockAccelCounters;

const QmxPluginDesc        *qmx_plugin_mock_accel_desc(void);
const QmxPluginDesc        *qmx_plugin_mock_accel_v12_desc(void);
void                        qmx_plugin_mock_accel_reset_counters(void);
const QmxMockAccelCounters *qmx_plugin_mock_accel_counters(void);

#ifdef __cplusplus
}
#endif

#endif
