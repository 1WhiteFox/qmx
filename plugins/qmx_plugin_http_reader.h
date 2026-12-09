/*
 * Copyright 2026 1WhiteFox
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef QMX_PLUGIN_HTTP_READER_H
#define QMX_PLUGIN_HTTP_READER_H

#include "../include/qmx_plugin.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint64_t http_requests;
    uint64_t bytes_downloaded;
    uint64_t cache_hits;
    uint64_t reconnects;
} QmxHttpReaderStats;

const QmxPluginDesc *qmx_plugin_http_reader_desc(void);
int                  qmx_plugin_http_reader_open(const char *uri, QmxReader *out_reader);
void                 qmx_plugin_http_reader_get_stats(const QmxReader *reader, QmxHttpReaderStats *out_stats);
void                 qmx_plugin_http_reader_get_global_stats(QmxHttpReaderStats *out_stats);
void                 qmx_plugin_http_reader_reset_global_stats(void);

#ifdef __cplusplus
}
#endif

#endif
