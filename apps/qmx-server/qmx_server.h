/*
 * Copyright 2026 1WhiteFox
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef QMX_SERVER_H
#define QMX_SERVER_H

#include "../common/qmx_app_common.h"
#include <stddef.h>
#include <stdint.h>
#if defined(_WIN32)
typedef void *qmx_srv_lock_t;
#else
#include <pthread.h>
typedef pthread_mutex_t qmx_srv_lock_t;
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const char   *host;
    uint16_t      port;
    const char   *model_uri;
    const char   *model_alias;
    const char   *plugin_dir;
    QmxLoadParams load_params;
    QmxGenParams  default_gen;
    int           verify_crc;
    size_t        max_body_bytes;
    int           quiet;
} QmxServerConfig;

typedef struct {
    QmxModel        model;
    QmxTokenizer    tok;
    int             has_tok;
    QmxChatTemplate chat_tpl;
    QmxServerConfig cfg;
    char            model_id[128];
    char            active_model_path[512];
    char            model_dir[256];
    QmxBackend      requested_backend;
    int             requested_threads;
    uint16_t        bound_port;
    intptr_t        listen_fd;
    volatile int    stop_flag;
    qmx_srv_lock_t  infer_lock;
    int             lock_inited;
    uint64_t        requests_total;
    uint64_t        completions_total;
    int            *kv_tokens;
    int             kv_len;
    int             kv_cap;
    uint64_t        kv_cache_hits;
    uint64_t        kv_cache_reused_tokens;
} QmxServer;

QmxServerConfig qmx_server_config_default(void);
int             qmx_server_init(QmxServer *srv, const QmxServerConfig *cfg);
int             qmx_server_serve(QmxServer *srv);
void            qmx_server_stop(QmxServer *srv);
void            qmx_server_free(QmxServer *srv);

#ifdef __cplusplus
}
#endif

#endif
