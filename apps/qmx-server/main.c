/*
 * Copyright 2026 1WhiteFox
 * SPDX-License-Identifier: Apache-2.0
 */

#include "qmx_server.h"
#include "../common/qmx_session.h"
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static QmxServer *g_active_srv = NULL;

static void on_sigint(int sig) {
    (void)sig;
    if (g_active_srv) {
        qmx_server_stop(g_active_srv);
    }
}

static void print_usage(const char *prog) {
    fprintf(stderr,
            "Usage: %s -m <model.qmx|http://...> [options]\n"
            "  --host <addr>         Bind address (default: 127.0.0.1)\n"
            "  --port <port>         Listen port (default: 8080)\n"
            "  --alias <name>        Public model ID in /v1/models\n"
            "  -c <ctx>              Override context length\n"
            "  -n <tokens>           Default max generated tokens (default: 256)\n"
            "  -t <temp>             Default temperature (default: 0.7)\n"
            "  -p <top_p>            Default top-p (default: 0.9)\n"
            "  -k <top_k>            Default top-k (default: 40)\n"
            "  -b <backend>          SIMD backend (auto, avx512, avx2, neon, scalar, ...)\n"
            "  -j <threads>          Worker threads (0 = auto)\n"
            "  --kv8 | --kv16        Use INT8 or FP16 KV-cache\n"
            "  --stream              Force disk/HTTP streaming mode\n"
            "  --verify-crc          Verify cartridge CRC32 before starting\n"
            "  --plugin <file>       Load a single shared plugin (.so/.dll)\n"
            "  --plugin-dir <dir>    Load shared plugins (.so/.dll)\n"
            "  --accel <name>        Accelerator plugin name/kind (e.g. auto, gpa, mock)\n"
            "  --accel-opts <opts>   Accelerator options string\n",
            prog);
}

int main(int argc, char **argv) {
    qmx_app_init_utf8_args(&argc, &argv);
    QmxServerConfig cfg = qmx_server_config_default();
    cfg.default_gen.max_tokens = 256;
    int threads = 0;
    const char *cli_plugins[16];
    int cli_plugin_cnt = 0;

    for (int i = 1; i < argc; i++) {
        if ((strcmp(argv[i], "-m") == 0 || strcmp(argv[i], "--model") == 0) && i + 1 < argc) {
            cfg.model_uri = argv[++i];
        } else if (strcmp(argv[i], "--host") == 0 && i + 1 < argc) {
            cfg.host = argv[++i];
        } else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) {
            cfg.port = (uint16_t)qmx_app_parse_u32(argv[++i], 65535u, 8080u);
        } else if (strcmp(argv[i], "--alias") == 0 && i + 1 < argc) {
            cfg.model_alias = argv[++i];
        } else if (strcmp(argv[i], "-c") == 0 && i + 1 < argc) {
            cfg.load_params.override_max_seq = qmx_app_parse_u32(argv[++i], 1048576u, 0u);
        } else if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            cfg.default_gen.max_tokens = qmx_app_parse_i32(argv[++i], 1, 65536, 256);
        } else if (strcmp(argv[i], "-t") == 0 && i + 1 < argc) {
            cfg.default_gen.temp = qmx_app_parse_f32(argv[++i], 0.0f, 10.0f, 0.7f);
        } else if (strcmp(argv[i], "-p") == 0 && i + 1 < argc) {
            cfg.default_gen.top_p = qmx_app_parse_f32(argv[++i], 0.01f, 1.0f, 0.9f);
        } else if (strcmp(argv[i], "-k") == 0 && i + 1 < argc) {
            cfg.default_gen.top_k = qmx_app_parse_i32(argv[++i], 0, 100000, 40);
        } else if (strcmp(argv[i], "-b") == 0 && i + 1 < argc) {
            cfg.load_params.backend = qmx_app_parse_backend(argv[++i]);
        } else if (strcmp(argv[i], "-j") == 0 && i + 1 < argc) {
            threads = qmx_app_parse_i32(argv[++i], 0, 256, 0);
        } else if (strcmp(argv[i], "--kv8") == 0) {
            cfg.load_params.kv_type = QMX_KV_Q8;
        } else if (strcmp(argv[i], "--kv16") == 0) {
            cfg.load_params.kv_type = QMX_KV_FP16;
        } else if (strcmp(argv[i], "--stream") == 0) {
            cfg.load_params.force_stream = 1;
        } else if (strcmp(argv[i], "--verify-crc") == 0) {
            cfg.verify_crc = 1;
        } else if (strcmp(argv[i], "--plugin") == 0 && i + 1 < argc) {
            if (cli_plugin_cnt < 16) cli_plugins[cli_plugin_cnt++] = argv[++i];
            else i++;
        } else if (strcmp(argv[i], "--plugin-dir") == 0 && i + 1 < argc) {
            cfg.plugin_dir = argv[++i];
        } else if (strcmp(argv[i], "--accel") == 0 && i + 1 < argc) {
            cfg.load_params.accel = argv[++i];
        } else if (strcmp(argv[i], "--accel-opts") == 0 && i + 1 < argc) {
            cfg.load_params.accel_opts = argv[++i];
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            print_usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            print_usage(argv[0]);
            return 1;
        }
    }

    char auto_model[256];
    auto_model[0] = '\0';
    if (!cfg.model_uri) {
        QmxSession *scan = (QmxSession *)calloc(1u, sizeof(QmxSession));
        if (scan) {
            if (qmx_session_scan_models(scan, ".") > 0) {
                strncpy(auto_model, scan->models[0], sizeof(auto_model) - 1u);
                auto_model[sizeof(auto_model) - 1u] = '\0';
                cfg.model_uri = auto_model;
                fprintf(stderr, "[QMX-Server] Auto-selected cartridge: %s\n", auto_model);
            }
            free(scan);
        }
    }
    if (!cfg.model_uri) {
        fprintf(stderr, "No .qmx model specified or found in current directory.\n");
        print_usage(argv[0]);
        return 1;
    }

    for (int i = 0; i < cli_plugin_cnt; i++) {
        (void)qmx_plugin_load_shared(cli_plugins[i]);
    }

    QmxServer srv;
    if (qmx_server_init(&srv, &cfg) != 0) {
        fprintf(stderr, "Error: failed to initialize QMX server with model '%s'\n", cfg.model_uri);
        qmx_plugin_unload_all_shared();
        qmx_plugin_clear_all();
        return 1;
    }
    QmxModelInfo info;
    qmx_get_model_info(&srv.model, &info);
    if (cfg.load_params.backend == QMX_BACKEND_AUTO && info.hidden_dim >= 256u) {
        QmxBackend tuned = qmx_autotune_backend(info.hidden_dim, info.intermediate_dim);
        if (tuned != info.backend) {
            qmx_bind_backend_ops(&srv.model, tuned);
            qmx_get_model_info(&srv.model, &info);
        }
    }
    srv.requested_threads = (threads > 0) ? threads : 0;
    if (threads <= 0) {
        threads = qmx_recommend_threads(&srv.model);
    }
    qmx_set_num_threads(&srv.model, threads);
    qmx_get_model_info(&srv.model, &info);

    fprintf(stderr, "[QMX-Server] Listening on http://%s:%u | model=%s | backend=%s | threads=%d | ctx=%u | tpl=%d\n",
            srv.cfg.host, (unsigned)srv.bound_port, srv.model_id,
            srv.model.ops ? srv.model.ops->name : "Scalar",
            info.num_threads, info.max_seq_len, (int)srv.chat_tpl);
    fprintf(stderr, "[QMX-Server] Web UI ready: http://%s:%u/ (Ctrl+C to stop)\n",
            srv.cfg.host, (unsigned)srv.bound_port);
    {
        char accel_st[128];
        qmx_accel_format_status(&srv.model, accel_st, sizeof(accel_st));
        if (accel_st[0] != '\0') {
            fprintf(stderr, "[QMX-Accel] %s\n", accel_st);
        }
    }

    g_active_srv = &srv;
    signal(SIGINT, on_sigint);
    signal(SIGTERM, on_sigint);

    (void)qmx_server_serve(&srv);

    g_active_srv = NULL;
    qmx_server_free(&srv);
    qmx_plugin_unload_all_shared();
    qmx_plugin_clear_all();
    return 0;
}
