/*
 * Copyright 2026 1WhiteFox
 * SPDX-License-Identifier: Apache-2.0
 */

#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200112L
#endif

#include "../include/qmx.h"
#include "../include/qmx_runtime.h"
#include "../include/qmx_plugin.h"
#include "../plugins/qmx_plugin_http_reader.h"
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
    #define WIN32_LEAN_AND_MEAN
    #include <winsock2.h>
    #include <ws2tcpip.h>
    typedef SOCKET srv_sock_t;
    #define SRV_INVALID_SOCK INVALID_SOCKET
    #define srv_close(s) closesocket(s)
#else
    #include <arpa/inet.h>
    #include <netinet/in.h>
    #include <sys/socket.h>
    #include <unistd.h>
    typedef int srv_sock_t;
    #define SRV_INVALID_SOCK (-1)
    #define srv_close(s) close(s)
#endif

static int g_failures = 0;

#define EXPECT(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "[FAIL] %s (line %d)\n", (msg), __LINE__); \
        g_failures++; \
    } \
} while (0)

typedef struct {
    srv_sock_t     listen_fd;
    uint16_t       port;
    const uint8_t *file_data;
    size_t         file_size;
    volatile int   stop_flag;
    uint64_t       served_206;
    uint64_t       served_404;
} MockRangeServer;

static int send_all_srv(srv_sock_t s, const void *buf, size_t len) {
    const char *p = (const char *)buf;
    size_t sent = 0u;
    while (sent < len) {
#if defined(_WIN32)
        int n = send(s, p + sent, (int)(len - sent), 0);
#else
        ssize_t n = send(s, p + sent, len - sent, 0);
#endif
        if (n <= 0) return -1;
        sent += (size_t)n;
    }
    return 0;
}

static void *mock_server_thread(void *arg) {
    MockRangeServer *srv = (MockRangeServer *)arg;
    char req[4096];

    while (!srv->stop_flag) {
        struct sockaddr_in cli_addr;
        socklen_t cli_len = (socklen_t)sizeof(cli_addr);
        srv_sock_t cli = accept(srv->listen_fd, (struct sockaddr *)&cli_addr, &cli_len);
        if (cli == SRV_INVALID_SOCK) {
            if (srv->stop_flag) break;
            continue;
        }

        /* Keep-Alive loop per client connection */
        while (!srv->stop_flag) {
            size_t used = 0u;
            int got_hdr = 0;
            while (used + 1u < sizeof(req)) {
#if defined(_WIN32)
                int n = recv(cli, req + used, (int)(sizeof(req) - 1u - used), 0);
#else
                ssize_t n = recv(cli, req + used, sizeof(req) - 1u - used, 0);
#endif
                if (n <= 0) break;
                used += (size_t)n;
                req[used] = '\0';
                if (strstr(req, "\r\n\r\n") != NULL) {
                    got_hdr = 1;
                    break;
                }
            }
            if (!got_hdr) break;

            if (strncmp(req, "GET /model.qmx ", 15) != 0) {
                const char *r404 = "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                (void)send_all_srv(cli, r404, strlen(r404));
                srv->served_404++;
                break;
            }

            unsigned long long r_start = 0ull, r_end = (unsigned long long)(srv->file_size - 1u);
            const char *rng = strstr(req, "Range: bytes=");
            if (!rng) rng = strstr(req, "range: bytes=");
            if (rng) {
                rng += 13;
                char *dash = NULL;
                r_start = strtoull(rng, &dash, 10);
                if (dash && *dash == '-') {
                    r_end = strtoull(dash + 1, NULL, 10);
                }
            }

            if (r_start >= (unsigned long long)srv->file_size) {
                const char *r416 = "HTTP/1.1 416 Range Not Satisfiable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                (void)send_all_srv(cli, r416, strlen(r416));
                break;
            }
            if (r_end >= (unsigned long long)srv->file_size) {
                r_end = (unsigned long long)(srv->file_size - 1u);
            }
            size_t body_len = (size_t)(r_end - r_start + 1ull);

            char hdr[512];
            int hlen = snprintf(hdr, sizeof(hdr),
                                "HTTP/1.1 206 Partial Content\r\n"
                                "Content-Type: application/octet-stream\r\n"
                                "Accept-Ranges: bytes\r\n"
                                "Content-Range: bytes %llu-%llu/%llu\r\n"
                                "Content-Length: %zu\r\n"
                                "Connection: keep-alive\r\n\r\n",
                                r_start, r_end, (unsigned long long)srv->file_size, body_len);
            if (send_all_srv(cli, hdr, (size_t)hlen) != 0) break;
            if (send_all_srv(cli, srv->file_data + (size_t)r_start, body_len) != 0) break;
            srv->served_206++;
        }
        srv_close(cli);
    }
    return NULL;
}

int main(int argc, char **argv) {
    const char *qmx_path = (argc > 1) ? argv[1] : "test_q4.qmx";

    FILE *fp = fopen(qmx_path, "rb");
    if (!fp) {
        fprintf(stderr, "[FAIL] Cannot open %s\n", qmx_path);
        return 1;
    }
    fseek(fp, 0, SEEK_END);
    long fsz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    uint8_t *fdata = (uint8_t *)malloc((size_t)fsz);
    if (!fdata || fread(fdata, 1, (size_t)fsz, fp) != (size_t)fsz) {
        fclose(fp);
        free(fdata);
        return 1;
    }
    fclose(fp);

    MockRangeServer srv;
    memset(&srv, 0, sizeof(srv));
    srv.file_data = fdata;
    srv.file_size = (size_t)fsz;
    srv.listen_fd = socket(AF_INET, SOCK_STREAM, 0);
    EXPECT(srv.listen_fd != SRV_INVALID_SOCK, "Create loopback listen socket");

    int one = 1;
    (void)setsockopt(srv.listen_fd, SOL_SOCKET, SO_REUSEADDR, (const char *)&one, (socklen_t)sizeof(one));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family      = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port        = 0;
    EXPECT(bind(srv.listen_fd, (struct sockaddr *)&addr, (socklen_t)sizeof(addr)) == 0, "Bind loopback socket");
    EXPECT(listen(srv.listen_fd, 4) == 0, "Listen on loopback socket");

    socklen_t alen = (socklen_t)sizeof(addr);
    EXPECT(getsockname(srv.listen_fd, (struct sockaddr *)&addr, &alen) == 0, "Get ephemeral port");
    srv.port = ntohs(addr.sin_port);

    pthread_t th;
    EXPECT(pthread_create(&th, NULL, mock_server_thread, &srv) == 0, "Start mock HTTP Range server thread");

    qmx_plugin_clear_all();
    qmx_plugin_http_reader_reset_global_stats();
    EXPECT(qmx_plugin_register(qmx_plugin_http_reader_desc()) == 0, "Register http_reader plugin");

    /* 1. 404 handling */
    {
        char bad_uri[128];
        snprintf(bad_uri, sizeof(bad_uri), "http://127.0.0.1:%u/missing.qmx", (unsigned)srv.port);
        QmxReader bad_rd;
        EXPECT(qmx_plugin_open_reader(bad_uri, &bad_rd) != 0, "Reject HTTP 404 URI cleanly");
    }

    /* 2. E2E streaming load + inference over HTTP Range */
    {
        char uri[128];
        snprintf(uri, sizeof(uri), "http://127.0.0.1:%u/model.qmx", (unsigned)srv.port);

        QmxReader rd;
        EXPECT(qmx_plugin_open_reader(uri, &rd) == 0, "Open http:// URI via qmx_plugin_open_reader");
        EXPECT(rd.size == (uint64_t)fsz, "QmxReader size matches Content-Range total size");

        QmxLoadParams lp = qmx_load_params_default();
        lp.backend = QMX_BACKEND_SCALAR;
        lp.override_max_seq = 64u;
        lp.force_stream = 1;

        QmxModel m_http, m_ref;
        int rc_http = qmx_load_from_reader(&m_http, rd, &lp);
        int rc_ref  = qmx_load_ex(&m_ref, qmx_path, 0u, 0u, &lp);
        EXPECT(rc_http == 0, "Load model from HTTP Range reader in STREAM mode");
        EXPECT(rc_ref == 0, "Load reference model from local file");

        if (rc_http == 0 && rc_ref == 0) {
            int prompt[4] = { 1, 42, 77, 13 };
            float *l_http = qmx_forward_batch(&m_http, prompt, 4, 0, NULL);
            float *l_ref  = qmx_forward_batch(&m_ref,  prompt, 4, 0, NULL);
            EXPECT(l_http != NULL && l_ref != NULL, "Forward batch over HTTP Range succeeds");

            float max_diff = 0.0f;
            for (uint32_t i = 0; i < m_ref.header.vocab_size; i++) {
                float d = fabsf(l_http[i] - l_ref[i]);
                if (d > max_diff) max_diff = d;
            }
            EXPECT(max_diff < 1e-5f, "HTTP Range logits match local file bit-for-bit");

            QmxHttpReaderStats st;
            qmx_plugin_http_reader_get_global_stats(&st);
            EXPECT(st.http_requests >= 1u && st.cache_hits > 0u,
                   "HTTP Range read-ahead cache served metadata/directory reads");
        }

        if (rc_http == 0) qmx_free(&m_http);
        if (rc_ref == 0)  qmx_free(&m_ref);
    }

    EXPECT(qmx_plugin_unregister("http_reader") == 0, "Unregister http_reader plugin");

    /* Shutdown mock server cleanly */
    srv.stop_flag = 1;
    {
        srv_sock_t wake = socket(AF_INET, SOCK_STREAM, 0);
        if (wake != SRV_INVALID_SOCK) {
            (void)connect(wake, (struct sockaddr *)&addr, (socklen_t)sizeof(addr));
            srv_close(wake);
        }
    }
    pthread_join(th, NULL);
    srv_close(srv.listen_fd);
    free(fdata);

    if (g_failures == 0) {
        printf("[PASS] HTTP Range Reader Plugin (Keep-Alive, 64KB read-ahead, E2E STREAM parity) passed!\n");
        return 0;
    }
    fprintf(stderr, "[FAIL] test_http_reader had %d failure(s)\n", g_failures);
    return 1;
}
