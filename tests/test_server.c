/*
 * Copyright 2026 1WhiteFox
 * SPDX-License-Identifier: Apache-2.0
 */

#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200112L
#endif

#include "../apps/qmx-server/qmx_server.h"
#include "../plugins/qmx_plugin_json_grammar.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
    #define WIN32_LEAN_AND_MEAN
    #include <winsock2.h>
    #include <ws2tcpip.h>
    typedef SOCKET cli_sock_t;
    #define CLI_INVALID_SOCK INVALID_SOCKET
    #define cli_close(s) closesocket(s)
#else
    #include <arpa/inet.h>
    #include <netinet/in.h>
    #include <sys/socket.h>
    #include <unistd.h>
    typedef int cli_sock_t;
    #define CLI_INVALID_SOCK (-1)
    #define cli_close(s) close(s)
#endif

static int g_failures = 0;

#define EXPECT(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "[FAIL] %s (line %d)\n", (msg), __LINE__); \
        g_failures++; \
    } \
} while (0)

static void *server_thread_fn(void *arg) {
    QmxServer *srv = (QmxServer *)arg;
    (void)qmx_server_serve(srv);
    return NULL;
}

static char *http_roundtrip(uint16_t port, const char *raw_req, size_t *out_len) {
    if (out_len) *out_len = 0u;
    cli_sock_t s = socket(AF_INET, SOCK_STREAM, 0);
    if (s == CLI_INVALID_SOCK) return NULL;

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family      = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port        = htons(port);

    if (connect(s, (struct sockaddr *)&addr, (socklen_t)sizeof(addr)) != 0) {
        cli_close(s);
        return NULL;
    }

    size_t rlen = strlen(raw_req);
    size_t sent = 0u;
    while (sent < rlen) {
#if defined(_WIN32)
        int n = send(s, raw_req + sent, (int)(rlen - sent), 0);
#else
        ssize_t n = send(s, raw_req + sent, rlen - sent, 0);
#endif
        if (n <= 0) { cli_close(s); return NULL; }
        sent += (size_t)n;
    }

    size_t cap = 4096u, len = 0u;
    char *buf = (char *)malloc(cap);
    if (!buf) { cli_close(s); return NULL; }

    for (;;) {
        if (len + 1024u >= cap) {
            cap *= 2u;
            char *nb = (char *)realloc(buf, cap);
            if (!nb) { free(buf); cli_close(s); return NULL; }
            buf = nb;
        }
#if defined(_WIN32)
        int n = recv(s, buf + len, (int)(cap - 1u - len), 0);
#else
        ssize_t n = recv(s, buf + len, cap - 1u - len, 0);
#endif
        if (n <= 0) break;
        len += (size_t)n;
    }
    buf[len] = '\0';
    cli_close(s);
    if (out_len) *out_len = len;
    return buf;
}

static int extract_json_content_field(const char *json_body, char *out, size_t out_cap) {
    const char *k = strstr(json_body, "\"content\":\"");
    if (!k) return -1;
    const char *p = k + 11;
    size_t j = 0u;
    while (*p != '\0' && *p != '"') {
        if (*p == '\\') {
            p++;
            if (*p == '\0') return -1;
            char c = *p++;
            char dec = c;
            if (c == 'n') dec = '\n';
            else if (c == 'r') dec = '\r';
            else if (c == 't') dec = '\t';
            else if (c == 'b') dec = '\b';
            else if (c == 'f') dec = '\f';
            if (j + 1u < out_cap) out[j++] = dec;
        } else {
            if (j + 1u < out_cap) out[j++] = *p;
            p++;
        }
    }
    if (*p != '"') return -1;
    out[j] = '\0';
    return 0;
}

int main(int argc, char **argv) {
    const char *qmx_path = (argc > 1) ? argv[1] : "test_q4.qmx";

    qmx_plugin_clear_all();
    QmxServerConfig cfg = qmx_server_config_default();
    cfg.host                   = "127.0.0.1";
    cfg.port                   = 0u;
    cfg.model_uri              = qmx_path;
    cfg.load_params.backend    = QMX_BACKEND_SCALAR;
    cfg.load_params.override_max_seq = 64u;
    cfg.default_gen.temp       = 0.0f;
    cfg.default_gen.max_tokens = 24;
    cfg.quiet                  = 1;

    QmxServer srv;
    if (qmx_server_init(&srv, &cfg) != 0) {
        fprintf(stderr, "[FAIL] qmx_server_init failed for %s\n", qmx_path);
        return 1;
    }
    EXPECT(srv.bound_port > 0u, "Server bound to ephemeral loopback port");

    pthread_t th;
    EXPECT(pthread_create(&th, NULL, server_thread_fn, &srv) == 0, "Start qmx-server thread");

    /* 1. GET /health */
    {
        char *resp = http_roundtrip(srv.bound_port,
                                    "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
                                    NULL);
        EXPECT(resp != NULL, "GET /health returned response");
        if (resp) {
            EXPECT(strstr(resp, "200 OK") != NULL, "GET /health status 200");
            EXPECT(strstr(resp, "\"status\":\"ok\"") != NULL, "GET /health JSON body ok");
            free(resp);
        }
    }

    /* 2. GET /v1/models */
    {
        char *resp = http_roundtrip(srv.bound_port,
                                    "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
                                    NULL);
        EXPECT(resp != NULL, "GET /v1/models returned response");
        if (resp) {
            EXPECT(strstr(resp, "200 OK") != NULL, "GET /v1/models status 200");
            EXPECT(strstr(resp, "\"object\":\"list\"") != NULL, "GET /v1/models list object");
            free(resp);
        }
    }

    /* 3. POST /v1/chat/completions with response_format: json_object */
    {
        const char *jbody =
            "{\"model\":\"qmx\",\"temperature\":0.0,\"max_tokens\":24,"
            "\"response_format\":{\"type\":\"json_object\"},"
            "\"messages\":[{\"role\":\"user\",\"content\":\"J:\"}]}";
        char req[1024];
        snprintf(req, sizeof(req),
                 "POST /v1/chat/completions HTTP/1.1\r\n"
                 "Host: 127.0.0.1\r\n"
                 "Content-Type: application/json\r\n"
                 "Content-Length: %zu\r\n"
                 "Connection: close\r\n\r\n%s",
                 strlen(jbody), jbody);

        char *resp = http_roundtrip(srv.bound_port, req, NULL);
        EXPECT(resp != NULL, "POST /v1/chat/completions (json_object) returned response");
        if (resp) {
            EXPECT(strstr(resp, "200 OK") != NULL, "Chat completions JSON status 200");
            const char *b = strstr(resp, "\r\n\r\n");
            EXPECT(b != NULL, "HTTP response contains body delimiter");
            if (b) {
                b += 4;
                char content[512];
                EXPECT(extract_json_content_field(b, content, sizeof(content)) == 0,
                       "Extracted assistant content from chat.completion JSON");
                const char *nb = content;
                while (*nb == ' ' || *nb == '\t' || *nb == '\n' || *nb == '\r') nb++;
                EXPECT(*nb == '{', "json_object response starts with '{'");
                if (strstr(b, "\"finish_reason\":\"stop\"") != NULL) {
                    EXPECT(qmx_plugin_json_grammar_validate_text(content, QMX_JSON_ROOT_OBJECT) == 1,
                           "Stop-terminated chat completion is valid RFC 8259 JSON object");
                }
            }
            free(resp);
        }
    }

    /* 4. POST /v1/chat/completions with stream: true (SSE) */
    {
        const char *sbody =
            "{\"model\":\"qmx\",\"temperature\":0.0,\"max_tokens\":8,\"stream\":true,"
            "\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}]}";
        char req[1024];
        snprintf(req, sizeof(req),
                 "POST /v1/chat/completions HTTP/1.1\r\n"
                 "Host: 127.0.0.1\r\n"
                 "Content-Type: application/json\r\n"
                 "Content-Length: %zu\r\n"
                 "Connection: close\r\n\r\n%s",
                 strlen(sbody), sbody);

        char *resp = http_roundtrip(srv.bound_port, req, NULL);
        EXPECT(resp != NULL, "POST /v1/chat/completions (SSE stream) returned response");
        if (resp) {
            EXPECT(strstr(resp, "200 OK") != NULL, "SSE response status 200");
            EXPECT(strstr(resp, "text/event-stream") != NULL, "SSE Content-Type header present");
            EXPECT(strstr(resp, "data: {\"id\":") != NULL, "SSE contains JSON data chunks");
            EXPECT(strstr(resp, "data: [DONE]") != NULL, "SSE ends with data: [DONE]");
            free(resp);
        }
    }

    /* 5. Prefix KV-Cache Reuse: bit-exact parity + cached_tokens metric */
    {
        const char *pbody =
            "{\"model\":\"qmx\",\"temperature\":0.0,\"max_tokens\":8,"
            "\"messages\":[{\"role\":\"user\",\"content\":\"PrefixCacheTest123456\"}]}";
        char req[1024];
        snprintf(req, sizeof(req),
                 "POST /v1/chat/completions HTTP/1.1\r\n"
                 "Host: 127.0.0.1\r\n"
                 "Content-Type: application/json\r\n"
                 "Content-Length: %zu\r\n"
                 "Connection: close\r\n\r\n%s",
                 strlen(pbody), pbody);

        char *r1 = http_roundtrip(srv.bound_port, req, NULL);
        char *r2 = http_roundtrip(srv.bound_port, req, NULL);
        EXPECT(r1 != NULL && r2 != NULL, "Prefix cache roundtrips succeeded");
        if (r1 && r2) {
            const char *b1 = strstr(r1, "\r\n\r\n");
            const char *b2 = strstr(r2, "\r\n\r\n");
            EXPECT(b1 != NULL && b2 != NULL, "Both prefix responses have bodies");
            if (b1 && b2) {
                char c1[256], c2[256];
                EXPECT(extract_json_content_field(b1 + 4, c1, sizeof(c1)) == 0, "Extract Turn 1 content");
                EXPECT(extract_json_content_field(b2 + 4, c2, sizeof(c2)) == 0, "Extract Turn 2 content");
                EXPECT(strcmp(c1, c2) == 0, "Prefix-reused completion matches fresh prefill byte-for-byte");
                EXPECT(strstr(b2 + 4, "\"cached_tokens\":0") == NULL &&
                       strstr(b2 + 4, "\"evaluated_prompt_tokens\":1") != NULL,
                       "Second identical request reused prefix KV-cache (evaluated_prompt_tokens == 1)");
            }
        }
        free(r1);
        free(r2);

        /* Multi-turn continuation: check /health reports kv_cache_hits >= 1 */
        char *rh = http_roundtrip(srv.bound_port,
                                  "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
                                  NULL);
        EXPECT(rh != NULL, "GET /health after prefix reuse");
        if (rh) {
            EXPECT(strstr(rh, "\"kv_cache_hits\":0") == NULL, "Health reports non-zero kv_cache_hits");
            EXPECT(strstr(rh, "\"kv_cache_reused_tokens\":0") == NULL, "Health reports non-zero kv_cache_reused_tokens");
            free(rh);
        }
    }

    /* 6. GET / (Embedded Web UI) */
    {
        char *resp = http_roundtrip(srv.bound_port,
                                    "GET / HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
                                    NULL);
        EXPECT(resp != NULL, "GET / returned embedded Web UI");
        if (resp) {
            EXPECT(strstr(resp, "200 OK") != NULL, "GET / status 200");
            EXPECT(strstr(resp, "text/html") != NULL, "GET / Content-Type text/html");
            EXPECT(strstr(resp, "QMX Runtime") != NULL, "GET / HTML contains QMX Runtime title");
            free(resp);
        }
    }

    /* 7. POST /v1/diagnostics (Hardware self-test endpoint) */
    {
        char *resp = http_roundtrip(srv.bound_port,
                                    "POST /v1/diagnostics HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                                    NULL);
        EXPECT(resp != NULL, "POST /v1/diagnostics returned response");
        if (resp) {
            EXPECT(strstr(resp, "200 OK") != NULL, "POST /v1/diagnostics status 200");
            EXPECT(strstr(resp, "\"status\":\"ok\"") != NULL, "Diagnostics reports status ok");
            EXPECT(strstr(resp, "\"step0_checksum\":") != NULL, "Diagnostics includes step0_checksum");
            EXPECT(strstr(resp, "\"prefill_tps\":") != NULL && strstr(resp, "\"decode_tps\":") != NULL,
                   "Diagnostics includes prefill_tps and decode_tps");
            free(resp);
        }
    }

    /* 8. POST /v1/chat/completions with response_format: json_schema */
    {
        const char *sc_str =
            "{\"type\":\"object\",\"properties\":{\"cmd\":{\"enum\":[\"on\",\"off\"]},\"ok\":{\"type\":\"boolean\"}},"
            "\"required\":[\"cmd\",\"ok\"],\"additionalProperties\":false}";
        char sbody[1024];
        snprintf(sbody, sizeof(sbody),
                 "{\"model\":\"qmx\",\"temperature\":0.0,\"max_tokens\":32,"
                 "\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"alopix\",\"strict\":true,\"schema\":%s}},"
                 "\"messages\":[{\"role\":\"user\",\"content\":\"cmd:\"}]}",
                 sc_str);
        char req[1536];
        snprintf(req, sizeof(req),
                 "POST /v1/chat/completions HTTP/1.1\r\n"
                 "Host: 127.0.0.1\r\n"
                 "Content-Type: application/json\r\n"
                 "Content-Length: %zu\r\n"
                 "Connection: close\r\n\r\n%s",
                 strlen(sbody), sbody);

        char *resp = http_roundtrip(srv.bound_port, req, NULL);
        EXPECT(resp != NULL, "POST /v1/chat/completions (json_schema) returned response");
        if (resp) {
            EXPECT(strstr(resp, "200 OK") != NULL, "json_schema response status 200");
            const char *b = strstr(resp, "\r\n\r\n");
            if (b) {
                char content[512];
                EXPECT(extract_json_content_field(b + 4, content, sizeof(content)) == 0,
                       "Extracted content from json_schema completion");
                if (strstr(b + 4, "\"finish_reason\":\"stop\"") != NULL) {
                    EXPECT(qmx_plugin_json_grammar_validate_text_schema(content, sc_str, 1) == 1,
                           "Stop-terminated json_schema response strictly satisfies schema");
                }
            }
            free(resp);
        }
    }

    /* 9. GET /v1/runtime/config & POST /v1/runtime/reload (live settings + path traversal guard) */
    {
        char *rcfg = http_roundtrip(srv.bound_port,
                                    "GET /v1/runtime/config HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
                                    NULL);
        EXPECT(rcfg != NULL && strstr(rcfg, "200 OK") != NULL &&
               strstr(rcfg, "\"available_backends\":") != NULL &&
               strstr(rcfg, "\"models\":") != NULL,
               "GET /v1/runtime/config returns backends & models list");
        free(rcfg);

        const char *rbody = "{\"backend\":\"scalar\",\"threads\":1,\"ctx\":96,\"kv_type\":\"fp16\",\"stream\":false}";
        char req[1024];
        snprintf(req, sizeof(req),
                 "POST /v1/runtime/reload HTTP/1.1\r\n"
                 "Host: 127.0.0.1\r\n"
                 "Content-Type: application/json\r\n"
                 "Content-Length: %zu\r\n"
                 "Connection: close\r\n\r\n%s",
                 strlen(rbody), rbody);
        char *rrel = http_roundtrip(srv.bound_port, req, NULL);
        EXPECT(rrel != NULL && strstr(rrel, "200 OK") != NULL &&
               strstr(rrel, "\"ctx\":96") != NULL &&
               strstr(rrel, "\"kv_type\":\"fp16\"") != NULL,
               "POST /v1/runtime/reload applies ctx=96 & kv=fp16 live");
        free(rrel);

        const char *bad_body = "{\"model\":\"../secret.qmx\"}";
        snprintf(req, sizeof(req),
                 "POST /v1/runtime/reload HTTP/1.1\r\n"
                 "Host: 127.0.0.1\r\n"
                 "Content-Type: application/json\r\n"
                 "Content-Length: %zu\r\n"
                 "Connection: close\r\n\r\n%s",
                 strlen(bad_body), bad_body);
        char *rbad = http_roundtrip(srv.bound_port, req, NULL);
        EXPECT(rbad != NULL && strstr(rbad, "400 Bad Request") != NULL,
               "POST /v1/runtime/reload blocks path traversal");
        free(rbad);
    }

    qmx_server_stop(&srv);
    pthread_join(th, NULL);
    qmx_server_free(&srv);
    qmx_plugin_clear_all();

    if (g_failures == 0) {
        printf("[PASS] QMX HTTP Server (Web UI, /health, /v1/models, /v1/diagnostics, /v1/chat/completions JSON + SSE) passed!\n");
        return 0;
    }
    fprintf(stderr, "[FAIL] test_server had %d failure(s)\n", g_failures);
    return 1;
}
