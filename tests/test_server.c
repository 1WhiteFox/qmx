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

static int http_send_and_abort(uint16_t port, const char *raw_req) {
    cli_sock_t s = socket(AF_INET, SOCK_STREAM, 0);
    if (s == CLI_INVALID_SOCK) return -1;

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family      = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port        = htons(port);

    if (connect(s, (struct sockaddr *)&addr, (socklen_t)sizeof(addr)) != 0) {
        cli_close(s);
        return -1;
    }

    size_t rlen = strlen(raw_req);
    size_t sent = 0u;
    while (sent < rlen) {
#if defined(_WIN32)
        int n = send(s, raw_req + sent, (int)(rlen - sent), 0);
#else
        ssize_t n = send(s, raw_req + sent, rlen - sent, 0);
#endif
        if (n <= 0) { cli_close(s); return -1; }
        sent += (size_t)n;
    }

    char peek[64];
#if defined(_WIN32)
    (void)recv(s, peek, (int)sizeof(peek), 0);
#else
    (void)recv(s, peek, sizeof(peek), 0);
#endif
    cli_close(s);
    return 0;
}

static int parse_json_num_after(const char *hay, const char *key, double *out_val) {
    const char *p = strstr(hay, key);
    if (!p) return 0;
    p += strlen(key);
    char *ep = NULL;
    double v = strtod(p, &ep);
    if (ep == p) return 0;
    *out_val = v;
    return 1;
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
            EXPECT(strstr(resp, "id=\"cfgAccel\"") != NULL && strstr(resp, "id=\"cfgBurst\"") != NULL,
                   "GET / HTML contains Accel & Burst controls");
            free(resp);
        }
    }

    /* 7. POST /v1/diagnostics (Hardware self-test endpoint: JSON backward-compat + SSE adaptive + cancel) */
    {
        char *resp = http_roundtrip(srv.bound_port,
                                    "POST /v1/diagnostics HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                                    NULL);
        EXPECT(resp != NULL, "POST /v1/diagnostics returned response");
        if (resp) {
            EXPECT(strstr(resp, "200 OK") != NULL, "POST /v1/diagnostics status 200");
            EXPECT(strstr(resp, "application/json") != NULL, "POST /v1/diagnostics default Content-Type is JSON");
            EXPECT(strstr(resp, "\"status\":\"ok\"") != NULL, "Diagnostics reports status ok");
            EXPECT(strstr(resp, "\"step0_checksum\":") != NULL, "Diagnostics includes step0_checksum");
            EXPECT(strstr(resp, "\"prefill_tps\":") != NULL && strstr(resp, "\"decode_tps\":") != NULL,
                   "Diagnostics includes prefill_tps and decode_tps");
            EXPECT(strstr(resp, "\"accel\":") != NULL, "Diagnostics includes accel field");
            free(resp);
        }

        /* 7b. SSE streaming adaptive multi-round diagnostics (?stream=1) */
        char *sse = http_roundtrip(srv.bound_port,
                                   "POST /v1/diagnostics?stream=1 HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                                   NULL);
        EXPECT(sse != NULL, "POST /v1/diagnostics?stream=1 returned SSE response");
        if (sse) {
            EXPECT(strstr(sse, "200 OK") != NULL && strstr(sse, "text/event-stream") != NULL,
                   "SSE diagnostics returns 200 text/event-stream");
            EXPECT(strstr(sse, "event: phase\n") != NULL && strstr(sse, "\"phase\":\"warmup\"") != NULL &&
                   strstr(sse, "\"phase\":\"round\"") != NULL,
                   "SSE diagnostics emits warmup and round phase events");
            EXPECT(strstr(sse, "event: progress\n") != NULL, "SSE diagnostics emits progress events");
            EXPECT(strstr(sse, "event: round_done\n") != NULL, "SSE diagnostics emits round_done events");
            const char *res_ev = strstr(sse, "event: result\ndata: ");
            EXPECT(res_ev != NULL, "SSE diagnostics emits final result event");
            if (res_ev) {
                EXPECT(strstr(res_ev, "\"status\":\"ok\"") != NULL &&
                       strstr(res_ev, "\"budget_profile\":") != NULL &&
                       strstr(res_ev, "\"warmup_ms\":") != NULL &&
                       strstr(res_ev, "\"warmup_prefill_tps\":") != NULL &&
                       strstr(res_ev, "\"rounds\":[") != NULL &&
                       strstr(res_ev, "\"checksum_consistent\":true") != NULL,
                       "SSE result event contains full adaptive stats, warmup, rounds and checksum_consistent");
                double pf_med = -1.0, pf_min = -1.0, pf_max = -1.0;
                double dec_med = -1.0, dec_min = -1.0, dec_max = -1.0;
                int ok_pf = parse_json_num_after(res_ev, "\"prefill_tps\":", &pf_med) &&
                            parse_json_num_after(res_ev, "\"prefill_min_tps\":", &pf_min) &&
                            parse_json_num_after(res_ev, "\"prefill_max_tps\":", &pf_max);
                int ok_dec = parse_json_num_after(res_ev, "\"decode_tps\":", &dec_med) &&
                             parse_json_num_after(res_ev, "\"decode_min_tps\":", &dec_min) &&
                             parse_json_num_after(res_ev, "\"decode_max_tps\":", &dec_max);
                EXPECT(ok_pf && pf_min <= pf_med + 1e-2 && pf_med <= pf_max + 1e-2,
                       "SSE result prefill median lies within [min, max]");
                EXPECT(ok_dec && dec_min <= dec_med + 1e-2 && dec_med <= dec_max + 1e-2,
                       "SSE result decode median lies within [min, max]");
            }
            EXPECT(srv.kv_len == 0, "SSE diagnostics resets srv.kv_len to 0 after completion");
            free(sse);
        }

        /* 7c. Accept: text/event-stream triggers SSE without ?stream=1 */
        char *sse_hdr = http_roundtrip(srv.bound_port,
                                       "POST /v1/diagnostics HTTP/1.1\r\nHost: 127.0.0.1\r\nAccept: text/event-stream\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                                       NULL);
        EXPECT(sse_hdr != NULL && strstr(sse_hdr, "text/event-stream") != NULL &&
               strstr(sse_hdr, "event: result\n") != NULL,
               "Accept: text/event-stream enables SSE diagnostics mode");
        free(sse_hdr);

        /* 7d. Early client disconnect / cancel during SSE leaves server clean and responsive */
        EXPECT(http_send_and_abort(srv.bound_port,
                                   "POST /v1/diagnostics?stream=1 HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\nConnection: close\r\n\r\n") == 0,
               "Early SSE diagnostics disconnect sent cleanly");
        char *r_after = http_roundtrip(srv.bound_port,
                                       "POST /v1/diagnostics HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                                       NULL);
        EXPECT(r_after != NULL && strstr(r_after, "200 OK") != NULL && strstr(r_after, "\"status\":\"ok\"") != NULL,
               "Server recovers cleanly after cancelled SSE diagnostics and serves next request");
        EXPECT(srv.kv_len == 0, "srv.kv_len remains cleanly reset after cancel + follow-up");
        free(r_after);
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
               strstr(rcfg, "\"models\":") != NULL &&
               strstr(rcfg, "\"plugins_enabled\":") != NULL &&
               strstr(rcfg, "\"burst_mode\":") != NULL &&
               strstr(rcfg, "\"burst_chunk\":") != NULL &&
               strstr(rcfg, "\"split_pct\":") != NULL,
               "GET /v1/runtime/config returns backends, models & burst config fields");
        free(rcfg);

        const char *bbody = "{\"accel\":\"auto\",\"burst_mode\":\"pipe\",\"burst_chunk\":4,\"split_pct\":60,\"devices\":\"cpu_ref:0=1\"}";
        char breq[1024];
        snprintf(breq, sizeof(breq),
                 "POST /v1/runtime/reload HTTP/1.1\r\n"
                 "Host: 127.0.0.1\r\n"
                 "Content-Type: application/json\r\n"
                 "Content-Length: %zu\r\n"
                 "Connection: close\r\n\r\n%s",
                 strlen(bbody), bbody);
        char *brel = http_roundtrip(srv.bound_port, breq, NULL);
        EXPECT(brel != NULL && strstr(brel, "200 OK") != NULL &&
               strstr(brel, "\"burst_mode\":\"pipe\"") != NULL &&
               strstr(brel, "\"burst_chunk\":4") != NULL &&
               strstr(brel, "\"split_pct\":60") != NULL &&
               strstr(brel, "\"devices\":\"cpu_ref:0=1\"") != NULL,
               "POST /v1/runtime/reload applies burst fields & falls back cleanly to CPU without GPU");
        free(brel);

        /* Verify generation works immediately after burst reload (even on CPU fallback) */
        const char *cbody = "{\"model\":\"qmx\",\"temperature\":0.0,\"max_tokens\":4,\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}";
        char creq[1024];
        snprintf(creq, sizeof(creq),
                 "POST /v1/chat/completions HTTP/1.1\r\n"
                 "Host: 127.0.0.1\r\n"
                 "Content-Type: application/json\r\n"
                 "Content-Length: %zu\r\n"
                 "Connection: close\r\n\r\n%s",
                 strlen(cbody), cbody);
        char *cresp = http_roundtrip(srv.bound_port, creq, NULL);
        EXPECT(cresp != NULL && strstr(cresp, "200 OK") != NULL && strstr(cresp, "\"choices\":[") != NULL,
               "POST /v1/chat/completions succeeds after burst reload");
        free(cresp);

        /* Verify burst fields (devices, burst_chunk, split_pct) can be cleared back to CPU without sticking */
        const char *clr_body = "{\"accel\":\"\",\"burst_mode\":\"off\",\"burst_chunk\":0,\"split_pct\":0,\"devices\":\"\"}";
        snprintf(breq, sizeof(breq),
                 "POST /v1/runtime/reload HTTP/1.1\r\n"
                 "Host: 127.0.0.1\r\n"
                 "Content-Type: application/json\r\n"
                 "Content-Length: %zu\r\n"
                 "Connection: close\r\n\r\n%s",
                 strlen(clr_body), clr_body);
        char *clr_rel = http_roundtrip(srv.bound_port, breq, NULL);
        EXPECT(clr_rel != NULL && strstr(clr_rel, "200 OK") != NULL &&
               strstr(clr_rel, "\"accel\":\"\"") != NULL &&
               strstr(clr_rel, "\"burst_mode\":\"off\"") != NULL &&
               strstr(clr_rel, "\"burst_chunk\":0") != NULL &&
               strstr(clr_rel, "\"split_pct\":0") != NULL &&
               strstr(clr_rel, "\"devices\":\"\"") != NULL,
               "POST /v1/runtime/reload clears burst fields and returns cleanly to CPU");
        free(clr_rel);

        /* Verify subsequent reload with accel:"" does NOT silently re-enable GPU */
        const char *rbody = "{\"backend\":\"scalar\",\"threads\":1,\"ctx\":96,\"kv_type\":\"fp16\",\"stream\":false,\"accel\":\"\",\"burst_mode\":\"off\",\"burst_chunk\":0,\"split_pct\":0,\"devices\":\"\"}";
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
               strstr(rrel, "\"kv_type\":\"fp16\"") != NULL &&
               strstr(rrel, "\"accel\":\"\"") != NULL,
               "POST /v1/runtime/reload applies ctx=96 & kv=fp16 live without re-enabling GPU");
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

        /* 9b. CORS policy: no wildcard *, reflect loopback origins only (+ host boundary check) */
        char *r_no_orig = http_roundtrip(srv.bound_port,
            "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n", NULL);
        EXPECT(r_no_orig != NULL && strstr(r_no_orig, "200 OK") != NULL &&
               strstr(r_no_orig, "Access-Control-Allow-Origin:") == NULL,
               "No Origin header -> no Access-Control-Allow-Origin (no wildcard *)");
        free(r_no_orig);

        char *r_lo = http_roundtrip(srv.bound_port,
            "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: http://localhost:8080\r\nConnection: close\r\n\r\n", NULL);
        EXPECT(r_lo != NULL &&
               strstr(r_lo, "Access-Control-Allow-Origin: http://localhost:8080\r\n") != NULL &&
               strstr(r_lo, "Vary: Origin\r\n") != NULL &&
               strstr(r_lo, "Access-Control-Allow-Origin: *") == NULL,
               "Loopback Origin http://localhost:8080 reflected with Vary: Origin");
        free(r_lo);

        char *r_ip = http_roundtrip(srv.bound_port,
            "GET /v1/runtime/config?refresh=1 HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: http://127.0.0.1:3000\r\nConnection: close\r\n\r\n", NULL);
        EXPECT(r_ip != NULL && strstr(r_ip, "200 OK") != NULL &&
               strstr(r_ip, "Access-Control-Allow-Origin: http://127.0.0.1:3000\r\n") != NULL,
               "Loopback Origin http://127.0.0.1:3000 reflected and ?refresh=1 accepted");
        free(r_ip);

        char *r_v6 = http_roundtrip(srv.bound_port,
            "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: http://[::1]:5173\r\nConnection: close\r\n\r\n", NULL);
        EXPECT(r_v6 != NULL && strstr(r_v6, "204 No Content") != NULL &&
               strstr(r_v6, "Access-Control-Allow-Origin: http://[::1]:5173\r\n") != NULL &&
               strstr(r_v6, "Vary: Origin\r\n") != NULL,
               "OPTIONS reflects IPv6 loopback Origin http://[::1]:5173");
        free(r_v6);

        char *r_spoof = http_roundtrip(srv.bound_port,
            "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: http://localhost.attacker.test\r\nConnection: close\r\n\r\n", NULL);
        EXPECT(r_spoof != NULL && strstr(r_spoof, "200 OK") != NULL &&
               strstr(r_spoof, "Access-Control-Allow-Origin:") == NULL,
               "Spoofed Origin http://localhost.attacker.test must NOT receive ACAO");
        free(r_spoof);

        char *r_ext = http_roundtrip(srv.bound_port,
            "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: https://evil.example\r\nConnection: close\r\n\r\n", NULL);
        EXPECT(r_ext != NULL && strstr(r_ext, "200 OK") != NULL &&
               strstr(r_ext, "Access-Control-Allow-Origin:") == NULL,
               "Foreign Origin https://evil.example must NOT receive ACAO");
        free(r_ext);

        char *r_p0 = http_roundtrip(srv.bound_port,
            "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: http://localhost:0\r\nConnection: close\r\n\r\n", NULL);
        EXPECT(r_p0 != NULL && strstr(r_p0, "200 OK") != NULL &&
               strstr(r_p0, "Access-Control-Allow-Origin:") == NULL,
               "Loopback Origin with port 0 must NOT receive ACAO");
        free(r_p0);

        char *r_p65536 = http_roundtrip(srv.bound_port,
            "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: http://127.0.0.1:65536\r\nConnection: close\r\n\r\n", NULL);
        EXPECT(r_p65536 != NULL && strstr(r_p65536, "200 OK") != NULL &&
               strstr(r_p65536, "Access-Control-Allow-Origin:") == NULL,
               "Loopback Origin with port 65536 (>65535) must NOT receive ACAO");
        free(r_p65536);

        char *r_p99999 = http_roundtrip(srv.bound_port,
            "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: http://[::1]:99999\r\nConnection: close\r\n\r\n", NULL);
        EXPECT(r_p99999 != NULL && strstr(r_p99999, "200 OK") != NULL &&
               strstr(r_p99999, "Access-Control-Allow-Origin:") == NULL,
               "Loopback IPv6 Origin with port 99999 (>65535) must NOT receive ACAO");
        free(r_p99999);

        char *r_pmax = http_roundtrip(srv.bound_port,
            "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: http://localhost:65535\r\nConnection: close\r\n\r\n", NULL);
        EXPECT(r_pmax != NULL && strstr(r_pmax, "200 OK") != NULL &&
               strstr(r_pmax, "Access-Control-Allow-Origin: http://localhost:65535\r\n") != NULL,
               "Loopback Origin with max valid port 65535 receives reflected ACAO");
        free(r_pmax);
    }

    qmx_server_stop(&srv);
    pthread_join(th, NULL);
    qmx_server_free(&srv);

    /* 10. Local hot-reload verify_crc enforcement & rollback-failure 503 safety */
    {
        const char *tmp_orig = "tmp_srv_orig.qmx";
        const char *tmp_corrupt = "tmp_srv_corrupt.qmx";
        const char *tmp_junk = "tmp_srv_junk.qmx";

        FILE *sf = fopen(qmx_path, "rb");
        EXPECT(sf != NULL, "Open source model for reload CRC/rollback tests");
        if (sf) {
            fseek(sf, 0, SEEK_END);
            long fsz = ftell(sf);
            fseek(sf, 0, SEEK_SET);
            uint8_t *buf = (uint8_t *)malloc((size_t)fsz);
            if (buf && fsz > 256 && fread(buf, 1u, (size_t)fsz, sf) == (size_t)fsz) {
                FILE *f1 = fopen(tmp_orig, "wb");
                if (f1) { fwrite(buf, 1u, (size_t)fsz, f1); fclose(f1); }
                /* Flip a payload byte near the end to corrupt file CRC32 */
                buf[fsz - 16] ^= 0xFFu;
                FILE *f2 = fopen(tmp_corrupt, "wb");
                if (f2) { fwrite(buf, 1u, (size_t)fsz, f2); fclose(f2); }
                FILE *f3 = fopen(tmp_junk, "wb");
                if (f3) { fputs("NOT_A_VALID_QMX_FILE", f3); fclose(f3); }
            }
            free(buf);
            fclose(sf);
        }

        QmxServerConfig cfg2 = qmx_server_config_default();
        cfg2.host                   = "127.0.0.1";
        cfg2.port                   = 0u;
        cfg2.model_uri              = tmp_orig;
        cfg2.verify_crc             = 1;
        cfg2.load_params.backend    = QMX_BACKEND_SCALAR;
        cfg2.load_params.override_max_seq = 64u;
        cfg2.default_gen.temp       = 0.0f;
        cfg2.default_gen.max_tokens = 8;
        cfg2.quiet                  = 1;

        QmxServer srv2;
        int init2 = qmx_server_init(&srv2, &cfg2);
        EXPECT(init2 == 0, "Start verify_crc=1 server on tmp_srv_orig.qmx");
        if (init2 == 0) {
            pthread_t th2;
            EXPECT(pthread_create(&th2, NULL, server_thread_fn, &srv2) == 0, "Start srv2 thread");

            /* 10a. Corrupted local reload must be rejected by verify_crc BEFORE unloading active model */
            char req[1024];
            const char *crc_body = "{\"model\":\"tmp_srv_corrupt.qmx\"}";
            snprintf(req, sizeof(req),
                     "POST /v1/runtime/reload HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                     "Content-Length: %zu\r\nConnection: close\r\n\r\n%s",
                     strlen(crc_body), crc_body);
            char *rcrc = http_roundtrip(srv2.bound_port, req, NULL);
            EXPECT(rcrc != NULL && strstr(rcrc, "200 OK") == NULL,
                   "verify_crc=1 rejects corrupted local cartridge on hot-reload");
            free(rcrc);

            qmx_server_stop(&srv2);
            pthread_join(th2, NULL);
            qmx_server_free(&srv2);
        }

        /* 10b. Rollback failure when both new load and restoring deleted old model fail -> 503, no crash */
        QmxServerConfig cfg3 = cfg2;
        cfg3.verify_crc = 0;
        QmxServer srv3;
        int init3 = qmx_server_init(&srv3, &cfg3);
        EXPECT(init3 == 0, "Start verify_crc=0 server on tmp_srv_orig.qmx");
        if (init3 == 0) {
            pthread_t th3;
            EXPECT(pthread_create(&th3, NULL, server_thread_fn, &srv3) == 0, "Start srv3 thread");
            char req[1024];

            remove(tmp_orig);
            const char *junk_body = "{\"model\":\"tmp_srv_junk.qmx\"}";
            snprintf(req, sizeof(req),
                     "POST /v1/runtime/reload HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                     "Content-Length: %zu\r\nConnection: close\r\n\r\n%s",
                     strlen(junk_body), junk_body);
            char *rfail = http_roundtrip(srv3.bound_port, req, NULL);
            EXPECT(rfail != NULL && strstr(rfail, "503 ") != NULL,
                   "Double failure (load + rollback) returns 503 instead of leaving invalid model active");
            free(rfail);

            /* Subsequent completion request while model_loaded==0 must return 503, not crash */
            const char *cbody = "{\"model\":\"qmx\",\"max_tokens\":4,\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}";
            snprintf(req, sizeof(req),
                     "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                     "Content-Length: %zu\r\nConnection: close\r\n\r\n%s",
                     strlen(cbody), cbody);
            char *c503 = http_roundtrip(srv3.bound_port, req, NULL);
            EXPECT(c503 != NULL && strstr(c503, "503 ") != NULL,
                   "/v1/chat/completions returns 503 cleanly when no model is loaded");
            free(c503);

            char *h503 = http_roundtrip(srv3.bound_port,
                "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n", NULL);
            EXPECT(h503 != NULL && strstr(h503, "503 ") != NULL,
                   "/health returns 503 degraded cleanly when no model is loaded");
            free(h503);

            char *m503 = http_roundtrip(srv3.bound_port,
                "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n", NULL);
            EXPECT(m503 != NULL && strstr(m503, "503 ") != NULL,
                   "/v1/models returns 503 cleanly when no model is loaded");
            free(m503);

            char *d503 = http_roundtrip(srv3.bound_port,
                "POST /v1/diagnostics HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\nConnection: close\r\n\r\n", NULL);
            EXPECT(d503 != NULL && strstr(d503, "503 ") != NULL,
                   "/v1/diagnostics returns 503 cleanly when no model is loaded");
            free(d503);

            char *cfg503 = http_roundtrip(srv3.bound_port,
                "GET /v1/runtime/config HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n", NULL);
            EXPECT(cfg503 != NULL && strstr(cfg503, "503 ") != NULL,
                   "/v1/runtime/config returns 503 safely when no model is loaded");
            free(cfg503);

            /* Recover by reloading valid test_q4.qmx */
            char rec_body[256];
            snprintf(rec_body, sizeof(rec_body), "{\"model\":\"%s\"}", qmx_path);
            snprintf(req, sizeof(req),
                     "POST /v1/runtime/reload HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                     "Content-Length: %zu\r\nConnection: close\r\n\r\n%s",
                     strlen(rec_body), rec_body);
            char *rrec = http_roundtrip(srv3.bound_port, req, NULL);
            EXPECT(rrec != NULL && strstr(rrec, "200 OK") != NULL,
                   "Server recovers via POST /v1/runtime/reload after rollback failure");
            free(rrec);

            qmx_server_stop(&srv3);
            pthread_join(th3, NULL);
            qmx_server_free(&srv3);
        }

        remove(tmp_orig);
        remove(tmp_corrupt);
        remove(tmp_junk);
    }

    /* 11. Async-signal-safe wake-pipe stop on 0.0.0.0 bind + explicit --cors-origin */
    {
        QmxServerConfig cfg4 = qmx_server_config_default();
        cfg4.host                   = "0.0.0.0";
        cfg4.port                   = 0u;
        cfg4.model_uri              = qmx_path;
        cfg4.cors_origin            = "https://ui.example.test";
        cfg4.load_params.backend    = QMX_BACKEND_SCALAR;
        cfg4.load_params.override_max_seq = 64u;
        cfg4.quiet                  = 1;

        QmxServer srv4;
        int init4 = qmx_server_init(&srv4, &cfg4);
        EXPECT(init4 == 0 && srv4.bound_port > 0u, "Start server bound to 0.0.0.0");
        if (init4 == 0) {
            pthread_t th4;
            EXPECT(pthread_create(&th4, NULL, server_thread_fn, &srv4) == 0, "Start 0.0.0.0 server thread");

            char *r_ok = http_roundtrip(srv4.bound_port,
                "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: https://ui.example.test\r\nConnection: close\r\n\r\n", NULL);
            EXPECT(r_ok != NULL && strstr(r_ok, "200 OK") != NULL &&
                   strstr(r_ok, "Access-Control-Allow-Origin: https://ui.example.test\r\n") != NULL &&
                   strstr(r_ok, "Vary: Origin\r\n") != NULL,
                   "Explicit --cors-origin reflected when matching");
            free(r_ok);

            qmx_server_stop(&srv4);
            pthread_join(th4, NULL);
            qmx_server_free(&srv4);
        }
    }

    qmx_plugin_unload_all_shared();
    qmx_plugin_clear_all();

    if (g_failures == 0) {
        printf("[PASS] QMX HTTP Server (Web UI, /health, /v1/models, /v1/diagnostics, /v1/chat/completions JSON + SSE) passed!\n");
        return 0;
    }
    fprintf(stderr, "[FAIL] test_server had %d failure(s)\n", g_failures);
    return 1;
}
