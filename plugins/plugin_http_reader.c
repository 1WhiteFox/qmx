/*
 * Copyright 2026 1WhiteFox
 * SPDX-License-Identifier: Apache-2.0
 */

#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200112L
#endif

#include "qmx_plugin_http_reader.h"
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
    #ifndef _WIN32_WINNT
        #define _WIN32_WINNT 0x0601
    #endif
    #define WIN32_LEAN_AND_MEAN
    #include <winsock2.h>
    #include <ws2tcpip.h>
    typedef SOCKET qmx_sock_t;
    #define QMX_INVALID_SOCK INVALID_SOCKET
    #define qmx_close_sock(s) closesocket(s)
#else
    #include <errno.h>
    #include <netdb.h>
    #include <netinet/in.h>
    #include <netinet/tcp.h>
    #include <sys/socket.h>
    #include <sys/time.h>
    #include <sys/types.h>
    #include <unistd.h>
    typedef int qmx_sock_t;
    #define QMX_INVALID_SOCK (-1)
    #define qmx_close_sock(s) close(s)
#endif

#define QMX_HTTP_CACHE_SIZE       65536u
#define QMX_HTTP_MAX_HEADER_BYTES 16384u
#define QMX_HTTP_MAX_FULL_BODY    (64u * 1024u * 1024u)
#define QMX_HTTP_TIMEOUT_SEC      15

typedef struct {
    char       host[256];
    char       port[16];
    char       path[1024];
    qmx_sock_t sock;
    uint64_t   total_size;
    int        range_supported;
    int        keep_alive;

    uint8_t   *cache_buf;
    size_t     cache_cap;
    uint64_t   cache_off;
    size_t     cache_len;

    QmxHttpReaderStats stats;
} HttpReaderCtx;

static QmxHttpReaderStats g_http_global_stats;

static int http_net_init(void) {
#if defined(_WIN32)
    static int inited = 0;
    if (!inited) {
        WSADATA wsa;
        if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) return -1;
        inited = 1;
    }
#endif
    return 0;
}

static int http_ascii_strncasecmp(const char *a, const char *b, size_t n) {
    for (size_t i = 0; i < n; i++) {
        unsigned char ca = (unsigned char)a[i];
        unsigned char cb = (unsigned char)b[i];
        if (ca >= 'A' && ca <= 'Z') ca = (unsigned char)(ca - 'A' + 'a');
        if (cb >= 'A' && cb <= 'Z') cb = (unsigned char)(cb - 'A' + 'a');
        if (ca != cb) return (int)ca - (int)cb;
        if (ca == '\0') return 0;
    }
    return 0;
}

static int http_parse_u64(const char *s, uint64_t *out_val, const char **out_end) {
    while (*s == ' ' || *s == '\t') s++;
    if (*s < '0' || *s > '9') return -1;
    uint64_t v = 0u;
    while (*s >= '0' && *s <= '9') {
        uint64_t d = (uint64_t)(*s - '0');
        if (v > (UINT64_MAX - d) / 10u) return -1;
        v = v * 10u + d;
        s++;
    }
    *out_val = v;
    if (out_end) *out_end = s;
    return 0;
}

static int http_parse_url(const char *uri, char host_out[256], char port_out[16], char path_out[1024]) {
    if (!uri || http_ascii_strncasecmp(uri, "http://", 7u) != 0) return -1;
    const char *p = uri + 7;
    if (*p == '\0' || *p == '/') return -1;

    const char *slash = strchr(p, '/');
    const char *auth_end = slash ? slash : (p + strlen(p));
    if (auth_end <= p) return -1;

    const char *colon = NULL;
    if (*p == '[') {
        const char *rb = (const char *)memchr(p, ']', (size_t)(auth_end - p));
        if (!rb || rb == p + 1) return -1;
        size_t hlen = (size_t)(rb - (p + 1));
        if (hlen >= 256u) return -1;
        memcpy(host_out, p + 1, hlen);
        host_out[hlen] = '\0';
        if (rb + 1 < auth_end) {
            if (rb[1] != ':') return -1;
            colon = rb + 1;
        }
    } else {
        colon = (const char *)memchr(p, ':', (size_t)(auth_end - p));
        const char *host_end = colon ? colon : auth_end;
        size_t hlen = (size_t)(host_end - p);
        if (hlen == 0u || hlen >= 256u) return -1;
        memcpy(host_out, p, hlen);
        host_out[hlen] = '\0';
    }

    if (colon) {
        const char *pp = colon + 1;
        size_t plen = (size_t)(auth_end - pp);
        if (plen == 0u || plen >= 16u) return -1;
        for (size_t i = 0; i < plen; i++) {
            if (pp[i] < '0' || pp[i] > '9') return -1;
        }
        memcpy(port_out, pp, plen);
        port_out[plen] = '\0';
    } else {
        strcpy(port_out, "80");
    }

    if (slash) {
        size_t path_len = strlen(slash);
        if (path_len >= 1024u) return -1;
        memcpy(path_out, slash, path_len + 1u);
    } else {
        strcpy(path_out, "/");
    }
    for (const char *c = host_out; *c != '\0'; c++) {
        if ((unsigned char)*c <= 0x20u || (unsigned char)*c == 0x7Fu) return -1;
    }
    for (const char *c = path_out; *c != '\0'; c++) {
        if ((unsigned char)*c <= 0x20u || (unsigned char)*c == 0x7Fu) return -1;
    }
    return 0;
}

static void http_configure_sock(qmx_sock_t s) {
    int one = 1;
    (void)setsockopt(s, IPPROTO_TCP, TCP_NODELAY, (const char *)&one, (socklen_t)sizeof(one));
#if defined(SO_NOSIGPIPE)
    (void)setsockopt(s, SOL_SOCKET, SO_NOSIGPIPE, (const char *)&one, (socklen_t)sizeof(one));
#endif
#if defined(_WIN32)
    DWORD to_ms = (DWORD)(QMX_HTTP_TIMEOUT_SEC * 1000);
    (void)setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, (const char *)&to_ms, (int)sizeof(to_ms));
    (void)setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, (const char *)&to_ms, (int)sizeof(to_ms));
#else
    struct timeval tv;
    tv.tv_sec = QMX_HTTP_TIMEOUT_SEC;
    tv.tv_usec = 0;
    (void)setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, (socklen_t)sizeof(tv));
    (void)setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, (socklen_t)sizeof(tv));
#endif
}

static int http_connect(HttpReaderCtx *ctx) {
    if (ctx->sock != QMX_INVALID_SOCK) {
        qmx_close_sock(ctx->sock);
        ctx->sock = QMX_INVALID_SOCK;
    }

    struct addrinfo hints;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family   = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_protocol = IPPROTO_TCP;

    struct addrinfo *res = NULL;
    if (getaddrinfo(ctx->host, ctx->port, &hints, &res) != 0 || !res) {
        return -1;
    }

    qmx_sock_t sock = QMX_INVALID_SOCK;
    for (struct addrinfo *ai = res; ai != NULL; ai = ai->ai_next) {
        sock = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (sock == QMX_INVALID_SOCK) continue;
        http_configure_sock(sock);
        if (connect(sock, ai->ai_addr, (socklen_t)ai->ai_addrlen) == 0) {
            break;
        }
        qmx_close_sock(sock);
        sock = QMX_INVALID_SOCK;
    }
    freeaddrinfo(res);

    if (sock == QMX_INVALID_SOCK) return -1;
    ctx->sock = sock;
    ctx->keep_alive = 1;
    return 0;
}

static int http_send_all(qmx_sock_t s, const void *buf, size_t len) {
    const char *p = (const char *)buf;
    size_t sent = 0u;
    int flags = 0;
#if defined(MSG_NOSIGNAL)
    flags |= MSG_NOSIGNAL;
#endif
    while (sent < len) {
        size_t chunk = len - sent;
        if (chunk > 65536u) chunk = 65536u;
#if defined(_WIN32)
        int n = send(s, p + sent, (int)chunk, flags);
        if (n <= 0) return -1;
#else
        ssize_t n = send(s, p + sent, chunk, flags);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
#endif
        sent += (size_t)n;
    }
    return 0;
}

static int http_recv_exact(qmx_sock_t s, void *dst, size_t len) {
    char *p = (char *)dst;
    size_t got = 0u;
    while (got < len) {
        size_t chunk = len - got;
        if (chunk > 65536u) chunk = 65536u;
#if defined(_WIN32)
        int n = recv(s, p + got, (int)chunk, 0);
        if (n <= 0) return -1;
#else
        ssize_t n = recv(s, p + got, chunk, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
#endif
        got += (size_t)n;
    }
    return 0;
}

typedef struct {
    int      status_code;
    int      has_content_length;
    uint64_t content_length;
    int      has_content_range;
    uint64_t range_start;
    uint64_t range_end;
    uint64_t total_size;
    int      conn_close;
    int      chunked;
} HttpRespHeaders;

static int http_parse_headers(char *hdr_buf, size_t hdr_len, HttpRespHeaders *out) {
    memset(out, 0, sizeof(*out));
    hdr_buf[hdr_len] = '\0';

    char *line_end = strstr(hdr_buf, "\r\n");
    if (!line_end) return -1;
    *line_end = '\0';

    if (strncmp(hdr_buf, "HTTP/1.", 7) != 0) return -1;
    if (hdr_buf[7] == '0') out->conn_close = 1;
    const char *sp = strchr(hdr_buf, ' ');
    if (!sp) return -1;
    while (*sp == ' ') sp++;
    if (sp[0] < '0' || sp[0] > '9' || sp[1] < '0' || sp[1] > '9' || sp[2] < '0' || sp[2] > '9') {
        return -1;
    }
    out->status_code = (sp[0] - '0') * 100 + (sp[1] - '0') * 10 + (sp[2] - '0');

    char *cur = line_end + 2;
    while (cur < hdr_buf + hdr_len) {
        char *next = strstr(cur, "\r\n");
        if (!next) break;
        if (next == cur) break;
        *next = '\0';

        char *colon = strchr(cur, ':');
        if (colon) {
            *colon = '\0';
            const char *val = colon + 1;
            while (*val == ' ' || *val == '\t') val++;

            if (http_ascii_strncasecmp(cur, "Content-Length", 15u) == 0) {
                uint64_t cl = 0u;
                if (http_parse_u64(val, &cl, NULL) == 0) {
                    out->has_content_length = 1;
                    out->content_length = cl;
                }
            } else if (http_ascii_strncasecmp(cur, "Content-Range", 14u) == 0) {
                if (http_ascii_strncasecmp(val, "bytes ", 6u) == 0) {
                    const char *p = val + 6;
                    uint64_t rs = 0u, re = 0u, tot = 0u;
                    if (http_parse_u64(p, &rs, &p) == 0 && *p == '-' &&
                        http_parse_u64(p + 1, &re, &p) == 0 && *p == '/' &&
                        http_parse_u64(p + 1, &tot, NULL) == 0) {
                        out->has_content_range = 1;
                        out->range_start = rs;
                        out->range_end = re;
                        out->total_size = tot;
                    }
                }
            } else if (http_ascii_strncasecmp(cur, "Connection", 11u) == 0) {
                if (http_ascii_strncasecmp(val, "close", 5u) == 0) {
                    out->conn_close = 1;
                }
            } else if (http_ascii_strncasecmp(cur, "Transfer-Encoding", 18u) == 0) {
                if (http_ascii_strncasecmp(val, "chunked", 7u) == 0) {
                    out->chunked = 1;
                }
            }
        }
        cur = next + 2;
    }
    return 0;
}

static int http_recv_headers_and_prefix(qmx_sock_t s,
                                        char *hdr_buf, size_t hdr_cap,
                                        HttpRespHeaders *out_hdrs,
                                        uint8_t *extra_dst, size_t extra_cap,
                                        size_t *out_extra_len) {
    size_t used = 0u;
    size_t scan_from = 0u;
    *out_extra_len = 0u;

    while (used + 1u < hdr_cap) {
#if defined(_WIN32)
        int n = recv(s, hdr_buf + used, (int)(hdr_cap - 1u - used), 0);
        if (n <= 0) return -1;
#else
        ssize_t n = recv(s, hdr_buf + used, hdr_cap - 1u - used, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
#endif
        used += (size_t)n;
        hdr_buf[used] = '\0';

        for (size_t i = scan_from; i + 3u < used; i++) {
            if (hdr_buf[i] == '\r' && hdr_buf[i + 1u] == '\n' &&
                hdr_buf[i + 2u] == '\r' && hdr_buf[i + 3u] == '\n') {
                size_t hdr_end = i + 4u;
                size_t extra = used - hdr_end;
                if (extra > 0u) {
                    if (!extra_dst || extra > extra_cap) return -1;
                    memcpy(extra_dst, hdr_buf + hdr_end, extra);
                    *out_extra_len = extra;
                }
                return http_parse_headers(hdr_buf, hdr_end, out_hdrs);
            }
        }
        scan_from = (used > 3u) ? (used - 3u) : 0u;
    }
    return -1;
}

static int http_fetch_range_once(HttpReaderCtx *ctx,
                                 uint64_t offset, uint64_t end_inclusive,
                                 uint8_t *dst, size_t dst_cap,
                                 int allow_200_partial,
                                 HttpRespHeaders *out_hdrs,
                                 size_t *out_body_len) {
    if (ctx->sock == QMX_INVALID_SOCK || !ctx->keep_alive) {
        if (http_connect(ctx) != 0) return -1;
    }

    char host_hdr[300];
    int is_ipv6 = (strchr(ctx->host, ':') != NULL);
    int default_port = (strcmp(ctx->port, "80") == 0);
    int hlen = is_ipv6
             ? (default_port ? snprintf(host_hdr, sizeof(host_hdr), "[%s]", ctx->host)
                             : snprintf(host_hdr, sizeof(host_hdr), "[%s]:%s", ctx->host, ctx->port))
             : (default_port ? snprintf(host_hdr, sizeof(host_hdr), "%s", ctx->host)
                             : snprintf(host_hdr, sizeof(host_hdr), "%s:%s", ctx->host, ctx->port));
    if (hlen <= 0 || (size_t)hlen >= sizeof(host_hdr)) return -1;

    char req[2048];
    int req_len = snprintf(req, sizeof(req),
                           "GET %s HTTP/1.1\r\n"
                           "Host: %s\r\n"
                           "User-Agent: QMX-HttpReader/1.4b\r\n"
                           "Range: bytes=%llu-%llu\r\n"
                           "Connection: keep-alive\r\n\r\n",
                           ctx->path, host_hdr,
                           (unsigned long long)offset,
                           (unsigned long long)end_inclusive);
    if (req_len <= 0 || (size_t)req_len >= sizeof(req)) return -1;

    if (http_send_all(ctx->sock, req, (size_t)req_len) != 0) {
        qmx_close_sock(ctx->sock);
        ctx->sock = QMX_INVALID_SOCK;
        return -1;
    }
    ctx->stats.http_requests++;
    g_http_global_stats.http_requests++;

    char hdr_buf[QMX_HTTP_MAX_HEADER_BYTES];
    size_t extra_len = 0u;
    if (http_recv_headers_and_prefix(ctx->sock, hdr_buf, sizeof(hdr_buf),
                                     out_hdrs, dst, dst_cap, &extra_len) != 0) {
        qmx_close_sock(ctx->sock);
        ctx->sock = QMX_INVALID_SOCK;
        return -1;
    }

    if (out_hdrs->chunked) {
        qmx_close_sock(ctx->sock);
        ctx->sock = QMX_INVALID_SOCK;
        return -1;
    }

    if (out_hdrs->status_code != 206 && out_hdrs->status_code != 200) {
        qmx_close_sock(ctx->sock);
        ctx->sock = QMX_INVALID_SOCK;
        return -1;
    }

    int partial_200 = (allow_200_partial && out_hdrs->status_code == 200 &&
                       out_hdrs->has_content_length &&
                       out_hdrs->content_length > (uint64_t)dst_cap &&
                       out_hdrs->content_length <= QMX_HTTP_MAX_FULL_BODY);

    if (!out_hdrs->has_content_length ||
        (!partial_200 && out_hdrs->content_length > (uint64_t)dst_cap)) {
        qmx_close_sock(ctx->sock);
        ctx->sock = QMX_INVALID_SOCK;
        return -1;
    }

    size_t need_body = partial_200 ? dst_cap : (size_t)out_hdrs->content_length;
    if (extra_len > need_body) {
        qmx_close_sock(ctx->sock);
        ctx->sock = QMX_INVALID_SOCK;
        return -1;
    }
    if (extra_len < need_body) {
        if (http_recv_exact(ctx->sock, dst + extra_len, need_body - extra_len) != 0) {
            qmx_close_sock(ctx->sock);
            ctx->sock = QMX_INVALID_SOCK;
            return -1;
        }
    }

    ctx->stats.bytes_downloaded += (uint64_t)need_body;
    g_http_global_stats.bytes_downloaded += (uint64_t)need_body;
    *out_body_len = need_body;

    if (out_hdrs->conn_close || partial_200) {
        qmx_close_sock(ctx->sock);
        ctx->sock = QMX_INVALID_SOCK;
        ctx->keep_alive = 0;
    }
    return 0;
}

static int http_fetch_range(HttpReaderCtx *ctx,
                            uint64_t offset, uint64_t end_inclusive,
                            uint8_t *dst, size_t dst_cap,
                            int allow_200_partial,
                            HttpRespHeaders *out_hdrs,
                            size_t *out_body_len) {
    if (http_fetch_range_once(ctx, offset, end_inclusive, dst, dst_cap,
                              allow_200_partial, out_hdrs, out_body_len) == 0) {
        return 0;
    }
    ctx->stats.reconnects++;
    g_http_global_stats.reconnects++;
    if (http_connect(ctx) != 0) return -1;
    return http_fetch_range_once(ctx, offset, end_inclusive, dst, dst_cap,
                                 allow_200_partial, out_hdrs, out_body_len);
}

static int http_reader_read(void *vctx, uint64_t offset, void *dst, size_t size) {
    HttpReaderCtx *ctx = (HttpReaderCtx *)vctx;
    if (!ctx || (!dst && size > 0u)) return -1;
    if (size == 0u) return 0;
    if (offset > ctx->total_size || size > ctx->total_size - offset) return -1;

    uint8_t *out = (uint8_t *)dst;

    /* 1. Полное попадание в read-ahead кэш */
    if (ctx->cache_buf && ctx->cache_len > 0u &&
        offset >= ctx->cache_off &&
        offset + (uint64_t)size <= ctx->cache_off + (uint64_t)ctx->cache_len) {
        memcpy(out, ctx->cache_buf + (size_t)(offset - ctx->cache_off), size);
        ctx->stats.cache_hits++;
        g_http_global_stats.cache_hits++;
        return 0;
    }

    if (!ctx->range_supported) {
        return -1;
    }

    /* 2. Небольшое чтение (<= половины окна кэша): подгружаем целое 64 КБ окно */
    if (ctx->cache_buf && size <= (ctx->cache_cap / 2u)) {
        uint64_t rem = ctx->total_size - offset;
        size_t fetch_len = (rem < (uint64_t)ctx->cache_cap) ? (size_t)rem : ctx->cache_cap;
        HttpRespHeaders hdrs;
        size_t got = 0u;
        ctx->cache_len = 0u;
        if (http_fetch_range(ctx, offset, offset + (uint64_t)fetch_len - 1u,
                             ctx->cache_buf, ctx->cache_cap, 0, &hdrs, &got) != 0) {
            return -1;
        }
        if (hdrs.status_code != 206 || got < size ||
            (hdrs.has_content_range && hdrs.range_start != offset)) {
            return -1;
        }
        ctx->cache_off = offset;
        ctx->cache_len = got;
        memcpy(out, ctx->cache_buf, size);
        return 0;
    }

    /* 3. Крупное чтение: забираем диапазон напрямую в буфер назначения */
    HttpRespHeaders hdrs;
    size_t got = 0u;
    if (http_fetch_range(ctx, offset, offset + (uint64_t)size - 1u,
                         out, size, 0, &hdrs, &got) != 0) {
        return -1;
    }
    if (hdrs.status_code != 206 || got != size ||
        (hdrs.has_content_range && hdrs.range_start != offset)) {
        return -1;
    }
    return 0;
}

static void http_reader_close(void *vctx) {
    HttpReaderCtx *ctx = (HttpReaderCtx *)vctx;
    if (!ctx) return;
    if (ctx->sock != QMX_INVALID_SOCK) {
        qmx_close_sock(ctx->sock);
        ctx->sock = QMX_INVALID_SOCK;
    }
    free(ctx->cache_buf);
    free(ctx);
}

int qmx_plugin_http_reader_open(const char *uri, QmxReader *out_reader) {
    if (!uri || !out_reader) return -1;
    if (http_net_init() != 0) return -1;

    HttpReaderCtx *ctx = (HttpReaderCtx *)calloc(1u, sizeof(HttpReaderCtx));
    if (!ctx) return -1;
    ctx->sock = QMX_INVALID_SOCK;

    if (http_parse_url(uri, ctx->host, ctx->port, ctx->path) != 0) {
        free(ctx);
        return -1;
    }

    ctx->cache_cap = QMX_HTTP_CACHE_SIZE;
    ctx->cache_buf = (uint8_t *)malloc(ctx->cache_cap);
    if (!ctx->cache_buf) {
        free(ctx);
        return -1;
    }

    HttpRespHeaders hdrs;
    size_t got = 0u;
    if (http_fetch_range(ctx, 0u, (uint64_t)ctx->cache_cap - 1u,
                         ctx->cache_buf, ctx->cache_cap, 1, &hdrs, &got) != 0) {
        http_reader_close(ctx);
        return -1;
    }

    if (hdrs.status_code == 206 && hdrs.has_content_range &&
        hdrs.total_size > 0u && got > 0u) {
        ctx->total_size      = hdrs.total_size;
        ctx->range_supported = 1;
        ctx->cache_off       = 0u;
        ctx->cache_len       = got;
    } else if (hdrs.status_code == 200 && hdrs.has_content_length &&
               hdrs.content_length > 0u && hdrs.content_length <= QMX_HTTP_MAX_FULL_BODY) {
        /* Fallback для серверов без поддержки Range на небольших файлах */
        size_t full_sz = (size_t)hdrs.content_length;
        if (full_sz > ctx->cache_cap) {
            uint8_t *full_buf = (uint8_t *)realloc(ctx->cache_buf, full_sz);
            if (!full_buf) {
                http_reader_close(ctx);
                return -1;
            }
            ctx->cache_buf = full_buf;
            ctx->cache_cap = full_sz;
            if (got < full_sz &&
                http_recv_exact(ctx->sock, ctx->cache_buf + got, full_sz - got) != 0) {
                http_reader_close(ctx);
                return -1;
            }
            ctx->stats.bytes_downloaded += (uint64_t)(full_sz - got);
            g_http_global_stats.bytes_downloaded += (uint64_t)(full_sz - got);
            got = full_sz;
        }
        if (ctx->sock != QMX_INVALID_SOCK) {
            qmx_close_sock(ctx->sock);
            ctx->sock = QMX_INVALID_SOCK;
        }
        ctx->keep_alive      = 0;
        ctx->total_size      = (uint64_t)full_sz;
        ctx->range_supported = 0;
        ctx->cache_off       = 0u;
        ctx->cache_len       = got;
    } else {
        http_reader_close(ctx);
        return -1;
    }

    memset(out_reader, 0, sizeof(*out_reader));
    out_reader->read  = http_reader_read;
    out_reader->close = http_reader_close;
    out_reader->ctx   = ctx;
    out_reader->size  = ctx->total_size;
    return 0;
}

static int http_plugin_open(const char *uri, QmxReader *out_reader, void *plugin_ctx) {
    (void)plugin_ctx;
    return qmx_plugin_http_reader_open(uri, out_reader);
}

void qmx_plugin_http_reader_get_stats(const QmxReader *reader, QmxHttpReaderStats *out_stats) {
    if (!out_stats) return;
    memset(out_stats, 0, sizeof(*out_stats));
    if (!reader || reader->read != http_reader_read || !reader->ctx) return;
    const HttpReaderCtx *ctx = (const HttpReaderCtx *)reader->ctx;
    *out_stats = ctx->stats;
}

void qmx_plugin_http_reader_get_global_stats(QmxHttpReaderStats *out_stats) {
    if (!out_stats) return;
    *out_stats = g_http_global_stats;
}

void qmx_plugin_http_reader_reset_global_stats(void) {
    memset(&g_http_global_stats, 0, sizeof(g_http_global_stats));
}

static QmxPluginDesc g_http_reader_desc = {
    QMX_PLUGIN_ABI_VERSION,
    (uint32_t)sizeof(QmxPluginDesc),
    QMX_PLUGIN_READER,
    "http_reader",
    "1.4b",
    NULL,
    NULL,
    { .reader = { "http://", http_plugin_open } }
};

const QmxPluginDesc *qmx_plugin_http_reader_desc(void) {
    return &g_http_reader_desc;
}

#ifdef QMX_PLUGIN_SHARED
QMX_PLUGIN_EXPORT const QmxPluginDesc *qmx_plugin_entry(uint32_t host_abi_version) {
    if (host_abi_version != QMX_PLUGIN_ABI_VERSION) return NULL;
    return &g_http_reader_desc;
}
#endif
