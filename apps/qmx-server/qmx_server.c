/*
 * Copyright 2026 1WhiteFox
 * SPDX-License-Identifier: Apache-2.0
 */

#if !defined(_WIN32) && !defined(__DJGPP__)
    #ifndef _POSIX_C_SOURCE
        #define _POSIX_C_SOURCE 200809L
    #endif
#endif

#include "qmx_server.h"
#include "qmx_webui.h"
#include "../common/qmx_session.h"
#include "../../plugins/qmx_plugin_http_reader.h"
#include "../../plugins/qmx_plugin_json_grammar.h"
#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(_WIN32)
    #ifndef _WIN32_WINNT
        #define _WIN32_WINNT 0x0601
    #endif
    #define WIN32_LEAN_AND_MEAN
    #include <winsock2.h>
    #include <ws2tcpip.h>
    #include <windows.h>
    typedef SOCKET qmx_srv_sock_t;
    #define QMX_SRV_INVALID_SOCK INVALID_SOCKET
    #define qmx_srv_close_sock(s) closesocket(s)
#else
    #include <arpa/inet.h>
    #include <errno.h>
    #include <fcntl.h>
    #include <netdb.h>
    #include <netinet/in.h>
    #include <netinet/tcp.h>
#if !defined(__DJGPP__)
    #include <poll.h>
#endif
    #include <sys/socket.h>
    #include <sys/time.h>
    #include <sys/types.h>
    #include <unistd.h>
    typedef int qmx_srv_sock_t;
    #define QMX_SRV_INVALID_SOCK (-1)
    #define qmx_srv_close_sock(s) close(s)
#endif

#define QMX_SRV_MAX_HEADER_BYTES 16384u
#define QMX_SRV_DEFAULT_MAX_BODY (1024u * 1024u)
#define QMX_SRV_IO_TIMEOUT_SEC   30

#if defined(_WIN32)
    #define QMX_SRV_OS_STR "Windows"
#elif defined(__ANDROID__)
    #define QMX_SRV_OS_STR "Android"
#elif defined(__APPLE__)
    #define QMX_SRV_OS_STR "macOS"
#elif defined(__linux__)
    #define QMX_SRV_OS_STR "Linux"
#else
    #define QMX_SRV_OS_STR "Unix"
#endif

#if defined(__x86_64__) || defined(_M_X64)
    #define QMX_SRV_ARCH_STR "x86_64"
#elif defined(__aarch64__) || defined(_M_ARM64)
    #define QMX_SRV_ARCH_STR "arm64"
#elif defined(__arm__) || defined(_M_ARM)
    #define QMX_SRV_ARCH_STR "armv7"
#elif defined(__i386__) || defined(_M_IX86)
    #define QMX_SRV_ARCH_STR "x86"
#else
    #define QMX_SRV_ARCH_STR "unknown"
#endif

typedef struct {
    char  *data;
    size_t len;
    size_t cap;
} DynStr;

static void dyn_init(DynStr *d) {
    d->data = NULL;
    d->len  = 0u;
    d->cap  = 0u;
}

static void dyn_free(DynStr *d) {
    free(d->data);
    d->data = NULL;
    d->len  = 0u;
    d->cap  = 0u;
}

static int dyn_reserve(DynStr *d, size_t extra) {
    size_t need = d->len + extra + 1u;
    if (need <= d->cap) return 0;
    size_t new_cap = (d->cap == 0u) ? 256u : d->cap;
    while (new_cap < need) {
        if (new_cap > (size_t)-1 / 2u) return -1;
        new_cap *= 2u;
    }
    char *p = (char *)realloc(d->data, new_cap);
    if (!p) return -1;
    d->data = p;
    d->cap  = new_cap;
    return 0;
}

static int dyn_append_mem(DynStr *d, const char *s, size_t n) {
    if (n == 0u) {
        if (dyn_reserve(d, 0u) != 0) return -1;
        d->data[d->len] = '\0';
        return 0;
    }
    if (dyn_reserve(d, n) != 0) return -1;
    memcpy(d->data + d->len, s, n);
    d->len += n;
    d->data[d->len] = '\0';
    return 0;
}

static int dyn_append_str(DynStr *d, const char *s) {
    return dyn_append_mem(d, s ? s : "", s ? strlen(s) : 0u);
}

static int dyn_append_json_escaped(DynStr *d, const char *s, size_t n) {
    static const char hex[] = "0123456789abcdef";
    for (size_t i = 0u; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c == '"') {
            if (dyn_append_mem(d, "\\\"", 2u) != 0) return -1;
        } else if (c == '\\') {
            if (dyn_append_mem(d, "\\\\", 2u) != 0) return -1;
        } else if (c == '\b') {
            if (dyn_append_mem(d, "\\b", 2u) != 0) return -1;
        } else if (c == '\f') {
            if (dyn_append_mem(d, "\\f", 2u) != 0) return -1;
        } else if (c == '\n') {
            if (dyn_append_mem(d, "\\n", 2u) != 0) return -1;
        } else if (c == '\r') {
            if (dyn_append_mem(d, "\\r", 2u) != 0) return -1;
        } else if (c == '\t') {
            if (dyn_append_mem(d, "\\t", 2u) != 0) return -1;
        } else if (c < 0x20u) {
            char esc[7] = { '\\', 'u', '0', '0', hex[(c >> 4) & 0x0Fu], hex[c & 0x0Fu], '\0' };
            if (dyn_append_mem(d, esc, 6u) != 0) return -1;
        } else {
            char ch = (char)c;
            if (dyn_append_mem(d, &ch, 1u) != 0) return -1;
        }
    }
    return 0;
}

/* Буфер склейки UTF-8, чтобы ни один многобайтовый символ не разорвался на границе BPE-токенов */
typedef struct {
    char carry[4];
    int  carry_len;
} Utf8Chunker;

static void utf8_chunker_init(Utf8Chunker *u) {
    memset(u, 0, sizeof(*u));
}

static int utf8_chunker_push(Utf8Chunker *u, const char *piece, DynStr *out) {
    if (!piece || piece[0] == '\0') return 0;
    for (const unsigned char *p = (const unsigned char *)piece; *p != '\0'; p++) {
        unsigned char b = *p;
        if (u->carry_len == 0) {
            if (b < 0x80u) {
                char ch = (char)b;
                if (dyn_append_mem(out, &ch, 1u) != 0) return -1;
            } else {
                int exp_len = qmx_app_utf8_expected_len(b);
                if (exp_len <= 1) {
                    if (dyn_append_mem(out, "\xEF\xBF\xBD", 3u) != 0) return -1;
                } else {
                    u->carry[0]  = (char)b;
                    u->carry_len = 1;
                }
            }
        } else {
            if ((b & 0xC0u) != 0x80u) {
                if (dyn_append_mem(out, "\xEF\xBF\xBD", 3u) != 0) return -1;
                u->carry_len = 0;
                p--;
                continue;
            }
            u->carry[u->carry_len++] = (char)b;
            int exp_len = qmx_app_utf8_expected_len((unsigned char)u->carry[0]);
            if (u->carry_len >= exp_len) {
                if (dyn_append_mem(out, u->carry, (size_t)u->carry_len) != 0) return -1;
                u->carry_len = 0;
            }
        }
    }
    return 0;
}

static int utf8_chunker_flush(Utf8Chunker *u, DynStr *out) {
    if (u->carry_len > 0) {
        u->carry_len = 0;
        return dyn_append_mem(out, "\xEF\xBF\xBD", 3u);
    }
    return 0;
}

/* Minimal RFC 8259 JSON navigation & string decoder */
static const char *json_skip_ws(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
    return p;
}

static const char *json_skip_value(const char *p, const char *end) {
    p = json_skip_ws(p, end);
    if (p >= end) return NULL;
    if (*p == '"') {
        p++;
        while (p < end) {
            if (*p == '\\') {
                p += 2;
                if (p > end) return NULL;
                continue;
            }
            if (*p == '"') return p + 1;
            p++;
        }
        return NULL;
    }
    if (*p == '{' || *p == '[') {
        char open_c  = *p;
        char close_c = (open_c == '{') ? '}' : ']';
        int depth = 1;
        p++;
        while (p < end && depth > 0) {
            if (*p == '"') {
                p = json_skip_value(p, end);
                if (!p) return NULL;
                continue;
            }
            if (*p == open_c) depth++;
            else if (*p == close_c) depth--;
            p++;
        }
        return (depth == 0) ? p : NULL;
    }
    while (p < end && *p != ',' && *p != '}' && *p != ']' &&
           *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r') {
        p++;
    }
    return p;
}

static int json_hex4(const char *p, uint32_t *out) {
    uint32_t v = 0u;
    for (int i = 0; i < 4; i++) {
        char c = p[i];
        uint32_t d;
        if (c >= '0' && c <= '9') d = (uint32_t)(c - '0');
        else if (c >= 'a' && c <= 'f') d = (uint32_t)(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') d = (uint32_t)(c - 'A' + 10);
        else return -1;
        v = (v << 4u) | d;
    }
    *out = v;
    return 0;
}

static void json_append_codepoint(DynStr *out, uint32_t cp) {
    char buf[4];
    if (cp <= 0x7Fu) {
        buf[0] = (char)cp;
        (void)dyn_append_mem(out, buf, 1u);
    } else if (cp <= 0x7FFu) {
        buf[0] = (char)(0xC0u | (cp >> 6u));
        buf[1] = (char)(0x80u | (cp & 0x3Fu));
        (void)dyn_append_mem(out, buf, 2u);
    } else if (cp <= 0xFFFFu) {
        buf[0] = (char)(0xE0u | (cp >> 12u));
        buf[1] = (char)(0x80u | ((cp >> 6u) & 0x3Fu));
        buf[2] = (char)(0x80u | (cp & 0x3Fu));
        (void)dyn_append_mem(out, buf, 3u);
    } else if (cp <= 0x10FFFFu) {
        buf[0] = (char)(0xF0u | (cp >> 18u));
        buf[1] = (char)(0x80u | ((cp >> 12u) & 0x3Fu));
        buf[2] = (char)(0x80u | ((cp >> 6u) & 0x3Fu));
        buf[3] = (char)(0x80u | (cp & 0x3Fu));
        (void)dyn_append_mem(out, buf, 4u);
    }
}

static const char *json_decode_string(const char *p, const char *end, DynStr *out) {
    p = json_skip_ws(p, end);
    if (p >= end || *p != '"') return NULL;
    p++;
    if (dyn_reserve(out, 0u) != 0) return NULL;
    out->data[out->len] = '\0';
    while (p < end) {
        char c = *p++;
        if (c == '"') return p;
        if (c == '\\') {
            if (p >= end) return NULL;
            char esc = *p++;
            switch (esc) {
                case '"':  if (dyn_append_mem(out, "\"", 1u) != 0) return NULL; break;
                case '\\': if (dyn_append_mem(out, "\\", 1u) != 0) return NULL; break;
                case '/':  if (dyn_append_mem(out, "/", 1u) != 0) return NULL; break;
                case 'b':  if (dyn_append_mem(out, "\b", 1u) != 0) return NULL; break;
                case 'f':  if (dyn_append_mem(out, "\f", 1u) != 0) return NULL; break;
                case 'n':  if (dyn_append_mem(out, "\n", 1u) != 0) return NULL; break;
                case 'r':  if (dyn_append_mem(out, "\r", 1u) != 0) return NULL; break;
                case 't':  if (dyn_append_mem(out, "\t", 1u) != 0) return NULL; break;
                case 'u': {
                    uint32_t u1 = 0u;
                    if (p + 4 > end || json_hex4(p, &u1) != 0) return NULL;
                    p += 4;
                    if (u1 >= 0xD800u && u1 <= 0xDBFFu && p + 6 <= end && p[0] == '\\' && p[1] == 'u') {
                        uint32_t u2 = 0u;
                        if (json_hex4(p + 2, &u2) == 0 && u2 >= 0xDC00u && u2 <= 0xDFFFu) {
                            p += 6;
                            uint32_t cp = 0x10000u + (((u1 - 0xD800u) << 10u) | (u2 - 0xDC00u));
                            json_append_codepoint(out, cp);
                            break;
                        }
                    }
                    json_append_codepoint(out, u1);
                    break;
                }
                default:
                    return NULL;
            }
        } else {
            if (dyn_append_mem(out, &c, 1u) != 0) return NULL;
        }
    }
    return NULL;
}

static const char *json_find_key(const char *obj_begin, const char *obj_end, const char *target_key) {
    const char *p = json_skip_ws(obj_begin, obj_end);
    if (p >= obj_end || *p != '{') return NULL;
    p++;
    while (p < obj_end) {
        p = json_skip_ws(p, obj_end);
        if (p >= obj_end || *p == '}') return NULL;
        if (*p == ',') { p++; continue; }
        if (*p != '"') return NULL;

        DynStr kbuf;
        dyn_init(&kbuf);
        const char *after_k = json_decode_string(p, obj_end, &kbuf);
        if (!after_k) { dyn_free(&kbuf); return NULL; }
        int match = (kbuf.data && strcmp(kbuf.data, target_key) == 0);
        dyn_free(&kbuf);

        p = json_skip_ws(after_k, obj_end);
        if (p >= obj_end || *p != ':') return NULL;
        p = json_skip_ws(p + 1, obj_end);
        if (match) return p;

        p = json_skip_value(p, obj_end);
        if (!p) return NULL;
    }
    return NULL;
}

typedef struct {
    char *role;
    char *content;
} ChatMessage;

static void free_messages(ChatMessage *msgs, size_t count) {
    if (!msgs) return;
    for (size_t i = 0u; i < count; i++) {
        free(msgs[i].role);
        free(msgs[i].content);
    }
    free(msgs);
}

static int parse_message_content(const char *val_p, const char *end, DynStr *out) {
    val_p = json_skip_ws(val_p, end);
    if (val_p >= end) return -1;
    if (*val_p == '"') {
        return json_decode_string(val_p, end, out) ? 0 : -1;
    }
    if (*val_p == '[') {
        /* OpenAI content parts array: [{"type":"text","text":"..."}] */
        const char *p = val_p + 1;
        while (p < end) {
            p = json_skip_ws(p, end);
            if (p >= end) return -1;
            if (*p == ']') return 0;
            if (*p == ',') { p++; continue; }
            const char *item_end = json_skip_value(p, end);
            if (!item_end) return -1;
            if (*p == '{') {
                const char *tp = json_find_key(p, item_end, "text");
                if (tp && *tp == '"') {
                    (void)json_decode_string(tp, item_end, out);
                }
            }
            p = item_end;
        }
    }
    return 0;
}

static int parse_messages_array(const char *arr_p, const char *end,
                                ChatMessage **out_msgs, size_t *out_count) {
    *out_msgs  = NULL;
    *out_count = 0u;
    arr_p = json_skip_ws(arr_p, end);
    if (arr_p >= end || *arr_p != '[') return -1;

    const char *p = arr_p + 1;
    ChatMessage *list = NULL;
    size_t cnt = 0u, cap = 0u;

    while (p < end) {
        p = json_skip_ws(p, end);
        if (p >= end) { free_messages(list, cnt); return -1; }
        if (*p == ']') {
            *out_msgs  = list;
            *out_count = cnt;
            return 0;
        }
        if (*p == ',') { p++; continue; }
        const char *obj_end = json_skip_value(p, end);
        if (!obj_end || *p != '{') { free_messages(list, cnt); return -1; }

        DynStr rbuf, cbuf;
        dyn_init(&rbuf);
        dyn_init(&cbuf);
        const char *rp = json_find_key(p, obj_end, "role");
        const char *cp = json_find_key(p, obj_end, "content");
        if (rp) (void)json_decode_string(rp, obj_end, &rbuf);
        if (cp) (void)parse_message_content(cp, obj_end, &cbuf);

        if (cnt >= cap) {
            size_t ncap = (cap == 0u) ? 8u : (cap * 2u);
            ChatMessage *nl = (ChatMessage *)realloc(list, ncap * sizeof(ChatMessage));
            if (!nl) {
                dyn_free(&rbuf);
                dyn_free(&cbuf);
                free_messages(list, cnt);
                return -1;
            }
            list = nl;
            cap  = ncap;
        }
        if (!rbuf.data) (void)dyn_append_str(&rbuf, "user");
        if (!cbuf.data) (void)dyn_append_str(&cbuf, "");
        list[cnt].role    = rbuf.data;
        list[cnt].content = cbuf.data;
        cnt++;

        p = obj_end;
    }
    free_messages(list, cnt);
    return -1;
}

static int format_chat_prompt(QmxChatTemplate tpl,
                              const ChatMessage *msgs, size_t n_msgs,
                              DynStr *out) {
    if (n_msgs == 0u) return -1;

    if (tpl == QMX_CHAT_CHATML) {
        for (size_t i = 0u; i < n_msgs; i++) {
            if (dyn_append_str(out, "<|im_start|>") != 0 ||
                dyn_append_str(out, msgs[i].role) != 0 ||
                dyn_append_str(out, "\n") != 0 ||
                dyn_append_str(out, msgs[i].content) != 0 ||
                dyn_append_str(out, "<|im_end|>\n") != 0) return -1;
        }
        return dyn_append_str(out, "<|im_start|>assistant\n");
    }

    if (tpl == QMX_CHAT_LLAMA3) {
        for (size_t i = 0u; i < n_msgs; i++) {
            if (dyn_append_str(out, "<|start_header_id|>") != 0 ||
                dyn_append_str(out, msgs[i].role) != 0 ||
                dyn_append_str(out, "<|end_header_id|>\n\n") != 0 ||
                dyn_append_str(out, msgs[i].content) != 0 ||
                dyn_append_str(out, "<|eot_id|>") != 0) return -1;
        }
        return dyn_append_str(out, "<|start_header_id|>assistant<|end_header_id|>\n\n");
    }

    if (tpl == QMX_CHAT_GEMMA4) {
        for (size_t i = 0u; i < n_msgs; i++) {
            const char *grole = (strcmp(msgs[i].role, "assistant") == 0) ? "model"
                              : ((strcmp(msgs[i].role, "system") == 0) ? "system" : "user");
            if (dyn_append_str(out, "<|turn>") != 0 ||
                dyn_append_str(out, grole) != 0 ||
                dyn_append_str(out, "\n") != 0 ||
                dyn_append_str(out, msgs[i].content) != 0 ||
                dyn_append_str(out, "<turn|>\n") != 0) {
                return -1;
            }
        }
        return dyn_append_str(out, "<|turn>model\n");
    }

    if (tpl == QMX_CHAT_GEMMA2) {
        DynStr sys_prefix;
        dyn_init(&sys_prefix);
        int merged_sys = 0;
        for (size_t i = 0u; i < n_msgs; i++) {
            if (strcmp(msgs[i].role, "system") == 0) {
                if (sys_prefix.len > 0u) (void)dyn_append_str(&sys_prefix, "\n\n");
                (void)dyn_append_str(&sys_prefix, msgs[i].content);
                continue;
            }
            const char *grole = (strcmp(msgs[i].role, "assistant") == 0) ? "model" : "user";
            if (dyn_append_str(out, "<start_of_turn>") != 0 ||
                dyn_append_str(out, grole) != 0 ||
                dyn_append_str(out, "\n") != 0) {
                dyn_free(&sys_prefix);
                return -1;
            }
            if (!merged_sys && strcmp(grole, "user") == 0 && sys_prefix.len > 0u) {
                if (dyn_append_str(out, sys_prefix.data) != 0 ||
                    dyn_append_str(out, "\n\n") != 0) {
                    dyn_free(&sys_prefix);
                    return -1;
                }
                merged_sys = 1;
            }
            if (dyn_append_str(out, msgs[i].content) != 0 ||
                dyn_append_str(out, "<end_of_turn>\n") != 0) {
                dyn_free(&sys_prefix);
                return -1;
            }
        }
        if (!merged_sys && sys_prefix.len > 0u) {
            (void)dyn_append_str(out, "<start_of_turn>user\n");
            (void)dyn_append_str(out, sys_prefix.data);
            (void)dyn_append_str(out, "<end_of_turn>\n");
        }
        dyn_free(&sys_prefix);
        return dyn_append_str(out, "<start_of_turn>model\n");
    }

    if (tpl == QMX_CHAT_PHI3) {
        for (size_t i = 0u; i < n_msgs; i++) {
            if (dyn_append_str(out, "<|") != 0 ||
                dyn_append_str(out, msgs[i].role) != 0 ||
                dyn_append_str(out, "|>\n") != 0 ||
                dyn_append_str(out, msgs[i].content) != 0 ||
                dyn_append_str(out, "<|end|>\n") != 0) return -1;
        }
        return dyn_append_str(out, "<|assistant|>\n");
    }

    if (tpl == QMX_CHAT_TULU) {
        for (size_t i = 0u; i < n_msgs; i++) {
            const char *trole = (strcmp(msgs[i].role, "assistant") == 0) ? "assistant"
                              : ((strcmp(msgs[i].role, "system") == 0) ? "system" : "user");
            if (dyn_append_str(out, "<|") != 0 ||
                dyn_append_str(out, trole) != 0 ||
                dyn_append_str(out, "|>\n") != 0 ||
                dyn_append_str(out, msgs[i].content) != 0 ||
                dyn_append_str(out, "\n") != 0) return -1;
        }
        return dyn_append_str(out, "<|assistant|>\n");
    }

    if (tpl == QMX_CHAT_DEEPSEEK) {
        for (size_t i = 0u; i < n_msgs; i++) {
            if (strcmp(msgs[i].role, "system") == 0) {
                if (dyn_append_str(out, msgs[i].content) != 0 ||
                    dyn_append_str(out, "\n") != 0) return -1;
            }
        }
        for (size_t i = 0u; i < n_msgs; i++) {
            if (strcmp(msgs[i].role, "system") == 0) continue;
            if (strcmp(msgs[i].role, "assistant") == 0) {
                const char *ac = msgs[i].content;
                const char *ct = strstr(ac, "</think>");
                if (ct) {
                    ac = ct + 8;
                    while (*ac == '\n' || *ac == '\r') ac++;
                }
                if (dyn_append_str(out, "<\xEF\xBD\x9C" "Assistant" "\xEF\xBD\x9C>") != 0 ||
                    dyn_append_str(out, ac) != 0 ||
                    dyn_append_str(out, "<\xEF\xBD\x9C" "end\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>") != 0) return -1;
            } else {
                if (dyn_append_str(out, "<\xEF\xBD\x9C" "User" "\xEF\xBD\x9C>") != 0 ||
                    dyn_append_str(out, msgs[i].content) != 0) return -1;
            }
        }
        return dyn_append_str(out, "<\xEF\xBD\x9C" "Assistant" "\xEF\xBD\x9C><think>\n");
    }

    /* QMX_CHAT_NONE fallback */
    if (n_msgs == 1u) {
        return dyn_append_str(out, msgs[0].content);
    }
    for (size_t i = 0u; i < n_msgs; i++) {
        if (dyn_append_str(out, msgs[i].role) != 0 ||
            dyn_append_str(out, ": ") != 0 ||
            dyn_append_str(out, msgs[i].content) != 0 ||
            dyn_append_str(out, "\n") != 0) return -1;
    }
    return dyn_append_str(out, "assistant: ");
}

/* Networking helpers */
static int srv_net_init(void) {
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

static int srv_lock_init(qmx_srv_lock_t *lk) {
#if defined(_WIN32)
    CRITICAL_SECTION *cs = (CRITICAL_SECTION *)malloc(sizeof(CRITICAL_SECTION));
    if (!cs) return -1;
    InitializeCriticalSection(cs);
    *lk = cs;
    return 0;
#else
    return pthread_mutex_init(lk, NULL);
#endif
}

static void srv_lock_destroy(qmx_srv_lock_t *lk) {
#if defined(_WIN32)
    if (*lk) {
        DeleteCriticalSection((CRITICAL_SECTION *)(*lk));
        free(*lk);
        *lk = NULL;
    }
#else
    pthread_mutex_destroy(lk);
#endif
}

static void srv_lock_acquire(qmx_srv_lock_t *lk) {
#if defined(_WIN32)
    if (*lk) EnterCriticalSection((CRITICAL_SECTION *)(*lk));
#else
    pthread_mutex_lock(lk);
#endif
}

static void srv_lock_release(qmx_srv_lock_t *lk) {
#if defined(_WIN32)
    if (*lk) LeaveCriticalSection((CRITICAL_SECTION *)(*lk));
#else
    pthread_mutex_unlock(lk);
#endif
}

static void srv_configure_client(qmx_srv_sock_t s) {
    int one = 1;
    (void)setsockopt(s, IPPROTO_TCP, TCP_NODELAY, (const char *)&one, (socklen_t)sizeof(one));
#if defined(SO_NOSIGPIPE)
    (void)setsockopt(s, SOL_SOCKET, SO_NOSIGPIPE, (const char *)&one, (socklen_t)sizeof(one));
#endif
#if defined(_WIN32)
    DWORD to_ms = (DWORD)(QMX_SRV_IO_TIMEOUT_SEC * 1000);
    (void)setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, (const char *)&to_ms, (int)sizeof(to_ms));
    (void)setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, (const char *)&to_ms, (int)sizeof(to_ms));
#else
    struct timeval tv;
    tv.tv_sec  = QMX_SRV_IO_TIMEOUT_SEC;
    tv.tv_usec = 0;
    (void)setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, (socklen_t)sizeof(tv));
    (void)setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, (socklen_t)sizeof(tv));
#endif
}

static int srv_send_all(qmx_srv_sock_t s, const void *buf, size_t len) {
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

static int srv_recv_exact(qmx_srv_sock_t s, void *dst, size_t len) {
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

static int srv_ascii_strncasecmp(const char *a, const char *b, size_t n) {
    for (size_t i = 0u; i < n; i++) {
        unsigned char ca = (unsigned char)a[i];
        unsigned char cb = (unsigned char)b[i];
        if (ca >= 'A' && ca <= 'Z') ca = (unsigned char)(ca - 'A' + 'a');
        if (cb >= 'A' && cb <= 'Z') cb = (unsigned char)(cb - 'A' + 'a');
        if (ca != cb) return (int)ca - (int)cb;
        if (ca == '\0') return 0;
    }
    return 0;
}

static int srv_is_valid_port_tail(const char *p) {
    if (*p == '\0') return 1;
    if (*p != ':') return 0;
    p++;
    if (*p == '\0') return 0;
    int digits = 0;
    unsigned int port = 0u;
    while (*p != '\0') {
        if (*p < '0' || *p > '9') return 0;
        digits++;
        if (digits > 5) return 0;
        port = port * 10u + (unsigned int)(*p - '0');
        p++;
    }
    return (port >= 1u && port <= 65535u) ? 1 : 0;
}

static int srv_is_loopback_origin(const char *origin) {
    if (!origin || origin[0] == '\0') return 0;
    if (srv_ascii_strncasecmp(origin, "http://", 7u) != 0) return 0;
    const char *host = origin + 7;
    if (srv_ascii_strncasecmp(host, "localhost", 9u) == 0) {
        return srv_is_valid_port_tail(host + 9);
    }
    if (strncmp(host, "127.0.0.1", 9u) == 0) {
        return srv_is_valid_port_tail(host + 9);
    }
    if (strncmp(host, "[::1]", 5u) == 0) {
        return srv_is_valid_port_tail(host + 5);
    }
    return 0;
}

static const char *srv_select_cors_origin(const QmxServer *srv, const char *req_origin) {
    if (!req_origin || req_origin[0] == '\0') return NULL;
    for (const char *p = req_origin; *p != '\0'; p++) {
        if ((unsigned char)*p <= 0x20u || (unsigned char)*p == 0x7Fu) return NULL;
    }
    if (srv && srv->cors_origin[0] != '\0') {
        if (strcmp(srv->cors_origin, "*") == 0) return "*";
        if (strcmp(req_origin, srv->cors_origin) == 0) return req_origin;
    }
    if (srv_is_loopback_origin(req_origin)) return req_origin;
    return NULL;
}

static int srv_query_has_refresh(const char *query) {
    if (!query || query[0] == '\0') return 0;
    const char *p = query;
    while (*p != '\0') {
        const char *amp = strchr(p, '&');
        size_t len = amp ? (size_t)(amp - p) : strlen(p);
        if ((len == 9u && strncmp(p, "refresh=1", 9u) == 0) ||
            (len == 12u && strncmp(p, "refresh=true", 12u) == 0)) {
            return 1;
        }
        if (!amp) break;
        p = amp + 1;
    }
    return 0;
}

static int srv_query_has_stream(const char *query) {
    if (!query || query[0] == '\0') return 0;
    const char *p = query;
    while (*p != '\0') {
        const char *amp = strchr(p, '&');
        size_t len = amp ? (size_t)(amp - p) : strlen(p);
        if ((len == 8u && strncmp(p, "stream=1", 8u) == 0) ||
            (len == 11u && strncmp(p, "stream=true", 11u) == 0)) {
            return 1;
        }
        if (!amp) break;
        p = amp + 1;
    }
    return 0;
}

static int srv_ascii_contains_ci(const char *haystack, const char *needle) {
    if (!haystack || !needle || needle[0] == '\0') return 0;
    size_t nlen = strlen(needle);
    for (const char *p = haystack; *p != '\0'; p++) {
        if (srv_ascii_strncasecmp(p, needle, nlen) == 0) return 1;
    }
    return 0;
}

static int srv_send_sse_headers(qmx_srv_sock_t cli, const char *cors_origin) {
    char sse_hdr[768];
    int hlen;
    if (cors_origin && cors_origin[0] != '\0') {
        hlen = snprintf(sse_hdr, sizeof(sse_hdr),
                        "HTTP/1.1 200 OK\r\n"
                        "Content-Type: text/event-stream; charset=utf-8\r\n"
                        "Cache-Control: no-cache\r\n"
                        "Access-Control-Allow-Origin: %s\r\n"
                        "Vary: Origin\r\n"
                        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
                        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                        "Connection: close\r\n\r\n",
                        cors_origin);
    } else {
        hlen = snprintf(sse_hdr, sizeof(sse_hdr),
                        "HTTP/1.1 200 OK\r\n"
                        "Content-Type: text/event-stream; charset=utf-8\r\n"
                        "Cache-Control: no-cache\r\n"
                        "Connection: close\r\n\r\n");
    }
    if (hlen <= 0 || (size_t)hlen >= sizeof(sse_hdr)) return -1;
    return srv_send_all(cli, sse_hdr, (size_t)hlen);
}

static int srv_send_sse_event(qmx_srv_sock_t cli, const char *event_name,
                              const char *json_data, size_t data_len) {
    char head[96];
    int n = snprintf(head, sizeof(head), "event: %s\ndata: ", event_name);
    if (n <= 0 || (size_t)n >= sizeof(head)) return -1;
    if (srv_send_all(cli, head, (size_t)n) != 0) return -1;
    if (data_len > 0u && srv_send_all(cli, json_data, data_len) != 0) return -1;
    if (srv_send_all(cli, "\n\n", 2u) != 0) return -1;
    return 0;
}

static void srv_send_json(qmx_srv_sock_t cli, const char *cors_origin,
                          int status, const char *status_text,
                          const char *body, size_t body_len) {
    char hdr[768];
    int hlen;
    if (cors_origin && cors_origin[0] != '\0') {
        hlen = snprintf(hdr, sizeof(hdr),
                        "HTTP/1.1 %d %s\r\n"
                        "Content-Type: application/json; charset=utf-8\r\n"
                        "Content-Length: %zu\r\n"
                        "Access-Control-Allow-Origin: %s\r\n"
                        "Vary: Origin\r\n"
                        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
                        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                        "Connection: close\r\n\r\n",
                        status, status_text, body_len, cors_origin);
    } else {
        hlen = snprintf(hdr, sizeof(hdr),
                        "HTTP/1.1 %d %s\r\n"
                        "Content-Type: application/json; charset=utf-8\r\n"
                        "Content-Length: %zu\r\n"
                        "Connection: close\r\n\r\n",
                        status, status_text, body_len);
    }
    if (hlen > 0 && (size_t)hlen < sizeof(hdr) &&
        srv_send_all(cli, hdr, (size_t)hlen) == 0 && body_len > 0u) {
        (void)srv_send_all(cli, body, body_len);
    }
}

static void srv_send_html(qmx_srv_sock_t cli, const char *body, size_t body_len) {
    char hdr[384];
    int hlen = snprintf(hdr, sizeof(hdr),
                        "HTTP/1.1 200 OK\r\n"
                        "Content-Type: text/html; charset=utf-8\r\n"
                        "Content-Length: %zu\r\n"
                        "Cache-Control: no-cache\r\n"
                        "Connection: close\r\n\r\n",
                        body_len);
    if (hlen > 0 && srv_send_all(cli, hdr, (size_t)hlen) == 0 && body_len > 0u) {
        (void)srv_send_all(cli, body, body_len);
    }
}

static void srv_send_error(qmx_srv_sock_t cli, const char *cors_origin,
                           int status, const char *status_text,
                           const char *msg, const char *err_type) {
    DynStr out;
    dyn_init(&out);
    if (dyn_append_str(&out, "{\"error\":{\"message\":\"") == 0 &&
        dyn_append_json_escaped(&out, msg, strlen(msg)) == 0 &&
        dyn_append_str(&out, "\",\"type\":\"") == 0 &&
        dyn_append_json_escaped(&out, err_type, strlen(err_type)) == 0 &&
        dyn_append_str(&out, "\"}}") == 0) {
        srv_send_json(cli, cors_origin, status, status_text, out.data, out.len);
    }
    dyn_free(&out);
}

static int srv_send_sse_chunk(qmx_srv_sock_t cli, const char *req_id, long created,
                              const char *model_id, int is_role_chunk,
                              const char *content_delta, const char *finish_reason) {
    DynStr pkt;
    dyn_init(&pkt);
    char head[384];
    int n = snprintf(head, sizeof(head),
                     "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\","
                     "\"created\":%ld,\"model\":\"",
                     req_id, created);
    if (n <= 0 ||
        dyn_append_mem(&pkt, head, (size_t)n) != 0 ||
        dyn_append_json_escaped(&pkt, model_id, strlen(model_id)) != 0 ||
        dyn_append_str(&pkt, "\",\"choices\":[{\"index\":0,\"delta\":{") != 0) {
        dyn_free(&pkt);
        return -1;
    }

    if (is_role_chunk) {
        if (dyn_append_str(&pkt, "\"role\":\"assistant\"") != 0) { dyn_free(&pkt); return -1; }
    } else if (content_delta && content_delta[0] != '\0') {
        if (dyn_append_str(&pkt, "\"content\":\"") != 0 ||
            dyn_append_json_escaped(&pkt, content_delta, strlen(content_delta)) != 0 ||
            dyn_append_str(&pkt, "\"") != 0) {
            dyn_free(&pkt);
            return -1;
        }
    }

    if (dyn_append_str(&pkt, "},\"finish_reason\":") != 0) { dyn_free(&pkt); return -1; }
    if (finish_reason) {
        if (dyn_append_str(&pkt, "\"") != 0 ||
            dyn_append_str(&pkt, finish_reason) != 0 ||
            dyn_append_str(&pkt, "\"") != 0) {
            dyn_free(&pkt);
            return -1;
        }
    } else {
        if (dyn_append_str(&pkt, "null") != 0) { dyn_free(&pkt); return -1; }
    }
    if (dyn_append_str(&pkt, "}]}\n\n") != 0) { dyn_free(&pkt); return -1; }

    int rc = srv_send_all(cli, pkt.data, pkt.len);
    dyn_free(&pkt);
    return rc;
}

static void handle_health(QmxServer *srv, qmx_srv_sock_t cli, const char *cors_origin) {
    srv_lock_acquire(&srv->infer_lock);
    if (!srv->model_loaded) {
        uint64_t reqs = srv->requests_total;
        uint64_t cmpls = srv->completions_total;
        srv_lock_release(&srv->infer_lock);
        char buf[384];
        int n = snprintf(buf, sizeof(buf),
                         "{\"status\":\"degraded\",\"model_loaded\":false,\"version\":\"%s\","
                         "\"os\":\"%s\",\"arch\":\"%s\",\"requests_total\":%llu,\"completions_total\":%llu}",
                         QMX_RUNTIME_VERSION_STR, QMX_SRV_OS_STR, QMX_SRV_ARCH_STR,
                         (unsigned long long)reqs, (unsigned long long)cmpls);
        if (n > 0 && (size_t)n < sizeof(buf)) {
            srv_send_json(cli, cors_origin, 503, "Service Unavailable", buf, (size_t)n);
        }
        return;
    }

    QmxModelInfo info;
    QmxStats stats;
    qmx_get_model_info(&srv->model, &info);
    qmx_get_stats(&srv->model, &stats);
    const char *bname = srv->model.ops ? srv->model.ops->name : "Scalar";
    const char *kv_str = (info.kv_type == QMX_KV_Q8) ? "int8"
                       : ((info.kv_type == QMX_KV_FP16) ? "fp16" : "fp32");
    char accel_st[128];
    char model_id[128];
    qmx_accel_format_status(&srv->model, accel_st, sizeof(accel_st));
    snprintf(model_id, sizeof(model_id), "%s", srv->model_id);
    uint64_t reqs = srv->requests_total;
    uint64_t cmpls = srv->completions_total;
    uint64_t kvh = srv->kv_cache_hits;
    uint64_t kvr = srv->kv_cache_reused_tokens;
    QmxChatTemplate tpl = srv->chat_tpl;
    srv_lock_release(&srv->infer_lock);

    DynStr out;
    dyn_init(&out);
    char buf[640];
    int n = snprintf(buf, sizeof(buf),
                     "{\"status\":\"ok\",\"version\":\"%s\",\"os\":\"%s\",\"arch\":\"%s\",\"model\":\"",
                     QMX_RUNTIME_VERSION_STR, QMX_SRV_OS_STR, QMX_SRV_ARCH_STR);
    if (n > 0 &&
        dyn_append_mem(&out, buf, (size_t)n) == 0 &&
        dyn_append_json_escaped(&out, model_id, strlen(model_id)) == 0 &&
        dyn_append_str(&out, "\",\"accel\":\"") == 0 &&
        dyn_append_json_escaped(&out, accel_st, strlen(accel_st)) == 0) {
        int m = snprintf(buf, sizeof(buf),
                         "\",\"backend\":\"%s\",\"threads\":%d,\"kv_type\":\"%s\","
                         "\"mode\":\"%s\",\"arena_kb\":%.2f,\"vocab_size\":%u,\"max_seq_len\":%u,"
                         "\"requests_total\":%llu,\"completions_total\":%llu,"
                         "\"kv_cache_hits\":%llu,\"kv_cache_reused_tokens\":%llu,\"prefill_think\":%s}",
                         bname, info.num_threads, kv_str,
                         info.stream_mode ? "STREAM" : "RAM",
                         (double)((float)stats.arena_used / 1024.0f),
                         info.vocab_size, info.max_seq_len,
                         (unsigned long long)reqs,
                         (unsigned long long)cmpls,
                         (unsigned long long)kvh,
                         (unsigned long long)kvr,
                         (tpl == QMX_CHAT_DEEPSEEK) ? "true" : "false");
        if (m > 0 && dyn_append_mem(&out, buf, (size_t)m) == 0) {
            srv_send_json(cli, cors_origin, 200, "OK", out.data, out.len);
        }
    }
    dyn_free(&out);
}

typedef struct {
    int      round_idx;
    uint32_t prefill_tokens;
    double   prefill_ms;
    double   prefill_tps;
    uint32_t decode_tokens;
    double   decode_ms;
    double   decode_tps;
    float    step0_checksum;
    int      ok;
} DiagRoundMetric;

static void diag_compute_stats(const double *vals, int count,
                               double *out_med, double *out_min,
                               double *out_max, double *out_cv_pct) {
    if (!vals || count <= 0) {
        *out_med = 0.0; *out_min = 0.0; *out_max = 0.0; *out_cv_pct = 0.0;
        return;
    }
    double s[8];
    int n = (count > 8) ? 8 : count;
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        s[i] = vals[i];
        sum += vals[i];
    }
    for (int i = 1; i < n; i++) {
        double key = s[i];
        int j = i - 1;
        while (j >= 0 && s[j] > key) {
            s[j + 1] = s[j];
            j--;
        }
        s[j + 1] = key;
    }
    *out_min = s[0];
    *out_max = s[n - 1];
    *out_med = ((n & 1) != 0) ? s[n / 2] : (0.5 * (s[n / 2 - 1] + s[n / 2]));
    double mean = sum / (double)n;
    if (n >= 2 && mean > 1e-6) {
        double var = 0.0;
        for (int i = 0; i < n; i++) {
            double d = s[i] - mean;
            var += d * d;
        }
        *out_cv_pct = (100.0 * sqrt(var / (double)n)) / mean;
    } else {
        *out_cv_pct = 0.0;
    }
}

static int diag_build_prompt_tokens(const QmxServer *srv, int *out_tokens, int max_tokens) {
    static const char *kDiagPrompt =
        "The quick brown fox jumps over the lazy dog near the quiet river bank. "
        "QMX Runtime hardware verification test.";
    int n_base = 0;
    if (srv->has_tok) {
        qmx_tokenizer_encode(&srv->tok, kDiagPrompt, out_tokens, &n_base, max_tokens, 1);
    } else {
        size_t slen = strlen(kDiagPrompt);
        if (slen > (size_t)max_tokens) slen = (size_t)max_tokens;
        for (size_t i = 0u; i < slen; i++) out_tokens[i] = (unsigned char)kDiagPrompt[i];
        n_base = (int)slen;
    }
    if (n_base <= 0) {
        out_tokens[0] = 1;
        n_base = 1;
    }
    /* Tile deterministically up to max_tokens so fast profile can run 128-token prefill */
    int n_total = n_base;
    int repeat_start = (n_base > 1) ? 1 : 0;
    while (n_total < max_tokens) {
        for (int i = repeat_start; i < n_base && n_total < max_tokens; i++) {
            out_tokens[n_total++] = out_tokens[i];
        }
    }
    return n_total;
}

static int diag_is_finite_f32(float v) {
    QmxFloatBits fb;
    fb.f = v;
    return ((fb.u & 0x7F800000u) != 0x7F800000u) ? 1 : 0;
}

static void handle_diagnostics(QmxServer *srv, qmx_srv_sock_t cli, const char *cors_origin, int stream_mode) {
    srv_lock_acquire(&srv->infer_lock);
    if (!srv->model_loaded) {
        srv_lock_release(&srv->infer_lock);
        srv_send_error(cli, cors_origin, 503, "Service Unavailable",
                       "No model currently loaded", "service_unavailable");
        return;
    }

    QmxModelInfo info;
    QmxStats stats;
    qmx_get_model_info(&srv->model, &info);
    qmx_get_stats(&srv->model, &stats);
    const char *bname = srv->model.ops ? srv->model.ops->name : "Scalar";
    const char *kv_str = (info.kv_type == QMX_KV_Q8) ? "int8"
                       : ((info.kv_type == QMX_KV_FP16) ? "fp16" : "fp32");
    char accel_st[128];
    char model_id[128];
    qmx_accel_format_status(&srv->model, accel_st, sizeof(accel_st));
    snprintf(model_id, sizeof(model_id), "%s", srv->model_id);

    int max_ctx = (int)info.max_seq_len;
    if (max_ctx < 8) max_ctx = 8;

    int max_p = max_ctx / 2;
    if (max_p < 2) max_p = 2;
    if (max_p > 128) max_p = 128;

    int prompt_tokens[128];
    (void)diag_build_prompt_tokens(srv, prompt_tokens, max_p);

    if (!stream_mode) {
        int n_prompt = (max_p < 32) ? max_p : 32;
        if (n_prompt < 2) n_prompt = 2;
        int gen_n = max_ctx - n_prompt;
        if (gen_n > 32) gen_n = 32;
        if (gen_n < 2) gen_n = (max_ctx - n_prompt >= 1) ? (max_ctx - n_prompt) : 1;

        /* Unmeasured minimal warmup (1 prefill + 1 decode token) to fault in mmap pages / ramp clocks */
        {
            srv->kv_len = 0;
            (void)qmx_accel_kv_truncate(&srv->model, 0);

            QmxGenParams wp = qmx_gen_params_default();
            wp.temp          = 0.0f;
            wp.rep_penalty   = 1.0f;
            wp.seed          = 42u;
            wp.max_tokens    = 1;
            wp.prefill_chunk = 1;

            QmxGenState wgen;
            qmx_gen_init(&wgen, &srv->model, srv->has_tok ? &srv->tok : NULL, &wp);
            int w_tok = prompt_tokens[0];
            if (qmx_gen_begin(&wgen, &w_tok, 1, &wp) == 0) {
                QmxStepResult wres;
                for (int wi = 0; wi < 4; wi++) {
                    QmxStepStatus wst = qmx_step(&wgen, &wres);
                    if (wst <= 0) break;
                }
            }
        }

        srv->kv_len = 0;
        (void)qmx_accel_kv_truncate(&srv->model, 0);

        QmxGenParams gp = qmx_gen_params_default();
        gp.temp          = 0.0f;
        gp.rep_penalty   = 1.0f;
        gp.seed          = 42u;
        gp.max_tokens    = gen_n;
        gp.prefill_chunk = 32;

        QmxGenState gen;
        qmx_gen_init(&gen, &srv->model, srv->has_tok ? &srv->tok : NULL, &gp);
        (void)qmx_gen_begin(&gen, prompt_tokens, n_prompt, &gp);

        float t0 = qmx_app_time_ms();
        float t_pf = t0;
        int pf_marked = 0;
        int diag_ok = 1;
        QmxStepStatus st;
        QmxStepResult res;
        while ((st = qmx_step(&gen, &res)) > 0) {
            if (st == QMX_STEP_PREFILL) {
                if (res.prefill_done >= res.prefill_total) {
                    t_pf = qmx_app_time_ms();
                    pf_marked = 1;
                }
            } else if (st != QMX_STEP_TOKEN) {
                break;
            }
        }
        if (st == QMX_STEP_ERROR) diag_ok = 0;
        float t1 = qmx_app_time_ms();
        if (!pf_marked) t_pf = t1;

        srv->kv_len = 0;
        (void)qmx_accel_kv_truncate(&srv->model, 0);
        srv_lock_release(&srv->infer_lock);

        if (!diag_is_finite_f32(gen.step0_checksum)) diag_ok = 0;

        float pf_ms   = t_pf - t0;
        float dec_ms  = t1 - t_pf;
        float pf_tps  = (pf_ms  > 0.001f && gen.prefill_tokens > 0u) ? ((float)gen.prefill_tokens * 1000.0f / pf_ms)  : 0.0f;
        float dec_tps = (dec_ms > 0.001f && gen.decode_tokens  > 0u) ? ((float)gen.decode_tokens  * 1000.0f / dec_ms) : 0.0f;

        DynStr out;
        dyn_init(&out);
        char buf[768];
        int n = snprintf(buf, sizeof(buf),
                         "{\"status\":\"%s\",\"version\":\"%s\",\"os\":\"%s\",\"arch\":\"%s\",\"model\":\"",
                         diag_ok ? "ok" : "error", QMX_RUNTIME_VERSION_STR, QMX_SRV_OS_STR, QMX_SRV_ARCH_STR);
        if (n > 0 &&
            dyn_append_mem(&out, buf, (size_t)n) == 0 &&
            dyn_append_json_escaped(&out, model_id, strlen(model_id)) == 0 &&
            dyn_append_str(&out, "\",\"accel\":\"") == 0 &&
            dyn_append_json_escaped(&out, accel_st, strlen(accel_st)) == 0) {
            int m = snprintf(buf, sizeof(buf),
                             "\",\"backend\":\"%s\",\"threads\":%d,\"kv_type\":\"%s\","
                             "\"mode\":\"%s\",\"ctx\":%u,\"arena_kb\":%.2f,"
                             "\"prefill_tokens\":%u,\"prefill_ms\":%.2f,\"prefill_tps\":%.2f,"
                             "\"decode_tokens\":%u,\"decode_ms\":%.2f,\"decode_tps\":%.2f,"
                             "\"step0_checksum\":%.6f}",
                             bname, info.num_threads, kv_str,
                             info.stream_mode ? "STREAM" : "RAM",
                             info.max_seq_len,
                             (double)((float)stats.arena_used / 1024.0f),
                             gen.prefill_tokens, (double)pf_ms, (double)pf_tps,
                             gen.decode_tokens, (double)dec_ms, (double)dec_tps,
                             (double)gen.step0_checksum);
            if (m > 0 && dyn_append_mem(&out, buf, (size_t)m) == 0) {
                srv_send_json(cli, cors_origin, diag_ok ? 200 : 500,
                              diag_ok ? "OK" : "Internal Server Error", out.data, out.len);
            }
        }
        dyn_free(&out);
        return;
    }

    /* === SSE adaptive multi-round benchmark mode === */
    if (srv_send_sse_headers(cli, cors_origin) != 0) {
        srv_lock_release(&srv->infer_lock);
        return;
    }

    int cancelled = 0;
    int overall_ok = 1;
    char ev_buf[512];
    float diag_t0 = qmx_app_time_ms();

    /* 1. Warmup mini-run (unmeasured for final stats, used to pick adaptive budget) */
    int w_pf  = (max_p < 32) ? max_p : 32;
    if (w_pf < 2) w_pf = 2;
    int w_dec = max_ctx - w_pf;
    if (w_dec > 4) w_dec = 4;
    if (w_dec < 1) w_dec = 1;

    {
        int en = snprintf(ev_buf, sizeof(ev_buf),
                          "{\"phase\":\"warmup\",\"round\":0,\"rounds_total\":0,"
                          "\"prefill_tokens\":%d,\"decode_tokens\":%d}",
                          w_pf, w_dec);
        if (en <= 0 || srv_send_sse_event(cli, "phase", ev_buf, (size_t)en) != 0 || srv->stop_flag) {
            cancelled = 1;
        }
    }

    double warmup_ms = 0.0;
    double warmup_pf_ms = 0.0;
    double warmup_dec_ms = 0.0;
    double warmup_pf_tps = 0.0;
    double warmup_dec_tps = 0.0;
    uint32_t warmup_pf_toks = 0u;
    uint32_t warmup_dec_toks = 0u;
    double t_tok_ms = 10.0;

    if (!cancelled) {
        srv->kv_len = 0;
        (void)qmx_accel_kv_truncate(&srv->model, 0);

        QmxGenParams wp = qmx_gen_params_default();
        wp.temp          = 0.0f;
        wp.rep_penalty   = 1.0f;
        wp.seed          = 42u;
        wp.max_tokens    = w_dec;
        wp.prefill_chunk = 32;

        QmxGenState wgen;
        qmx_gen_init(&wgen, &srv->model, srv->has_tok ? &srv->tok : NULL, &wp);
        if (qmx_gen_begin(&wgen, prompt_tokens, w_pf, &wp) != 0) {
            overall_ok = 0;
        } else {
            float wt0 = qmx_app_time_ms();
            float wt_pf = wt0;
            int w_pf_marked = 0;
            QmxStepStatus wst;
            QmxStepResult wres;
            int w_tot_work = w_pf + w_dec;
            if (w_tot_work < 1) w_tot_work = 1;

            while (!cancelled && (wst = qmx_step(&wgen, &wres)) > 0) {
                if (srv->stop_flag) { cancelled = 1; break; }
                float now = qmx_app_time_ms();
                if (wst == QMX_STEP_PREFILL) {
                    if (wres.prefill_done >= wres.prefill_total) {
                        wt_pf = now;
                        w_pf_marked = 1;
                    }
                    double el_pf = (double)(now - wt0);
                    double live_tps = (el_pf > 0.001 && wres.prefill_done > 0)
                                    ? ((double)wres.prefill_done * 1000.0 / el_pf) : 0.0;
                    int pct = (wres.prefill_done * 6) / w_tot_work;
                    if (pct > 6) pct = 6;
                    int pn = snprintf(ev_buf, sizeof(ev_buf),
                                      "{\"pct\":%d,\"round\":0,\"rounds_total\":0,"
                                      "\"stage\":\"warmup_prefill\",\"done\":%d,\"total\":%d,"
                                      "\"live_tps\":%.2f,\"elapsed_ms\":%.1f}",
                                      pct, wres.prefill_done, wres.prefill_total,
                                      live_tps, (double)(now - diag_t0));
                    if (pn <= 0 || srv_send_sse_event(cli, "progress", ev_buf, (size_t)pn) != 0) {
                        cancelled = 1;
                    }
                } else if (wst == QMX_STEP_TOKEN) {
                    double el_dec = (double)(now - wt_pf);
                    double live_tps = (el_dec > 0.001 && wgen.decode_tokens > 0u)
                                    ? ((double)wgen.decode_tokens * 1000.0 / el_dec) : 0.0;
                    int done_all = w_pf + (int)wgen.decode_tokens;
                    int pct = (done_all * 10) / w_tot_work;
                    if (pct > 10) pct = 10;
                    int pn = snprintf(ev_buf, sizeof(ev_buf),
                                      "{\"pct\":%d,\"round\":0,\"rounds_total\":0,"
                                      "\"stage\":\"warmup_decode\",\"done\":%u,\"total\":%d,"
                                      "\"live_tps\":%.2f,\"elapsed_ms\":%.1f}",
                                      pct, wgen.decode_tokens, w_dec,
                                      live_tps, (double)(now - diag_t0));
                    if (pn <= 0 || srv_send_sse_event(cli, "progress", ev_buf, (size_t)pn) != 0) {
                        cancelled = 1;
                    }
                } else {
                    break;
                }
            }
            if (!cancelled && wst == QMX_STEP_ERROR) overall_ok = 0;
            float wt1 = qmx_app_time_ms();
            if (!w_pf_marked) wt_pf = wt1;
            warmup_pf_ms    = (double)(wt_pf - wt0);
            warmup_dec_ms   = (double)(wt1 - wt_pf);
            warmup_ms       = (double)(wt1 - wt0);
            warmup_pf_toks  = wgen.prefill_tokens;
            warmup_dec_toks = wgen.decode_tokens;
            warmup_pf_tps   = (warmup_pf_ms  > 0.001 && warmup_pf_toks  > 0u) ? ((double)warmup_pf_toks  * 1000.0 / warmup_pf_ms)  : 0.0;
            warmup_dec_tps  = (warmup_dec_ms > 0.001 && warmup_dec_toks > 0u) ? ((double)warmup_dec_toks * 1000.0 / warmup_dec_ms) : 0.0;
            if (warmup_dec_toks > 0u && warmup_dec_ms > 0.001) {
                t_tok_ms = warmup_dec_ms / (double)warmup_dec_toks;
            } else if (warmup_pf_toks > 0u && warmup_pf_ms > 0.001) {
                t_tok_ms = warmup_pf_ms / (double)warmup_pf_toks;
            }
        }
        srv->kv_len = 0;
        (void)qmx_accel_kv_truncate(&srv->model, 0);
    }

    /* 2. Select adaptive round budget from warmup decode speed */
    const char *budget_profile = "fast";
    int rounds_planned = 5;
    int target_pf = 128;
    int target_dec = 64;
    double hard_cap_ms = 0.0;

    if (t_tok_ms < 40.0) {
        budget_profile = "fast";
        rounds_planned = 5;
        target_pf      = 128;
        target_dec     = 64;
    } else if (t_tok_ms < 250.0) {
        budget_profile = "medium";
        rounds_planned = 3;
        target_pf      = 64;
        target_dec     = 32;
    } else {
        budget_profile = "slow";
        rounds_planned = 3;
        target_pf      = 32;
        target_dec     = 16;
        hard_cap_ms    = 25000.0;
    }

    if (target_pf > max_p) target_pf = max_p;
    if (target_pf < 2) target_pf = 2;
    int avail_dec = max_ctx - target_pf;
    if (target_dec > avail_dec) target_dec = avail_dec;
    if (target_dec < 2) target_dec = (avail_dec >= 1) ? avail_dec : 1;

    /* 3. Execute measured rounds */
    DiagRoundMetric rounds[5];
    memset(rounds, 0, sizeof(rounds));
    int rounds_done = 0;
    float rounds_t0 = qmx_app_time_ms();
    int work_per_round = target_pf + target_dec;
    if (work_per_round < 1) work_per_round = 1;

    for (int r = 0; r < rounds_planned && !cancelled; r++) {
        if (srv->stop_flag) { cancelled = 1; break; }
        if (hard_cap_ms > 0.0 && r >= 1 && (double)(qmx_app_time_ms() - rounds_t0) >= hard_cap_ms) {
            break;
        }

        int en = snprintf(ev_buf, sizeof(ev_buf),
                          "{\"phase\":\"round\",\"round\":%d,\"rounds_total\":%d,"
                          "\"budget_profile\":\"%s\",\"prefill_tokens\":%d,\"decode_tokens\":%d}",
                          r + 1, rounds_planned, budget_profile, target_pf, target_dec);
        if (en <= 0 || srv_send_sse_event(cli, "phase", ev_buf, (size_t)en) != 0) {
            cancelled = 1;
            break;
        }

        srv->kv_len = 0;
        (void)qmx_accel_kv_truncate(&srv->model, 0);

        QmxGenParams gp = qmx_gen_params_default();
        gp.temp          = 0.0f;
        gp.rep_penalty   = 1.0f;
        gp.seed          = 42u;
        gp.max_tokens    = target_dec;
        gp.prefill_chunk = 32;

        QmxGenState gen;
        qmx_gen_init(&gen, &srv->model, srv->has_tok ? &srv->tok : NULL, &gp);
        if (qmx_gen_begin(&gen, prompt_tokens, target_pf, &gp) != 0) {
            overall_ok = 0;
            break;
        }

        float t0 = qmx_app_time_ms();
        float t_pf = t0;
        float last_prog_t = t0;
        int pf_marked = 0;
        int round_ok = 1;
        QmxStepStatus st = QMX_STEP_DONE;
        QmxStepResult res;

        while (!cancelled && (st = qmx_step(&gen, &res)) > 0) {
            if (srv->stop_flag) { cancelled = 1; break; }
            float now = qmx_app_time_ms();
            if (st == QMX_STEP_PREFILL) {
                if (res.prefill_done >= res.prefill_total) {
                    t_pf = now;
                    pf_marked = 1;
                }
                double el_pf = (double)(now - t0);
                double live_tps = (el_pf > 0.001 && res.prefill_done > 0)
                                ? ((double)res.prefill_done * 1000.0 / el_pf) : 0.0;
                double frac = ((double)r + (double)res.prefill_done / (double)work_per_round) / (double)rounds_planned;
                int pct = 10 + (int)(frac * 90.0);
                if (pct < 10) pct = 10;
                if (pct > 99) pct = 99;
                int pn = snprintf(ev_buf, sizeof(ev_buf),
                                  "{\"pct\":%d,\"round\":%d,\"rounds_total\":%d,"
                                  "\"stage\":\"prefill\",\"done\":%d,\"total\":%d,"
                                  "\"live_tps\":%.2f,\"elapsed_ms\":%.1f}",
                                  pct, r + 1, rounds_planned,
                                  res.prefill_done, res.prefill_total,
                                  live_tps, (double)(now - diag_t0));
                if (pn <= 0 || srv_send_sse_event(cli, "progress", ev_buf, (size_t)pn) != 0) {
                    cancelled = 1;
                }
                last_prog_t = now;
            } else if (st == QMX_STEP_TOKEN) {
                uint32_t dec_done = gen.decode_tokens;
                int emit_now = (dec_done <= 2u || (int)dec_done >= target_dec ||
                                (dec_done & 1u) == 0u || (now - last_prog_t) >= 35.0f) ? 1 : 0;
                if (emit_now) {
                    double el_dec = (double)(now - t_pf);
                    double live_tps = (el_dec > 0.001 && dec_done > 0u)
                                    ? ((double)dec_done * 1000.0 / el_dec) : 0.0;
                    double frac = ((double)r + (double)(target_pf + (int)dec_done) / (double)work_per_round) / (double)rounds_planned;
                    int pct = 10 + (int)(frac * 90.0);
                    if (pct < 10) pct = 10;
                    if (pct > 99) pct = 99;
                    int pn = snprintf(ev_buf, sizeof(ev_buf),
                                      "{\"pct\":%d,\"round\":%d,\"rounds_total\":%d,"
                                      "\"stage\":\"decode\",\"done\":%u,\"total\":%d,"
                                      "\"live_tps\":%.2f,\"elapsed_ms\":%.1f}",
                                      pct, r + 1, rounds_planned,
                                      dec_done, target_dec,
                                      live_tps, (double)(now - diag_t0));
                    if (pn <= 0 || srv_send_sse_event(cli, "progress", ev_buf, (size_t)pn) != 0) {
                        cancelled = 1;
                    }
                    last_prog_t = now;
                }
            } else {
                break;
            }
        }
        if (cancelled) break;
        if (st == QMX_STEP_ERROR) { round_ok = 0; overall_ok = 0; }
        float t1 = qmx_app_time_ms();
        if (!pf_marked) t_pf = t1;
        if (!diag_is_finite_f32(gen.step0_checksum)) { round_ok = 0; overall_ok = 0; }

        double pf_ms   = (double)(t_pf - t0);
        double dec_ms  = (double)(t1 - t_pf);
        double pf_tps  = (pf_ms  > 0.001 && gen.prefill_tokens > 0u) ? ((double)gen.prefill_tokens * 1000.0 / pf_ms)  : 0.0;
        double dec_tps = (dec_ms > 0.001 && gen.decode_tokens  > 0u) ? ((double)gen.decode_tokens  * 1000.0 / dec_ms) : 0.0;

        DiagRoundMetric *rm = &rounds[rounds_done];
        rm->round_idx      = r + 1;
        rm->prefill_tokens = gen.prefill_tokens;
        rm->prefill_ms     = pf_ms;
        rm->prefill_tps    = pf_tps;
        rm->decode_tokens  = gen.decode_tokens;
        rm->decode_ms      = dec_ms;
        rm->decode_tps     = dec_tps;
        rm->step0_checksum = gen.step0_checksum;
        rm->ok             = round_ok;
        rounds_done++;

        int rn = snprintf(ev_buf, sizeof(ev_buf),
                          "{\"round\":%d,\"rounds_total\":%d,"
                          "\"prefill_tokens\":%u,\"prefill_ms\":%.2f,\"prefill_tps\":%.2f,"
                          "\"decode_tokens\":%u,\"decode_ms\":%.2f,\"decode_tps\":%.2f,"
                          "\"step0_checksum\":%.6f,\"ok\":%s}",
                          rm->round_idx, rounds_planned,
                          rm->prefill_tokens, rm->prefill_ms, rm->prefill_tps,
                          rm->decode_tokens, rm->decode_ms, rm->decode_tps,
                          (double)rm->step0_checksum, rm->ok ? "true" : "false");
        if (rn <= 0 || srv_send_sse_event(cli, "round_done", ev_buf, (size_t)rn) != 0) {
            cancelled = 1;
            break;
        }
    }

    /* Always reset KV cache and release lock before final send / exit */
    srv->kv_len = 0;
    (void)qmx_accel_kv_truncate(&srv->model, 0);
    srv_lock_release(&srv->infer_lock);

    if (cancelled || rounds_done <= 0) return;

    double pf_arr[5], dec_arr[5];
    double pf_ms_arr[5], dec_ms_arr[5];
    int checksum_consistent = 1;
    float base_chk = rounds[0].step0_checksum;
    for (int i = 0; i < rounds_done; i++) {
        pf_arr[i]     = rounds[i].prefill_tps;
        dec_arr[i]    = rounds[i].decode_tps;
        pf_ms_arr[i]  = rounds[i].prefill_ms;
        dec_ms_arr[i] = rounds[i].decode_ms;
        if (!diag_is_finite_f32(rounds[i].step0_checksum) ||
            fabs((double)rounds[i].step0_checksum - (double)base_chk) > 1e-4) {
            checksum_consistent = 0;
        }
    }

    double pf_med = 0.0, pf_min = 0.0, pf_max = 0.0, pf_cv = 0.0;
    double dec_med = 0.0, dec_min = 0.0, dec_max = 0.0, dec_cv = 0.0;
    double pf_ms_med = 0.0, dec_ms_med = 0.0, dummy1 = 0.0, dummy2 = 0.0, dummy3 = 0.0;
    diag_compute_stats(pf_arr, rounds_done, &pf_med, &pf_min, &pf_max, &pf_cv);
    diag_compute_stats(dec_arr, rounds_done, &dec_med, &dec_min, &dec_max, &dec_cv);
    diag_compute_stats(pf_ms_arr, rounds_done, &pf_ms_med, &dummy1, &dummy2, &dummy3);
    diag_compute_stats(dec_ms_arr, rounds_done, &dec_ms_med, &dummy1, &dummy2, &dummy3);

    /* Final 100% progress pulse + result event */
    {
        int pn = snprintf(ev_buf, sizeof(ev_buf),
                          "{\"pct\":100,\"round\":%d,\"rounds_total\":%d,"
                          "\"stage\":\"done\",\"done\":%d,\"total\":%d,"
                          "\"live_tps\":%.2f,\"elapsed_ms\":%.1f}",
                          rounds_done, rounds_done, target_dec, target_dec,
                          dec_med, (double)(qmx_app_time_ms() - diag_t0));
        if (pn > 0) (void)srv_send_sse_event(cli, "progress", ev_buf, (size_t)pn);
    }

    DynStr out;
    dyn_init(&out);
    char buf[1024];
    int n = snprintf(buf, sizeof(buf),
                     "{\"status\":\"%s\",\"version\":\"%s\",\"os\":\"%s\",\"arch\":\"%s\",\"model\":\"",
                     overall_ok ? "ok" : "error", QMX_RUNTIME_VERSION_STR, QMX_SRV_OS_STR, QMX_SRV_ARCH_STR);
    if (n > 0 &&
        dyn_append_mem(&out, buf, (size_t)n) == 0 &&
        dyn_append_json_escaped(&out, model_id, strlen(model_id)) == 0 &&
        dyn_append_str(&out, "\",\"accel\":\"") == 0 &&
        dyn_append_json_escaped(&out, accel_st, strlen(accel_st)) == 0) {
        int m = snprintf(buf, sizeof(buf),
                         "\",\"backend\":\"%s\",\"threads\":%d,\"kv_type\":\"%s\","
                         "\"mode\":\"%s\",\"ctx\":%u,\"arena_kb\":%.2f,"
                         "\"budget_profile\":\"%s\",\"rounds_completed\":%d,\"rounds_planned\":%d,"
                         "\"warmup_ms\":%.2f,\"warmup_prefill_tokens\":%u,\"warmup_prefill_ms\":%.2f,\"warmup_prefill_tps\":%.2f,"
                         "\"warmup_decode_tokens\":%u,\"warmup_decode_ms\":%.2f,\"warmup_decode_tps\":%.2f,"
                         "\"prefill_tokens\":%u,\"prefill_ms\":%.2f,\"prefill_tps\":%.2f,"
                         "\"prefill_min_tps\":%.2f,\"prefill_max_tps\":%.2f,\"prefill_cv_pct\":%.2f,"
                         "\"decode_tokens\":%u,\"decode_ms\":%.2f,\"decode_tps\":%.2f,"
                         "\"decode_min_tps\":%.2f,\"decode_max_tps\":%.2f,\"decode_cv_pct\":%.2f,"
                         "\"step0_checksum\":%.6f,\"checksum_consistent\":%s,\"rounds\":[",
                         bname, info.num_threads, kv_str,
                         info.stream_mode ? "STREAM" : "RAM",
                         info.max_seq_len,
                         (double)((float)stats.arena_used / 1024.0f),
                         budget_profile, rounds_done, rounds_planned,
                         warmup_ms, warmup_pf_toks, warmup_pf_ms, warmup_pf_tps,
                         warmup_dec_toks, warmup_dec_ms, warmup_dec_tps,
                         rounds[0].prefill_tokens, pf_ms_med, pf_med,
                         pf_min, pf_max, pf_cv,
                         rounds[0].decode_tokens, dec_ms_med, dec_med,
                         dec_min, dec_max, dec_cv,
                         (double)base_chk, checksum_consistent ? "true" : "false");
        int ok_json = (m > 0 && dyn_append_mem(&out, buf, (size_t)m) == 0);
        for (int i = 0; i < rounds_done && ok_json; i++) {
            if (i > 0 && dyn_append_str(&out, ",") != 0) { ok_json = 0; break; }
            int rm_n = snprintf(buf, sizeof(buf),
                                "{\"round\":%d,\"prefill_tokens\":%u,\"prefill_ms\":%.2f,\"prefill_tps\":%.2f,"
                                "\"decode_tokens\":%u,\"decode_ms\":%.2f,\"decode_tps\":%.2f,"
                                "\"step0_checksum\":%.6f,\"ok\":%s}",
                                rounds[i].round_idx,
                                rounds[i].prefill_tokens, rounds[i].prefill_ms, rounds[i].prefill_tps,
                                rounds[i].decode_tokens, rounds[i].decode_ms, rounds[i].decode_tps,
                                (double)rounds[i].step0_checksum, rounds[i].ok ? "true" : "false");
            if (rm_n <= 0 || dyn_append_mem(&out, buf, (size_t)rm_n) != 0) ok_json = 0;
        }
        if (ok_json && dyn_append_str(&out, "]}") == 0) {
            (void)srv_send_sse_event(cli, "result", out.data, out.len);
        }
    }
    dyn_free(&out);
}

static const char *srv_backend_key(QmxBackend b) {
    switch (b) {
        case QMX_BACKEND_SCALAR:     return "scalar";
        case QMX_BACKEND_P54C:       return "p54c";
        case QMX_BACKEND_MMX:        return "mmx";
        case QMX_BACKEND_3DNOW:      return "3dnow";
        case QMX_BACKEND_SSE:        return "sse";
        case QMX_BACKEND_SSE2:       return "sse2";
        case QMX_BACKEND_SSE3:       return "sse3";
        case QMX_BACKEND_SSSE3:      return "ssse3";
        case QMX_BACKEND_SSE41:      return "sse4.1";
        case QMX_BACKEND_SSE42:      return "sse4.2";
        case QMX_BACKEND_AVX:        return "avx";
        case QMX_BACKEND_AVX2:       return "avx2";
        case QMX_BACKEND_AVX512:     return "avx512";
        case QMX_BACKEND_NEON:       return "neon";
        case QMX_BACKEND_NEON_DOT:   return "neon_dot";
        case QMX_BACKEND_ARM_DSP:    return "arm_dsp";
        case QMX_BACKEND_AUTO:       return "auto";
        default:                     return "scalar";
    }
}

static int srv_backend_avail(QmxBackend b) {
    if (b == QMX_BACKEND_AUTO || b == QMX_BACKEND_SCALAR) return 1;
    if (qmx_get_backend_ops(b) == &qmx_ops_scalar) return 0;
    switch (b) {
        case QMX_BACKEND_AVX512:   return qmx_cpu_has_avx512();
        case QMX_BACKEND_AVX2:     return qmx_cpu_has_avx2();
        case QMX_BACKEND_AVX:      return qmx_cpu_has_avx();
        case QMX_BACKEND_SSE42:    return qmx_cpu_has_sse42();
        case QMX_BACKEND_SSE41:    return qmx_cpu_has_sse41();
        case QMX_BACKEND_SSSE3:    return qmx_cpu_has_ssse3();
        case QMX_BACKEND_SSE3:     return qmx_cpu_has_sse3();
        case QMX_BACKEND_SSE2:     return qmx_cpu_has_sse2();
        case QMX_BACKEND_SSE:      return qmx_cpu_has_sse();
        case QMX_BACKEND_MMX:      return qmx_cpu_has_mmx();
        case QMX_BACKEND_3DNOW:    return qmx_cpu_has_3dnow();
        case QMX_BACKEND_NEON_DOT: return qmx_cpu_has_neon_dot();
        case QMX_BACKEND_NEON:     return qmx_cpu_has_neon();
        case QMX_BACKEND_ARM_DSP:  return qmx_cpu_has_arm_dsp();
        default:                   return 0;
    }
}

static void srv_derive_model_id_str(const char *uri, const char *alias, char out[128]) {
    if (alias && alias[0] != '\0') {
        snprintf(out, 128u, "%s", alias);
        return;
    }
    if (!uri || uri[0] == '\0') {
        strcpy(out, "qmx-model");
        return;
    }
    const char *base = uri;
    const char *s1 = strrchr(uri, '/');
    const char *s2 = strrchr(uri, '\\');
    if (s1 && s1 + 1 > base) base = s1 + 1;
    if (s2 && s2 + 1 > base) base = s2 + 1;
    snprintf(out, 128u, "%s", base[0] ? base : "qmx-model");
}

static int srv_safe_model_filename(const char *name) {
    if (!name || name[0] == '\0') return 0;
    size_t len = strlen(name);
    if (len < 5u || len > 240u) return 0;
    if (strstr(name, "..") != NULL) return 0;
    for (size_t i = 0u; i < len; i++) {
        if (name[i] == '/' || name[i] == '\\' || name[i] == ':') return 0;
    }
    const char *ext = name + len - 4u;
    return (ext[0] == '.' &&
            (ext[1] == 'q' || ext[1] == 'Q') &&
            (ext[2] == 'm' || ext[2] == 'M') &&
            (ext[3] == 'x' || ext[3] == 'X'));
}

static void handle_runtime_config(QmxServer *srv, qmx_srv_sock_t cli,
                                  const char *cors_origin, int refresh_accels) {
    QmxModelInfo info;
    QmxStats stats;
    memset(&info, 0, sizeof(info));
    memset(&stats, 0, sizeof(stats));
    char active_id[128];
    char mdir[256];
    char cur_accel[64];
    char cur_accel_opts[256];
    char accel_st[128];
    accel_st[0] = '\0';

    QmxAccelDeviceInfo devs[16];
    int n_devs = 0;

    srv_lock_acquire(&srv->infer_lock);
    int loaded = srv->model_loaded;
    if (loaded) {
        qmx_get_model_info(&srv->model, &info);
        qmx_get_stats(&srv->model, &stats);
        qmx_accel_format_status(&srv->model, accel_st, sizeof(accel_st));
    } else {
        info.backend = srv->requested_backend;
        info.backend_name = "Scalar";
        info.kv_type = srv->cfg.load_params.kv_type;
        info.stream_mode = srv->cfg.load_params.force_stream ? 1 : 0;
        info.max_seq_len = srv->cfg.load_params.override_max_seq;
    }
    snprintf(active_id, sizeof(active_id), "%s", loaded ? srv->model_id : "");
    snprintf(mdir, sizeof(mdir), "%s", srv->model_dir[0] ? srv->model_dir : ".");
    snprintf(cur_accel, sizeof(cur_accel), "%s", srv->active_accel);
    snprintf(cur_accel_opts, sizeof(cur_accel_opts), "%s", srv->active_accel_opts);
    QmxBackend req_b = srv->requested_backend;
    int req_th = srv->requested_threads;
    size_t max_ram_mb = srv->cfg.load_params.max_ram_bytes / (1024u * 1024u);

    if (!srv->cached_accels_valid || refresh_accels) {
        int n = qmx_plugin_probe_accel_devices("all", srv->cached_accels, 16);
        if (n < 0) n = 0;
        if (n > 16) n = 16;
        srv->cached_accels_cnt   = n;
        srv->cached_accels_valid = 1;
    }
    n_devs = srv->cached_accels_cnt;
    if (n_devs > 0) {
        memcpy(devs, srv->cached_accels, (size_t)n_devs * sizeof(devs[0]));
    }
    srv_lock_release(&srv->infer_lock);

    const char *kv_str = (info.kv_type == QMX_KV_Q8) ? "q8"
                       : ((info.kv_type == QMX_KV_FP16) ? "fp16" : "fp32");

    DynStr out;
    dyn_init(&out);
    char buf[512];
    int n = snprintf(buf, sizeof(buf),
                     "{\"status\":\"%s\",\"model_loaded\":%s,\"version\":\"%s\",\"active_model\":\"",
                     loaded ? "ok" : "degraded", loaded ? "true" : "false",
                     QMX_RUNTIME_VERSION_STR);
    if (n <= 0 || dyn_append_mem(&out, buf, (size_t)n) != 0 ||
        dyn_append_json_escaped(&out, active_id, strlen(active_id)) != 0) {
        dyn_free(&out);
        return;
    }

    int m = snprintf(buf, sizeof(buf),
                     "\",\"backend\":\"%s\",\"backend_name\":\"%s\",\"requested_backend\":\"%s\","
                     "\"threads\":%d,\"requested_threads\":%d,\"max_threads\":%d,"
                     "\"ctx\":%u,\"orig_max_seq_len\":%u,\"kv_type\":\"%s\","
                     "\"stream\":%s,\"max_ram_mb\":%zu,\"arena_kb\":%.2f,\"available_backends\":[",
                     srv_backend_key(info.backend),
                     info.backend_name ? info.backend_name : "Scalar",
                     srv_backend_key(req_b),
                     info.num_threads, req_th, QMX_MAX_THREADS,
                     info.max_seq_len, info.orig_max_seq_len, kv_str,
                     info.stream_mode ? "true" : "false",
                     max_ram_mb, (double)((float)stats.arena_used / 1024.0f));
    if (m <= 0 || dyn_append_mem(&out, buf, (size_t)m) != 0) {
        dyn_free(&out);
        return;
    }

    static const QmxBackend kOrder[] = {
        QMX_BACKEND_AUTO, QMX_BACKEND_AVX512, QMX_BACKEND_AVX2, QMX_BACKEND_AVX,
        QMX_BACKEND_SSE42, QMX_BACKEND_SSE41, QMX_BACKEND_SSSE3, QMX_BACKEND_SSE3,
        QMX_BACKEND_SSE2, QMX_BACKEND_SSE, QMX_BACKEND_MMX, QMX_BACKEND_3DNOW,
        QMX_BACKEND_NEON_DOT, QMX_BACKEND_NEON, QMX_BACKEND_ARM_DSP, QMX_BACKEND_SCALAR
    };
    int b_cnt = 0;
    for (size_t i = 0u; i < sizeof(kOrder) / sizeof(kOrder[0]); i++) {
        if (!srv_backend_avail(kOrder[i])) continue;
        if (b_cnt > 0 && dyn_append_str(&out, ",") != 0) { dyn_free(&out); return; }
        const char *bk = srv_backend_key(kOrder[i]);
        if (dyn_append_str(&out, "\"") != 0 || dyn_append_str(&out, bk) != 0 || dyn_append_str(&out, "\"") != 0) {
            dyn_free(&out);
            return;
        }
        b_cnt++;
    }
    if (dyn_append_str(&out, "],\"models\":[") != 0) { dyn_free(&out); return; }

    QmxSession *scan = (QmxSession *)calloc(1u, sizeof(QmxSession));
    int m_cnt = 0;
    int saw_active = 0;
    if (scan) {
        int found = qmx_session_scan_models(scan, mdir);
        for (int i = 0; i < found; i++) {
            if (active_id[0] != '\0' && strcmp(scan->models[i], active_id) == 0) saw_active = 1;
            if (m_cnt > 0 && dyn_append_str(&out, ",") != 0) { free(scan); dyn_free(&out); return; }
            if (dyn_append_str(&out, "\"") != 0 ||
                dyn_append_json_escaped(&out, scan->models[i], strlen(scan->models[i])) != 0 ||
                dyn_append_str(&out, "\"") != 0) {
                free(scan);
                dyn_free(&out);
                return;
            }
            m_cnt++;
        }
        free(scan);
    }
    if (!saw_active && active_id[0] != '\0') {
        if (m_cnt > 0 && dyn_append_str(&out, ",") != 0) { dyn_free(&out); return; }
        if (dyn_append_str(&out, "\"") != 0 ||
            dyn_append_json_escaped(&out, active_id, strlen(active_id)) != 0 ||
            dyn_append_str(&out, "\"") != 0) {
            dyn_free(&out);
            return;
        }
    }
    QmxBurstCliOpts b_cur;
    qmx_app_extract_burst_opts(cur_accel_opts, &b_cur);
#if defined(QMX_ENABLE_DYNAMIC_PLUGINS) && !defined(QMX_NO_PLUGINS)
    const char *plugins_en_str = "true";
#else
    const char *plugins_en_str = "false";
#endif
    int bn = snprintf(buf, sizeof(buf),
                      "],\"plugins_enabled\":%s,\"burst_mode\":\"%s\",\"burst_chunk\":%d,\"split_pct\":%d,\"devices\":\"",
                      plugins_en_str,
                      b_cur.mode[0] ? b_cur.mode : "off",
                      b_cur.chunk,
                      b_cur.split_pct);
    if (bn <= 0 ||
        dyn_append_mem(&out, buf, (size_t)bn) != 0 ||
        dyn_append_json_escaped(&out, b_cur.devices, strlen(b_cur.devices)) != 0 ||
        dyn_append_str(&out, "\",\"accel\":\"") != 0 ||
        dyn_append_json_escaped(&out, cur_accel, strlen(cur_accel)) != 0 ||
        dyn_append_str(&out, "\",\"accel_opts\":\"") != 0 ||
        dyn_append_json_escaped(&out, cur_accel_opts, strlen(cur_accel_opts)) != 0 ||
        dyn_append_str(&out, "\",\"accel_status\":\"") != 0 ||
        dyn_append_json_escaped(&out, accel_st, strlen(accel_st)) != 0 ||
        dyn_append_str(&out, "\",\"available_accels\":[") != 0) {
        dyn_free(&out);
        return;
    }
    for (int di = 0; di < n_devs; di++) {
        if (di > 0 && dyn_append_str(&out, ",") != 0) { dyn_free(&out); return; }
        if (dyn_append_str(&out, "{\"name\":\"") != 0 ||
            dyn_append_json_escaped(&out, devs[di].name, strlen(devs[di].name)) != 0 ||
            dyn_append_str(&out, "\",\"backend\":\"") != 0 ||
            dyn_append_json_escaped(&out, devs[di].backend, strlen(devs[di].backend)) != 0) {
            dyn_free(&out);
            return;
        }
        int dn = snprintf(buf, sizeof(buf),
                          "\",\"tier\":%u,\"unified\":%s,\"index\":%u,\"vram_total_mb\":%llu,\"vram_avail_mb\":%llu}",
                          (unsigned)devs[di].tier,
                          devs[di].is_unified ? "true" : "false",
                          (unsigned)devs[di].device_index,
                          (unsigned long long)(devs[di].vram_total_bytes / (1024ULL * 1024ULL)),
                          (unsigned long long)(devs[di].vram_avail_bytes / (1024ULL * 1024ULL)));
        if (dn <= 0 || dyn_append_mem(&out, buf, (size_t)dn) != 0) { dyn_free(&out); return; }
    }
    if (dyn_append_str(&out, "]}") == 0) {
        srv_send_json(cli, cors_origin,
                      loaded ? 200 : 503,
                      loaded ? "OK" : "Service Unavailable",
                      out.data, out.len);
    }
    dyn_free(&out);
}

static void handle_runtime_reload(QmxServer *srv, qmx_srv_sock_t cli, const char *cors_origin,
                                  const char *body, size_t body_len) {
    if (!body || body_len == 0u) {
        srv_send_error(cli, cors_origin, 400, "Bad Request", "Empty reload payload", "invalid_request_error");
        return;
    }
    const char *end = body + body_len;
    const char *root = json_skip_ws(body, end);
    if (root >= end || *root != '{') {
        srv_send_error(cli, cors_origin, 400, "Bad Request", "Expected JSON object", "invalid_request_error");
        return;
    }

    srv_lock_acquire(&srv->infer_lock);

    int was_loaded = srv->model_loaded;
    QmxModelInfo cur_info;
    memset(&cur_info, 0, sizeof(cur_info));
    if (was_loaded) {
        qmx_get_model_info(&srv->model, &cur_info);
    } else {
        cur_info.kv_type     = srv->cfg.load_params.kv_type;
        cur_info.stream_mode = srv->cfg.load_params.force_stream ? 1 : 0;
        cur_info.max_seq_len = srv->cfg.load_params.override_max_seq;
    }

    char new_path[512];
    snprintf(new_path, sizeof(new_path), "%s", srv->active_model_path);
    int model_changed = 0;

    const char *v_mod = json_find_key(root, end, "model");
    if (v_mod && *v_mod == '"') {
        DynStr ms;
        dyn_init(&ms);
        if (json_decode_string(v_mod, end, &ms) && ms.data && ms.len > 0u) {
            if (!was_loaded || strcmp(ms.data, srv->model_id) != 0) {
                if (!srv_safe_model_filename(ms.data)) {
                    dyn_free(&ms);
                    srv_lock_release(&srv->infer_lock);
                    srv_send_error(cli, cors_origin, 400, "Bad Request", "Invalid model filename", "invalid_request_error");
                    return;
                }
                if (srv->model_dir[0] == '\0' || strcmp(srv->model_dir, ".") == 0) {
                    snprintf(new_path, sizeof(new_path), "%s", ms.data);
                } else {
                    snprintf(new_path, sizeof(new_path), "%s/%s", srv->model_dir, ms.data);
                }
                model_changed = 1;
            }
        }
        dyn_free(&ms);
    }

    QmxBackend new_backend = srv->requested_backend;
    int backend_changed = 0;
    const char *v_bk = json_find_key(root, end, "backend");
    if (v_bk && *v_bk == '"') {
        DynStr bs;
        dyn_init(&bs);
        if (json_decode_string(v_bk, end, &bs) && bs.data && bs.len > 0u) {
            QmxBackend parsed = qmx_app_parse_backend(bs.data);
            if (!srv_backend_avail(parsed)) {
                dyn_free(&bs);
                srv_lock_release(&srv->infer_lock);
                srv_send_error(cli, cors_origin, 400, "Bad Request", "Requested ISA backend is not supported on this CPU", "invalid_request_error");
                return;
            }
            if (parsed != new_backend) {
                new_backend = parsed;
                backend_changed = 1;
            }
        }
        dyn_free(&bs);
    }

    int new_threads = srv->requested_threads;
    const char *v_th = json_find_key(root, end, "threads");
    if (v_th) {
        char *ep = NULL;
        long tv = strtol(v_th, &ep, 10);
        if (ep != v_th && tv >= 0 && tv <= QMX_MAX_THREADS) {
            new_threads = (int)tv;
        }
    }

    uint32_t new_ctx = (model_changed || !was_loaded) ? 0u : cur_info.max_seq_len;
    const char *v_ctx = json_find_key(root, end, "ctx");
    if (v_ctx) {
        char *ep = NULL;
        unsigned long cv = strtoul(v_ctx, &ep, 10);
        if (ep != v_ctx && (cv == 0u || (cv >= 64u && cv <= 131072u))) {
            new_ctx = (uint32_t)cv;
        }
    }

    QmxKvType new_kv = cur_info.kv_type;
    const char *v_kv = json_find_key(root, end, "kv_type");
    if (v_kv && *v_kv == '"') {
        DynStr ks;
        dyn_init(&ks);
        if (json_decode_string(v_kv, end, &ks) && ks.data) {
            if (strcmp(ks.data, "fp16") == 0 || strcmp(ks.data, "f16") == 0) new_kv = QMX_KV_FP16;
            else if (strcmp(ks.data, "q8") == 0 || strcmp(ks.data, "int8") == 0) new_kv = QMX_KV_Q8;
            else if (strcmp(ks.data, "fp32") == 0 || strcmp(ks.data, "f32") == 0) new_kv = QMX_KV_FP32;
        }
        dyn_free(&ks);
    }

    int new_stream = cur_info.stream_mode ? 1 : 0;
    const char *v_st = json_find_key(root, end, "stream");
    if (v_st) {
        if (strncmp(v_st, "true", 4) == 0) new_stream = 1;
        else if (strncmp(v_st, "false", 5) == 0) new_stream = 0;
    }

    size_t new_max_ram = srv->cfg.load_params.max_ram_bytes;
    const char *v_ram = json_find_key(root, end, "max_ram_mb");
    if (v_ram) {
        char *ep = NULL;
        unsigned long long mb = strtoull(v_ram, &ep, 10);
        if (ep != v_ram && mb <= 65536ull) {
            new_max_ram = (size_t)(mb * 1024ULL * 1024ULL);
        }
    }

    char new_accel[64];
    char new_accel_opts[256];
    snprintf(new_accel, sizeof(new_accel), "%s", srv->active_accel);
    snprintf(new_accel_opts, sizeof(new_accel_opts), "%s", srv->active_accel_opts);
    const char *v_acc = json_find_key(root, end, "accel");
    int explicit_accel_off = 0;
    if (v_acc && *v_acc == '"') {
        DynStr as;
        dyn_init(&as);
        if (json_decode_string(v_acc, end, &as) && as.data) {
            snprintf(new_accel, sizeof(new_accel), "%s", as.data);
            if (new_accel[0] == '\0' || strcmp(new_accel, "none") == 0 ||
                strcmp(new_accel, "off") == 0 || strcmp(new_accel, "cpu") == 0) {
                new_accel[0] = '\0';
                explicit_accel_off = 1;
            }
        }
        dyn_free(&as);
    }
    const char *v_aopt = json_find_key(root, end, "accel_opts");
    if (v_aopt && *v_aopt == '"') {
        DynStr os;
        dyn_init(&os);
        if (json_decode_string(v_aopt, end, &os) && os.data) {
            snprintf(new_accel_opts, sizeof(new_accel_opts), "%s", os.data);
        }
        dyn_free(&os);
    }

    QmxBurstCliOpts new_burst;
    memset(&new_burst, 0, sizeof(new_burst));
    if (explicit_accel_off) new_burst.clear_mask |= QMX_BURST_NO_AUTO_ACCEL;
    int has_burst_fields = 0;
    const char *v_bm = json_find_key(root, end, "burst_mode");
    if (v_bm && *v_bm == '"') {
        DynStr bs;
        dyn_init(&bs);
        if (json_decode_string(v_bm, end, &bs) && bs.data) {
            snprintf(new_burst.mode, sizeof(new_burst.mode), "%s", bs.data);
            new_burst.clear_mask |= QMX_BURST_CLEAR_MODE;
            has_burst_fields = 1;
        }
        dyn_free(&bs);
    }
    const char *v_bc = json_find_key(root, end, "burst_chunk");
    if (v_bc) {
        char *ep = NULL;
        long bv = strtol(v_bc, &ep, 10);
        if (ep != v_bc && bv >= 0 && bv <= 64) {
            new_burst.chunk = (int)bv;
            new_burst.clear_mask |= QMX_BURST_CLEAR_CHUNK;
            has_burst_fields = 1;
        }
    }
    const char *v_sp = json_find_key(root, end, "split_pct");
    if (v_sp) {
        char *ep = NULL;
        long sv = strtol(v_sp, &ep, 10);
        if (ep != v_sp && sv >= 0 && sv <= 99) {
            new_burst.split_pct = (int)sv;
            new_burst.clear_mask |= QMX_BURST_CLEAR_SPLIT;
            has_burst_fields = 1;
        }
    }
    const char *v_dv = json_find_key(root, end, "devices");
    if (v_dv && *v_dv == '"') {
        DynStr ds;
        dyn_init(&ds);
        if (json_decode_string(v_dv, end, &ds) && ds.data) {
            snprintf(new_burst.devices, sizeof(new_burst.devices), "%s", ds.data);
            new_burst.clear_mask |= QMX_BURST_CLEAR_DEVICES;
            has_burst_fields = 1;
        }
        dyn_free(&ds);
    }
    const char *srv_exe = srv->exe_path[0] ? srv->exe_path : NULL;
    if (has_burst_fields) {
        char composed[256];
        qmx_app_prepare_burst_accel(srv_exe, &new_burst,
                                    new_accel, sizeof(new_accel),
                                    new_accel_opts, composed, sizeof(composed));
        snprintf(new_accel_opts, sizeof(new_accel_opts), "%s", composed);
        srv->cached_accels_valid = 0;
    } else if (new_accel[0] != '\0' && strcmp(new_accel, "none") != 0 &&
               strcmp(new_accel, "off") != 0 && strcmp(new_accel, "cpu") != 0) {
        if (qmx_app_autoload_qvx_plugin(srv_exe) == 0) {
            srv->cached_accels_valid = 0;
        }
    }
    int accel_changed = (strcmp(new_accel, srv->active_accel) != 0 ||
                         strcmp(new_accel_opts, srv->active_accel_opts) != 0);

    int need_full_reload = !was_loaded || model_changed || accel_changed ||
                           (new_ctx != cur_info.max_seq_len) ||
                           (new_kv != cur_info.kv_type) ||
                           (new_stream != (cur_info.stream_mode ? 1 : 0)) ||
                           (new_max_ram != srv->cfg.load_params.max_ram_bytes);

    if (!need_full_reload) {
        if (backend_changed) {
            srv->requested_backend = new_backend;
            srv->cfg.load_params.backend = new_backend;
            qmx_bind_backend_ops(&srv->model, new_backend);
            if (new_backend == QMX_BACKEND_AUTO && cur_info.hidden_dim >= 256u) {
                QmxBackend tuned = qmx_autotune_backend(cur_info.hidden_dim, cur_info.intermediate_dim);
                if (tuned != srv->model.backend) qmx_bind_backend_ops(&srv->model, tuned);
            }
        }
        srv->requested_threads = new_threads;
        int eff_th = (new_threads > 0) ? new_threads : qmx_recommend_threads(&srv->model);
        qmx_set_num_threads(&srv->model, eff_th);
        srv_lock_release(&srv->infer_lock);
        handle_runtime_config(srv, cli, cors_origin, 0);
        return;
    }

    /* Validate target local file (and CRC32 if enabled) before freeing current model */
    if (strstr(new_path, "://") == NULL) {
        FILE *probe = fopen(new_path, "rb");
        if (!probe) {
            srv_lock_release(&srv->infer_lock);
            srv_send_error(cli, cors_origin, 404, "Not Found", "Selected .qmx cartridge file not found", "invalid_request_error");
            return;
        }
        fclose(probe);
        if (srv->cfg.verify_crc != 0) {
            uint32_t stored_crc = 0u, calc_crc = 0u;
            int crc_rc = qmx_verify_crc_file(new_path, 0u, 0u, &stored_crc, &calc_crc);
            if (crc_rc < 0) {
                srv_lock_release(&srv->infer_lock);
                srv_send_error(cli, cors_origin, 400, "Bad Request",
                               "CRC32 verification failed for target cartridge", "invalid_request_error");
                return;
            }
        }
    }

    char old_path[512];
    snprintf(old_path, sizeof(old_path), "%s", srv->active_model_path);
    QmxLoadParams old_lp = srv->cfg.load_params;
    QmxBackend old_req_b = srv->requested_backend;
    int old_req_th = srv->requested_threads;

    QmxLoadParams new_lp = old_lp;
    new_lp.override_max_seq = new_ctx;
    new_lp.backend          = new_backend;
    new_lp.kv_type          = new_kv;
    new_lp.force_stream     = new_stream;
    new_lp.max_ram_bytes    = new_max_ram;
    new_lp.accel            = new_accel[0] ? new_accel : NULL;
    new_lp.accel_opts       = new_accel_opts[0] ? new_accel_opts : NULL;

    free(srv->kv_tokens);
    srv->kv_tokens = NULL;
    srv->kv_len    = 0;
    srv->kv_cap    = 0;
    if (srv->has_tok) {
        qmx_tokenizer_free(&srv->tok);
        srv->has_tok = 0;
    }
    srv->model_loaded = 0;
    if (was_loaded) {
        qmx_free(&srv->model);
    }
    memset(&srv->model, 0, sizeof(srv->model));

    int load_rc = -1;
    if (strstr(new_path, "://") != NULL) {
        load_rc = qmx_app_load_uri_model_ex(new_path, &new_lp, srv->cfg.verify_crc,
                                            &srv->model, &srv->tok, &srv->has_tok);
    } else {
        if (qmx_load_ex(&srv->model, new_path, 0u, 0u, &new_lp) == 0) {
            QmxModelInfo ni;
            qmx_get_model_info(&srv->model, &ni);
            qmx_app_reload_tokenizer(&ni, new_path, 0u, NULL, &srv->tok, &srv->has_tok);
            load_rc = 0;
        }
    }

    if (load_rc != 0) {
        int rollback_ok = 0;
        if (was_loaded && old_path[0] != '\0') {
            if (strstr(old_path, "://") != NULL) {
                if (qmx_app_load_uri_model_ex(old_path, &old_lp, 0, &srv->model, &srv->tok, &srv->has_tok) == 0) {
                    rollback_ok = 1;
                }
            } else if (qmx_load_ex(&srv->model, old_path, 0u, 0u, &old_lp) == 0) {
                QmxModelInfo oi;
                qmx_get_model_info(&srv->model, &oi);
                qmx_app_reload_tokenizer(&oi, old_path, 0u, NULL, &srv->tok, &srv->has_tok);
                rollback_ok = 1;
            }
        }
        if (rollback_ok) {
            srv->model_loaded = 1;
            QmxModelInfo oi;
            qmx_get_model_info(&srv->model, &oi);
            int ocap = (oi.max_seq_len >= 16u) ? (int)oi.max_seq_len : 16;
            srv->kv_tokens = (int *)malloc((size_t)ocap * sizeof(int));
            srv->kv_cap    = srv->kv_tokens ? ocap : 0;
            int eff_old = (old_req_th > 0) ? old_req_th : qmx_recommend_threads(&srv->model);
            qmx_set_num_threads(&srv->model, eff_old);
            srv->requested_backend = old_req_b;
            srv->requested_threads = old_req_th;
            srv_lock_release(&srv->infer_lock);
            srv_send_error(cli, cors_origin, 500, "Internal Server Error",
                           "Failed to load model with requested settings; previous model restored", "server_error");
            return;
        }
        srv->model_loaded = 0;
        srv_lock_release(&srv->infer_lock);
        srv_send_error(cli, cors_origin, 503, "Service Unavailable",
                       "Failed to load model and rollback could not restore previous model", "service_unavailable");
        return;
    }

    srv->model_loaded = 1;
    QmxModelInfo ni;
    qmx_get_model_info(&srv->model, &ni);
    if (new_backend == QMX_BACKEND_AUTO && ni.hidden_dim >= 256u) {
        QmxBackend tuned = qmx_autotune_backend(ni.hidden_dim, ni.intermediate_dim);
        if (tuned != ni.backend) {
            qmx_bind_backend_ops(&srv->model, tuned);
            qmx_get_model_info(&srv->model, &ni);
        }
    }
    int eff_th = (new_threads > 0) ? new_threads : qmx_recommend_threads(&srv->model);
    qmx_set_num_threads(&srv->model, eff_th);

    snprintf(srv->active_model_path, sizeof(srv->active_model_path), "%s", new_path);
    snprintf(srv->active_accel, sizeof(srv->active_accel), "%s", new_accel);
    snprintf(srv->active_accel_opts, sizeof(srv->active_accel_opts), "%s", new_accel_opts);
    new_lp.accel           = srv->active_accel[0] ? srv->active_accel : NULL;
    new_lp.accel_opts      = srv->active_accel_opts[0] ? srv->active_accel_opts : NULL;
    srv->cfg.load_params   = new_lp;
    srv->requested_backend = new_backend;
    srv->requested_threads = new_threads;
    srv->chat_tpl          = qmx_app_detect_chat_template_ex(&ni, srv->has_tok ? &srv->tok : NULL, srv->has_tok);
    srv_derive_model_id_str(new_path, (model_changed || !was_loaded) ? NULL : srv->cfg.model_alias, srv->model_id);
    int ncap = (ni.max_seq_len >= 16u) ? (int)ni.max_seq_len : 16;
    srv->kv_tokens = (int *)malloc((size_t)ncap * sizeof(int));
    srv->kv_cap    = srv->kv_tokens ? ncap : 0;
    srv->kv_len    = 0;
    srv->kv_cache_hits = 0u;
    srv->kv_cache_reused_tokens = 0u;

    srv_lock_release(&srv->infer_lock);
    handle_runtime_config(srv, cli, cors_origin, 0);
}

static void handle_models(QmxServer *srv, qmx_srv_sock_t cli, const char *cors_origin) {
    srv_lock_acquire(&srv->infer_lock);
    if (!srv->model_loaded) {
        srv_lock_release(&srv->infer_lock);
        srv_send_error(cli, cors_origin, 503, "Service Unavailable",
                       "No model currently loaded", "service_unavailable");
        return;
    }
    char model_id[128];
    snprintf(model_id, sizeof(model_id), "%s", srv->model_id);
    srv_lock_release(&srv->infer_lock);

    DynStr out;
    dyn_init(&out);
    if (dyn_append_str(&out, "{\"object\":\"list\",\"data\":[{\"id\":\"") == 0 &&
        dyn_append_json_escaped(&out, model_id, strlen(model_id)) == 0 &&
        dyn_append_str(&out, "\",\"object\":\"model\",\"created\":1700000000,\"owned_by\":\"qmx-runtime\"}]}") == 0) {
        srv_send_json(cli, cors_origin, 200, "OK", out.data, out.len);
    }
    dyn_free(&out);
}

static void handle_chat_completions(QmxServer *srv, qmx_srv_sock_t cli, const char *cors_origin,
                                    const char *body, size_t body_len) {
    if (!body || body_len == 0u) {
        srv_send_error(cli, cors_origin, 400, "Bad Request", "Empty JSON body", "invalid_request_error");
        return;
    }
    const char *end = body + body_len;
    const char *root = json_skip_ws(body, end);
    if (root >= end || *root != '{') {
        srv_send_error(cli, cors_origin, 400, "Bad Request", "Expected JSON object", "invalid_request_error");
        return;
    }

    QmxGenParams gp = srv->cfg.default_gen;
    int stream_mode   = 0;
    int json_mode     = 0;
    int schema_strict = 0;
    char *schema_buf  = NULL;

    const char *v_temp = json_find_key(root, end, "temperature");
    if (v_temp) {
        char *ep = NULL;
        double tv = strtod(v_temp, &ep);
        if (ep != v_temp && tv >= 0.0 && tv <= 10.0) gp.temp = (float)tv;
    }
    const char *v_topp = json_find_key(root, end, "top_p");
    if (v_topp) {
        char *ep = NULL;
        double pv = strtod(v_topp, &ep);
        if (ep != v_topp && pv > 0.0 && pv <= 1.0) gp.top_p = (float)pv;
    }
    const char *v_topk = json_find_key(root, end, "top_k");
    if (v_topk) {
        char *ep = NULL;
        long kv = strtol(v_topk, &ep, 10);
        if (ep != v_topk && kv >= 0 && kv <= 100000) gp.top_k = (int)kv;
    }
    const char *v_rep = json_find_key(root, end, "repeat_penalty");
    if (!v_rep) v_rep = json_find_key(root, end, "repetition_penalty");
    if (v_rep) {
        char *ep = NULL;
        double rv = strtod(v_rep, &ep);
        if (ep != v_rep && rv >= 0.5 && rv <= 5.0) gp.rep_penalty = (float)rv;
    }
    const char *v_max = json_find_key(root, end, "max_tokens");
    if (!v_max) v_max = json_find_key(root, end, "max_completion_tokens");
    if (v_max) {
        char *ep = NULL;
        long mv = strtol(v_max, &ep, 10);
        if (ep != v_max && mv >= 1 && mv <= 65536) gp.max_tokens = (int)mv;
    }
    int has_seed = 0;
    const char *v_seed = json_find_key(root, end, "seed");
    if (v_seed) {
        char *ep = NULL;
        unsigned long long sv = strtoull(v_seed, &ep, 10);
        if (ep != v_seed) {
            gp.seed = (uint32_t)sv;
            has_seed = 1;
        }
    }
    const char *v_stream = json_find_key(root, end, "stream");
    if (v_stream && strncmp(v_stream, "true", 4) == 0) {
        stream_mode = 1;
    }
    const char *v_rf = json_find_key(root, end, "response_format");
    if (v_rf && *v_rf == '{') {
        const char *rf_end = json_skip_value(v_rf, end);
        if (rf_end) {
            const char *rf_type = json_find_key(v_rf, rf_end, "type");
            if (rf_type && *rf_type == '"') {
                DynStr rft;
                dyn_init(&rft);
                if (json_decode_string(rf_type, rf_end, &rft) && rft.data) {
                    if (strcmp(rft.data, "json_object") == 0) {
                        json_mode = 1;
                    } else if (strcmp(rft.data, "json_schema") == 0) {
                        const char *js_obj = json_find_key(v_rf, rf_end, "json_schema");
                        const char *sch_p = NULL;
                        const char *sch_end = NULL;
                        if (js_obj && *js_obj == '{') {
                            const char *js_end = json_skip_value(js_obj, rf_end);
                            if (js_end) {
                                const char *st_p = json_find_key(js_obj, js_end, "strict");
                                if (st_p && strncmp(st_p, "true", 4) == 0) schema_strict = 1;
                                sch_p = json_find_key(js_obj, js_end, "schema");
                                if (sch_p && *sch_p == '{') sch_end = json_skip_value(sch_p, js_end);
                            }
                        } else {
                            sch_p = json_find_key(v_rf, rf_end, "schema");
                            if (sch_p && *sch_p == '{') sch_end = json_skip_value(sch_p, rf_end);
                        }
                        if (!sch_p || !sch_end || sch_end <= sch_p) {
                            dyn_free(&rft);
                            srv_send_error(cli, cors_origin, 400, "Bad Request", "Missing or invalid json_schema.schema object", "invalid_request_error");
                            return;
                        }
                        size_t slen = (size_t)(sch_end - sch_p);
                        schema_buf = (char *)malloc(slen + 1u);
                        if (!schema_buf) {
                            dyn_free(&rft);
                            srv_send_error(cli, cors_origin, 500, "Internal Server Error", "Out of memory", "server_error");
                            return;
                        }
                        memcpy(schema_buf, sch_p, slen);
                        schema_buf[slen] = '\0';
                        json_mode = 2;
                    }
                }
                dyn_free(&rft);
            }
        }
    }

    srv_lock_acquire(&srv->infer_lock);
    if (!srv->model_loaded) {
        srv_lock_release(&srv->infer_lock);
        free(schema_buf);
        srv_send_error(cli, cors_origin, 503, "Service Unavailable", "No model currently loaded", "service_unavailable");
        return;
    }

    DynStr prompt_str;
    dyn_init(&prompt_str);

    const char *v_msgs = json_find_key(root, end, "messages");
    if (v_msgs) {
        ChatMessage *msgs = NULL;
        size_t n_msgs = 0u;
        if (parse_messages_array(v_msgs, end, &msgs, &n_msgs) != 0 || n_msgs == 0u) {
            srv_lock_release(&srv->infer_lock);
            free_messages(msgs, n_msgs);
            dyn_free(&prompt_str);
            free(schema_buf);
            srv_send_error(cli, cors_origin, 400, "Bad Request", "Invalid or empty 'messages' array", "invalid_request_error");
            return;
        }
        int fmt_rc = format_chat_prompt(srv->chat_tpl, msgs, n_msgs, &prompt_str);
        free_messages(msgs, n_msgs);
        if (fmt_rc != 0) {
            srv_lock_release(&srv->infer_lock);
            dyn_free(&prompt_str);
            free(schema_buf);
            srv_send_error(cli, cors_origin, 500, "Internal Server Error", "Out of memory formatting prompt", "server_error");
            return;
        }
    } else {
        const char *v_prompt = json_find_key(root, end, "prompt");
        if (!v_prompt || *v_prompt != '"' ||
            !json_decode_string(v_prompt, end, &prompt_str) ||
            !prompt_str.data || prompt_str.len == 0u) {
            srv_lock_release(&srv->infer_lock);
            dyn_free(&prompt_str);
            free(schema_buf);
            srv_send_error(cli, cors_origin, 400, "Bad Request", "Missing 'messages' or 'prompt'", "invalid_request_error");
            return;
        }
    }

    QmxModelInfo info;
    qmx_get_model_info(&srv->model, &info);
    int max_ctx = (int)info.max_seq_len;
    if (max_ctx < 16) max_ctx = 16;

    int tok_cap = (int)prompt_str.len + 16;
    if (tok_cap < 64) tok_cap = 64;
    int *prompt_tokens = (int *)malloc((size_t)tok_cap * sizeof(int));
    if (!prompt_tokens) {
        srv_lock_release(&srv->infer_lock);
        dyn_free(&prompt_str);
        free(schema_buf);
        srv_send_error(cli, cors_origin, 500, "Internal Server Error", "Out of memory", "server_error");
        return;
    }

    int n_prompt = 0;
    if (srv->has_tok) {
        int add_bos = (srv->tok.header.bos_id >= 0 && srv->chat_tpl != QMX_CHAT_CHATML) ? 1 : 0;
        qmx_tokenizer_encode(&srv->tok, prompt_str.data, prompt_tokens, &n_prompt, tok_cap, add_bos);
    } else {
        int lim = ((int)prompt_str.len < tok_cap) ? (int)prompt_str.len : tok_cap;
        for (int i = 0; i < lim; i++) prompt_tokens[i] = (unsigned char)prompt_str.data[i];
        n_prompt = lim;
    }
    dyn_free(&prompt_str);

    if (n_prompt <= 0) {
        prompt_tokens[0] = (srv->has_tok && srv->tok.header.bos_id >= 0) ? srv->tok.header.bos_id : 1;
        n_prompt = 1;
    }

    /* Оставляем место под генерацию внутри max_seq_len */
    int max_prompt_allow = max_ctx - 8;
    if (max_prompt_allow < 1) max_prompt_allow = 1;
    if (n_prompt > max_prompt_allow) {
        int keep_bos = (srv->has_tok && srv->tok.header.bos_id >= 0 &&
                        prompt_tokens[0] == srv->tok.header.bos_id) ? 1 : 0;
        int tail_len = max_prompt_allow - keep_bos;
        memmove(prompt_tokens + keep_bos,
                prompt_tokens + (n_prompt - tail_len),
                (size_t)tail_len * sizeof(int));
        n_prompt = keep_bos + tail_len;
    }

    int avail_gen = max_ctx - n_prompt;
    if (avail_gen < 1) avail_gen = 1;
    if (gp.max_tokens <= 0 || gp.max_tokens > avail_gen) {
        gp.max_tokens = avail_gen;
    }

    long created_ts = (long)time(NULL);
    char req_id[64];
    snprintf(req_id, sizeof(req_id), "chatcmpl-qmx-%llu",
             (unsigned long long)(srv->completions_total + 1u));

    srv->completions_total++;
    if (!has_seed && gp.temp > 0.0f) {
        uint32_t mix = (uint32_t)time(NULL) ^ (uint32_t)(srv->completions_total * 2654435761u);
        gp.seed = mix ? mix : 1u;
    }

    int registered_jg = 0;
    if (json_mode && srv->has_tok) {
        qmx_plugin_json_grammar_init(&srv->tok);
        if (json_mode == 2 && schema_buf) {
            if (qmx_plugin_json_grammar_set_schema_ex(schema_buf, schema_strict) != 0) {
                srv_lock_release(&srv->infer_lock);
                free(schema_buf);
                free(prompt_tokens);
                srv_send_error(cli, cors_origin, 400, "Bad Request", "Unsupported or malformed json_schema", "invalid_request_error");
                return;
            }
        } else {
            qmx_plugin_json_grammar_set_root_mode(QMX_JSON_ROOT_OBJECT);
        }
        if (qmx_plugin_register(qmx_plugin_json_grammar_desc()) == 0) {
            registered_jg = 1;
        }
    }

    int common = 0;
    if (srv->kv_tokens && srv->kv_len > 0 && n_prompt + 16 < max_ctx) {
        int lim = (srv->kv_len < n_prompt) ? srv->kv_len : n_prompt;
        while (common < lim && srv->kv_tokens[common] == prompt_tokens[common]) {
            common++;
        }
        if (common >= n_prompt) {
            common = n_prompt - 1;
        }
    }
    if (common > 0) {
        srv->kv_cache_hits++;
        srv->kv_cache_reused_tokens += (uint64_t)common;
    }
    srv->kv_len = common;
    (void)qmx_accel_kv_truncate(&srv->model, common);

    QmxGenState gen;
    qmx_gen_init(&gen, &srv->model, srv->has_tok ? &srv->tok : NULL, &gp);
    if (common > 0) {
        gen.pos = common;
        int rstart = (common > QMX_GEN_RECENT_CAP) ? (common - QMX_GEN_RECENT_CAP) : 0;
        for (int ri = rstart; ri < common; ri++) {
            qmx_push_recent_token(gen.recent_tokens, &gen.recent_cnt, QMX_GEN_RECENT_CAP, prompt_tokens[ri]);
        }
        gen.prev_token = prompt_tokens[common - 1];
    }
    qmx_gen_begin(&gen, prompt_tokens + common, n_prompt - common, &gp);

    Utf8Chunker u8;
    utf8_chunker_init(&u8);

    const char *finish_reason = "stop";
    int completion_tokens = 0;
    int any_shift = 0;
    float t0 = qmx_app_time_ms();

    if (stream_mode) {
        char sse_hdr[768];
        int hlen;
        if (cors_origin && cors_origin[0] != '\0') {
            hlen = snprintf(sse_hdr, sizeof(sse_hdr),
                            "HTTP/1.1 200 OK\r\n"
                            "Content-Type: text/event-stream; charset=utf-8\r\n"
                            "Cache-Control: no-cache\r\n"
                            "Access-Control-Allow-Origin: %s\r\n"
                            "Vary: Origin\r\n"
                            "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
                            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                            "Connection: close\r\n\r\n",
                            cors_origin);
        } else {
            hlen = snprintf(sse_hdr, sizeof(sse_hdr),
                            "HTTP/1.1 200 OK\r\n"
                            "Content-Type: text/event-stream; charset=utf-8\r\n"
                            "Cache-Control: no-cache\r\n"
                            "Connection: close\r\n\r\n");
        }
        int net_ok = (hlen > 0 && (size_t)hlen < sizeof(sse_hdr) &&
                      srv_send_all(cli, sse_hdr, (size_t)hlen) == 0);
        if (net_ok) {
            net_ok = (srv_send_sse_chunk(cli, req_id, created_ts, srv->model_id, 1, NULL, NULL) == 0);
        }

        QmxStepStatus st;
        QmxStepResult res;
        DynStr delta_buf;
        dyn_init(&delta_buf);

        while (net_ok) {
            int ptok = gen.pending_token;
            int pos_before = gen.pos;
            st = qmx_step(&gen, &res);
            if (res.kv_shifted) {
                any_shift = 1;
                srv->kv_len = 0;
            } else if (!any_shift && srv->kv_tokens) {
                if (st == QMX_STEP_PREFILL) {
                    for (int k = pos_before; k < gen.pos && k < srv->kv_cap; k++) {
                        srv->kv_tokens[k] = prompt_tokens[k];
                    }
                    if (gen.pos <= srv->kv_cap) srv->kv_len = gen.pos;
                } else if (ptok >= 0 && gen.pos == pos_before + 1 && pos_before < srv->kv_cap) {
                    srv->kv_tokens[pos_before] = ptok;
                    srv->kv_len = gen.pos;
                }
            }
            if (st <= 0) { if (st == QMX_STEP_ERROR) srv->kv_len = 0; break; }
            if (st == QMX_STEP_TOKEN) {
                completion_tokens++;
                delta_buf.len = 0u;
                if (delta_buf.data) delta_buf.data[0] = '\0';
                if (res.piece) {
                    (void)utf8_chunker_push(&u8, res.piece, &delta_buf);
                }
                if (delta_buf.data && delta_buf.len > 0u) {
                    if (srv_send_sse_chunk(cli, req_id, created_ts, srv->model_id, 0, delta_buf.data, NULL) != 0) {
                        net_ok = 0;
                        break;
                    }
                }
            } else if (st == QMX_STEP_EOS || st == QMX_STEP_STOP) {
                break;
            }
        }
        if (net_ok && !any_shift && srv->kv_tokens &&
            gen.pending_token >= 0 && gen.pos < max_ctx && gen.pos < srv->kv_cap) {
            int ftok = gen.pending_token;
            int pos_before = gen.pos;
            (void)qmx_gen_flush(&gen);
            if (gen.pos == pos_before + 1) {
                srv->kv_tokens[pos_before] = ftok;
                srv->kv_len = gen.pos;
            } else {
                srv->kv_len = 0;
            }
        }
        if (completion_tokens >= gp.max_tokens) finish_reason = "length";

        if (net_ok) {
            delta_buf.len = 0u;
            if (delta_buf.data) delta_buf.data[0] = '\0';
            (void)utf8_chunker_flush(&u8, &delta_buf);
            if (delta_buf.data && delta_buf.len > 0u) {
                (void)srv_send_sse_chunk(cli, req_id, created_ts, srv->model_id, 0, delta_buf.data, NULL);
            }
            (void)srv_send_sse_chunk(cli, req_id, created_ts, srv->model_id, 0, NULL, finish_reason);
            (void)srv_send_all(cli, "data: [DONE]\n\n", 14u);
        }
        dyn_free(&delta_buf);
    } else {
        DynStr full_text;
        dyn_init(&full_text);
        (void)dyn_append_str(&full_text, "");

        QmxStepStatus st;
        QmxStepResult res;
        for (;;) {
            int ptok = gen.pending_token;
            int pos_before = gen.pos;
            st = qmx_step(&gen, &res);
            if (res.kv_shifted) {
                any_shift = 1;
                srv->kv_len = 0;
            } else if (!any_shift && srv->kv_tokens) {
                if (st == QMX_STEP_PREFILL) {
                    for (int k = pos_before; k < gen.pos && k < srv->kv_cap; k++) {
                        srv->kv_tokens[k] = prompt_tokens[k];
                    }
                    if (gen.pos <= srv->kv_cap) srv->kv_len = gen.pos;
                } else if (ptok >= 0 && gen.pos == pos_before + 1 && pos_before < srv->kv_cap) {
                    srv->kv_tokens[pos_before] = ptok;
                    srv->kv_len = gen.pos;
                }
            }
            if (st <= 0) { if (st == QMX_STEP_ERROR) srv->kv_len = 0; break; }
            if (st == QMX_STEP_TOKEN) {
                completion_tokens++;
                if (res.piece) {
                    (void)utf8_chunker_push(&u8, res.piece, &full_text);
                }
            } else if (st == QMX_STEP_EOS || st == QMX_STEP_STOP) {
                break;
            }
        }
        if (!any_shift && srv->kv_tokens &&
            gen.pending_token >= 0 && gen.pos < max_ctx && gen.pos < srv->kv_cap) {
            int ftok = gen.pending_token;
            int pos_before = gen.pos;
            (void)qmx_gen_flush(&gen);
            if (gen.pos == pos_before + 1) {
                srv->kv_tokens[pos_before] = ftok;
                srv->kv_len = gen.pos;
            } else {
                srv->kv_len = 0;
            }
        }
        (void)utf8_chunker_flush(&u8, &full_text);
        if (completion_tokens >= gp.max_tokens) finish_reason = "length";

        float elapsed_ms = qmx_app_time_ms() - t0;

        DynStr resp;
        dyn_init(&resp);
        char head[384];
        int h = snprintf(head, sizeof(head),
                         "{\"id\":\"%s\",\"object\":\"chat.completion\","
                         "\"created\":%ld,\"model\":\"",
                         req_id, created_ts);
        if (h > 0 &&
            dyn_append_mem(&resp, head, (size_t)h) == 0 &&
            dyn_append_json_escaped(&resp, srv->model_id, strlen(srv->model_id)) == 0 &&
            dyn_append_str(&resp, "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"") == 0 &&
            dyn_append_json_escaped(&resp, full_text.data ? full_text.data : "", full_text.len) == 0) {
            char tail[384];
            int t = snprintf(tail, sizeof(tail),
                             "\"},\"finish_reason\":\"%s\"}],"
                             "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d,"
                             "\"prompt_tokens_details\":{\"cached_tokens\":%d}},"
                             "\"timings\":{\"cached_tokens\":%d,\"evaluated_prompt_tokens\":%d,\"elapsed_ms\":%.2f}}",
                             finish_reason,
                             n_prompt, completion_tokens, n_prompt + completion_tokens,
                             common,
                             common, n_prompt - common,
                             (double)elapsed_ms);
            if (t > 0 && dyn_append_mem(&resp, tail, (size_t)t) == 0) {
                srv_send_json(cli, cors_origin, 200, "OK", resp.data, resp.len);
            }
        }
        dyn_free(&resp);
        dyn_free(&full_text);
    }

    if (registered_jg) {
        (void)qmx_plugin_unregister("json_grammar");
    }
    srv_lock_release(&srv->infer_lock);
    free(schema_buf);
    free(prompt_tokens);
}

static void srv_handle_client(QmxServer *srv, qmx_srv_sock_t cli) {
    srv_configure_client(cli);
    srv->requests_total++;

    char hdr_buf[QMX_SRV_MAX_HEADER_BYTES];
    size_t used = 0u;
    size_t scan_from = 0u;
    size_t hdr_end = 0u;

    while (used + 1u < sizeof(hdr_buf)) {
#if defined(_WIN32)
        int n = recv(cli, hdr_buf + used, (int)(sizeof(hdr_buf) - 1u - used), 0);
        if (n <= 0) return;
#else
        ssize_t n = recv(cli, hdr_buf + used, sizeof(hdr_buf) - 1u - used, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return;
        }
        if (n == 0) return;
#endif
        used += (size_t)n;
        hdr_buf[used] = '\0';

        for (size_t i = scan_from; i + 3u < used; i++) {
            if (hdr_buf[i] == '\r' && hdr_buf[i + 1u] == '\n' &&
                hdr_buf[i + 2u] == '\r' && hdr_buf[i + 3u] == '\n') {
                hdr_end = i + 4u;
                break;
            }
        }
        if (hdr_end > 0u) break;
        scan_from = (used > 3u) ? (used - 3u) : 0u;
    }

    if (hdr_end == 0u) {
        srv_send_error(cli, NULL, 431, "Request Header Fields Too Large", "Headers too large", "invalid_request_error");
        return;
    }

    char *line_end = strstr(hdr_buf, "\r\n");
    if (!line_end) {
        srv_send_error(cli, NULL, 400, "Bad Request", "Malformed HTTP request line", "invalid_request_error");
        return;
    }
    *line_end = '\0';

    char *sp1 = strchr(hdr_buf, ' ');
    if (!sp1) {
        srv_send_error(cli, NULL, 400, "Bad Request", "Malformed HTTP method", "invalid_request_error");
        return;
    }
    *sp1 = '\0';
    const char *method = hdr_buf;

    char *uri_start = sp1 + 1;
    while (*uri_start == ' ') uri_start++;
    char *sp2 = strchr(uri_start, ' ');
    if (!sp2) {
        srv_send_error(cli, NULL, 400, "Bad Request", "Malformed HTTP target", "invalid_request_error");
        return;
    }
    *sp2 = '\0';
    char *qmark = strchr(uri_start, '?');
    const char *query = NULL;
    if (qmark) {
        *qmark = '\0';
        query = qmark + 1;
    }
    const char *path = uri_start;

    size_t content_length = 0u;
    int has_content_length = 0;
    int is_chunked = 0;
    int body_too_large = 0;
    int accept_sse = 0;
    char req_origin[256];
    req_origin[0] = '\0';

    char *cur = line_end + 2;
    while (cur < hdr_buf + hdr_end) {
        char *next = strstr(cur, "\r\n");
        if (!next || next == cur) break;
        *next = '\0';
        char *colon = strchr(cur, ':');
        if (colon) {
            *colon = '\0';
            const char *val = colon + 1;
            while (*val == ' ' || *val == '\t') val++;
            if (srv_ascii_strncasecmp(cur, "Content-Length", 15u) == 0) {
                char *ep = NULL;
                unsigned long long cl = strtoull(val, &ep, 10);
                if (ep != val) {
                    has_content_length = 1;
                    if (cl > (unsigned long long)srv->cfg.max_body_bytes) {
                        body_too_large = 1;
                    } else {
                        content_length = (size_t)cl;
                    }
                }
            } else if (srv_ascii_strncasecmp(cur, "Transfer-Encoding", 18u) == 0) {
                if (srv_ascii_strncasecmp(val, "chunked", 7u) == 0) {
                    is_chunked = 1;
                }
            } else if (srv_ascii_strncasecmp(cur, "Origin", 7u) == 0) {
                size_t olen = strlen(val);
                while (olen > 0u && (val[olen - 1u] == ' ' || val[olen - 1u] == '\t')) olen--;
                if (olen > 0u && olen < sizeof(req_origin)) {
                    memcpy(req_origin, val, olen);
                    req_origin[olen] = '\0';
                }
            } else if (srv_ascii_strncasecmp(cur, "Accept", 7u) == 0) {
                if (srv_ascii_contains_ci(val, "text/event-stream")) {
                    accept_sse = 1;
                }
            }
        }
        cur = next + 2;
    }

    const char *cors_origin = srv_select_cors_origin(srv, req_origin);

    if (body_too_large) {
        srv_send_error(cli, cors_origin, 413, "Payload Too Large", "Request body exceeds max_body_bytes", "invalid_request_error");
        return;
    }
    if (is_chunked) {
        srv_send_error(cli, cors_origin, 501, "Not Implemented", "Chunked request encoding not supported", "invalid_request_error");
        return;
    }

    char *body = NULL;
    if (has_content_length && content_length > 0u) {
        body = (char *)malloc(content_length + 1u);
        if (!body) {
            srv_send_error(cli, cors_origin, 500, "Internal Server Error", "Out of memory", "server_error");
            return;
        }
        size_t extra = used - hdr_end;
        if (extra > content_length) extra = content_length;
        if (extra > 0u) memcpy(body, hdr_buf + hdr_end, extra);
        if (extra < content_length) {
            if (srv_recv_exact(cli, body + extra, content_length - extra) != 0) {
                free(body);
                return;
            }
        }
        body[content_length] = '\0';
    }

    if (strcmp(method, "OPTIONS") == 0) {
        srv_send_json(cli, cors_origin, 204, "No Content", "", 0u);
    } else if (strcmp(method, "GET") == 0 && (strcmp(path, "/") == 0 || strcmp(path, "/index.html") == 0)) {
        srv_send_html(cli, (const char *)g_qmx_webui_html, sizeof(g_qmx_webui_html) - 1u);
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/health") == 0) {
        handle_health(srv, cli, cors_origin);
    } else if (strcmp(method, "GET") == 0 &&
               (strcmp(path, "/v1/runtime/config") == 0 || strcmp(path, "/api/config") == 0)) {
        handle_runtime_config(srv, cli, cors_origin, srv_query_has_refresh(query));
    } else if (strcmp(method, "POST") == 0 &&
               (strcmp(path, "/v1/runtime/reload") == 0 || strcmp(path, "/api/reload") == 0)) {
        handle_runtime_reload(srv, cli, cors_origin, body, content_length);
    } else if (strcmp(method, "POST") == 0 &&
               (strcmp(path, "/v1/diagnostics") == 0 || strcmp(path, "/api/diag") == 0)) {
        int diag_sse = (srv_query_has_stream(query) || accept_sse) ? 1 : 0;
        handle_diagnostics(srv, cli, cors_origin, diag_sse);
    } else if (strcmp(method, "GET") == 0 &&
               (strcmp(path, "/v1/models") == 0 || strcmp(path, "/models") == 0)) {
        handle_models(srv, cli, cors_origin);
    } else if (strcmp(method, "POST") == 0 &&
               (strcmp(path, "/v1/chat/completions") == 0 || strcmp(path, "/chat/completions") == 0)) {
        handle_chat_completions(srv, cli, cors_origin, body, content_length);
    } else {
        srv_send_error(cli, cors_origin, 404, "Not Found", "Unknown endpoint", "invalid_request_error");
    }

    free(body);
}

static void derive_model_id(const char *uri, const char *alias, char out[128]) {
    if (alias && alias[0] != '\0') {
        snprintf(out, 128u, "%s", alias);
        return;
    }
    if (!uri || uri[0] == '\0') {
        strcpy(out, "qmx-model");
        return;
    }
    const char *base = uri;
    const char *s1 = strrchr(uri, '/');
    const char *s2 = strrchr(uri, '\\');
    if (s1 && s1 + 1 > base) base = s1 + 1;
    if (s2 && s2 + 1 > base) base = s2 + 1;
    snprintf(out, 128u, "%s", base[0] ? base : "qmx-model");
}

QmxServerConfig qmx_server_config_default(void) {
    QmxServerConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.host           = "127.0.0.1";
    cfg.port           = 8080u;
    cfg.load_params    = qmx_load_params_default();
    cfg.default_gen    = qmx_gen_params_default();
    cfg.max_body_bytes = QMX_SRV_DEFAULT_MAX_BODY;
    return cfg;
}

int qmx_server_init(QmxServer *srv, const QmxServerConfig *cfg) {
    if (!srv || !cfg || !cfg->model_uri) return -1;
    memset(srv, 0, sizeof(*srv));
    srv->cfg = *cfg;
    if (!srv->cfg.host || srv->cfg.host[0] == '\0') srv->cfg.host = "127.0.0.1";
    if (srv->cfg.max_body_bytes == 0u) srv->cfg.max_body_bytes = QMX_SRV_DEFAULT_MAX_BODY;
    srv->listen_fd = (intptr_t)QMX_SRV_INVALID_SOCK;
#if !defined(_WIN32) && !defined(__DJGPP__)
    srv->wake_pipe[0] = -1;
    srv->wake_pipe[1] = -1;
#endif
    if (cfg->exe_path && cfg->exe_path[0] != '\0') {
        snprintf(srv->exe_path, sizeof(srv->exe_path), "%s", cfg->exe_path);
        srv->cfg.exe_path = srv->exe_path;
    } else {
        srv->exe_path[0] = '\0';
        srv->cfg.exe_path = NULL;
    }
    if (cfg->cors_origin && cfg->cors_origin[0] != '\0') {
        snprintf(srv->cors_origin, sizeof(srv->cors_origin), "%s", cfg->cors_origin);
        srv->cfg.cors_origin = srv->cors_origin;
    } else {
        srv->cors_origin[0] = '\0';
        srv->cfg.cors_origin = NULL;
    }
    if (srv->cfg.load_params.accel && srv->cfg.load_params.accel[0] != '\0') {
        snprintf(srv->active_accel, sizeof(srv->active_accel), "%s", srv->cfg.load_params.accel);
        srv->cfg.load_params.accel = srv->active_accel;
    } else {
        srv->active_accel[0] = '\0';
        srv->cfg.load_params.accel = NULL;
    }
    if (srv->cfg.load_params.accel_opts && srv->cfg.load_params.accel_opts[0] != '\0') {
        snprintf(srv->active_accel_opts, sizeof(srv->active_accel_opts), "%s", srv->cfg.load_params.accel_opts);
        srv->cfg.load_params.accel_opts = srv->active_accel_opts;
    } else {
        srv->active_accel_opts[0] = '\0';
        srv->cfg.load_params.accel_opts = NULL;
    }

    if (srv_net_init() != 0) return -1;

    /* Регистрируем встроенный HTTP Range ридер, чтобы -m http://... работал из коробки */
    if (!qmx_plugin_find("http_reader")) {
        (void)qmx_plugin_register(qmx_plugin_http_reader_desc());
    }
#if defined(QMX_ENABLE_DYNAMIC_PLUGINS)
    if (srv->cfg.plugin_dir && srv->cfg.plugin_dir[0] != '\0') {
        (void)qmx_plugin_load_dir(srv->cfg.plugin_dir);
    }
#endif

    if (strstr(srv->cfg.model_uri, "://") != NULL) {
        if (qmx_app_load_uri_model_ex(srv->cfg.model_uri, &srv->cfg.load_params, srv->cfg.verify_crc,
                                      &srv->model, &srv->tok, &srv->has_tok) != 0) {
            fprintf(stderr, "[QMX-Server] failed to load URI model '%s'\n", srv->cfg.model_uri);
            return -1;
        }
    } else {
        if (srv->cfg.verify_crc) {
            uint32_t stored_crc = 0u, calc_crc = 0u;
            int crc_rc = qmx_verify_crc_file(srv->cfg.model_uri, 0u, 0u, &stored_crc, &calc_crc);
            if (crc_rc < 0) {
                fprintf(stderr, "[QMX-Server] CRC32 mismatch for '%s' (stored=0x%08X, calc=0x%08X)\n",
                        srv->cfg.model_uri, stored_crc, calc_crc);
                return -1;
            }
        }
        if (qmx_load_ex(&srv->model, srv->cfg.model_uri, 0u, 0u, &srv->cfg.load_params) != 0) {
            fprintf(stderr, "[QMX-Server] failed to load local model '%s'\n", srv->cfg.model_uri);
            return -1;
        }
        QmxModelInfo info;
        qmx_get_model_info(&srv->model, &info);
        qmx_app_reload_tokenizer(&info, srv->cfg.model_uri, 0u, NULL, &srv->tok, &srv->has_tok);
    }

    srv->model_loaded = 1;
    { QmxModelInfo mi; qmx_get_model_info(&srv->model, &mi);
      srv->chat_tpl = qmx_app_detect_chat_template_ex(&mi, srv->has_tok ? &srv->tok : NULL, srv->has_tok); }
    derive_model_id(srv->cfg.model_uri, srv->cfg.model_alias, srv->model_id);
    snprintf(srv->active_model_path, sizeof(srv->active_model_path), "%s", srv->cfg.model_uri);
    srv->requested_backend = srv->cfg.load_params.backend;
    srv->requested_threads = 0;
    if (strstr(srv->cfg.model_uri, "://") == NULL) {
        const char *s1 = strrchr(srv->cfg.model_uri, '/');
        const char *s2 = strrchr(srv->cfg.model_uri, '\\');
        const char *sep = (s1 && (!s2 || s1 > s2)) ? s1 : s2;
        if (sep && sep > srv->cfg.model_uri) {
            size_t dlen = (size_t)(sep - srv->cfg.model_uri);
            if (dlen >= sizeof(srv->model_dir)) dlen = sizeof(srv->model_dir) - 1u;
            memcpy(srv->model_dir, srv->cfg.model_uri, dlen);
            srv->model_dir[dlen] = '\0';
        } else {
            strcpy(srv->model_dir, ".");
        }
    } else {
        strcpy(srv->model_dir, ".");
    }

    {
        QmxModelInfo info;
        qmx_get_model_info(&srv->model, &info);
        int cap = (info.max_seq_len >= 16u) ? (int)info.max_seq_len : 16;
        srv->kv_tokens = (int *)malloc((size_t)cap * sizeof(int));
        srv->kv_cap    = srv->kv_tokens ? cap : 0;
    }

    if (srv_lock_init(&srv->infer_lock) != 0) {
        qmx_server_free(srv);
        return -1;
    }
    srv->lock_inited = 1;

#if !defined(_WIN32) && !defined(__DJGPP__)
    if (pipe(srv->wake_pipe) != 0) {
        srv->wake_pipe[0] = -1;
        srv->wake_pipe[1] = -1;
        qmx_server_free(srv);
        return -1;
    }
    for (int pi = 0; pi < 2; pi++) {
        int fl = fcntl(srv->wake_pipe[pi], F_GETFL, 0);
        if (fl >= 0) (void)fcntl(srv->wake_pipe[pi], F_SETFL, fl | O_NONBLOCK);
        int fdfl = fcntl(srv->wake_pipe[pi], F_GETFD, 0);
        if (fdfl >= 0) (void)fcntl(srv->wake_pipe[pi], F_SETFD, fdfl | FD_CLOEXEC);
    }
#endif

    qmx_srv_sock_t lfd = QMX_SRV_INVALID_SOCK;
    struct sockaddr_in direct_addr;
    memset(&direct_addr, 0, sizeof(direct_addr));
    direct_addr.sin_family = AF_INET;
    direct_addr.sin_port   = htons(srv->cfg.port);

    int have_direct = 0;
    if (strcmp(srv->cfg.host, "localhost") == 0) {
        direct_addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        have_direct = 1;
    } else if (inet_pton(AF_INET, srv->cfg.host, &direct_addr.sin_addr) == 1) {
        have_direct = 1;
    }

    if (have_direct) {
        lfd = socket(AF_INET, SOCK_STREAM, 0);
        if (lfd != QMX_SRV_INVALID_SOCK) {
            int one = 1;
            (void)setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, (const char *)&one, (socklen_t)sizeof(one));
            if (bind(lfd, (struct sockaddr *)&direct_addr, (socklen_t)sizeof(direct_addr)) == 0 && listen(lfd, 16) == 0) {
                struct sockaddr_in bound;
                socklen_t blen = (socklen_t)sizeof(bound);
                if (getsockname(lfd, (struct sockaddr *)&bound, &blen) == 0) {
                    srv->bound_port = ntohs(bound.sin_port);
                } else {
                    srv->bound_port = srv->cfg.port;
                }
            } else {
                qmx_srv_close_sock(lfd);
                lfd = QMX_SRV_INVALID_SOCK;
            }
        }
    } else {
        char port_str[16];
        snprintf(port_str, sizeof(port_str), "%u", (unsigned)srv->cfg.port);

        struct addrinfo hints;
        memset(&hints, 0, sizeof(hints));
        hints.ai_family   = AF_INET;
        hints.ai_socktype = SOCK_STREAM;
        hints.ai_protocol = IPPROTO_TCP;
        hints.ai_flags    = AI_NUMERICSERV;

        struct addrinfo *res = NULL;
        if (getaddrinfo(srv->cfg.host, port_str, &hints, &res) == 0 && res) {
            for (struct addrinfo *ai = res; ai != NULL; ai = ai->ai_next) {
                lfd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
                if (lfd == QMX_SRV_INVALID_SOCK) continue;
                int one = 1;
                (void)setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, (const char *)&one, (socklen_t)sizeof(one));
                if (bind(lfd, ai->ai_addr, (socklen_t)ai->ai_addrlen) == 0 && listen(lfd, 16) == 0) {
                    struct sockaddr_in bound;
                    socklen_t blen = (socklen_t)sizeof(bound);
                    if (getsockname(lfd, (struct sockaddr *)&bound, &blen) == 0) {
                        srv->bound_port = ntohs(bound.sin_port);
                    } else {
                        srv->bound_port = srv->cfg.port;
                    }
                    break;
                }
                qmx_srv_close_sock(lfd);
                lfd = QMX_SRV_INVALID_SOCK;
            }
            freeaddrinfo(res);
        }
    }
    if (lfd == QMX_SRV_INVALID_SOCK) {
        fprintf(stderr, "[QMX-Server] failed to bind/listen on %s:%u\n", srv->cfg.host, (unsigned)srv->cfg.port);
    }

    if (lfd == QMX_SRV_INVALID_SOCK) {
        qmx_server_free(srv);
        return -1;
    }
    srv->listen_fd = (intptr_t)lfd;
    return 0;
}

int qmx_server_serve(QmxServer *srv) {
    if (!srv || (qmx_srv_sock_t)srv->listen_fd == QMX_SRV_INVALID_SOCK) return -1;
    qmx_srv_sock_t lfd = (qmx_srv_sock_t)srv->listen_fd;

    while (!srv->stop_flag) {
#if !defined(_WIN32) && !defined(__DJGPP__)
        struct pollfd pfds[2];
        nfds_t nfds = 1;
        pfds[0].fd      = lfd;
        pfds[0].events  = POLLIN;
        pfds[0].revents = 0;
        if (srv->wake_pipe[0] >= 0) {
            pfds[1].fd      = srv->wake_pipe[0];
            pfds[1].events  = POLLIN;
            pfds[1].revents = 0;
            nfds = 2;
        }
        int prc = poll(pfds, nfds, -1);
        if (prc < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (srv->stop_flag) break;
        if (nfds == 2 && (pfds[1].revents & (POLLIN | POLLHUP | POLLERR))) {
            char drain[16];
            while (read(srv->wake_pipe[0], drain, sizeof(drain)) > 0) {}
            if (srv->stop_flag) break;
        }
        if (!(pfds[0].revents & POLLIN)) {
            if (pfds[0].revents & (POLLERR | POLLNVAL | POLLHUP)) break;
            continue;
        }
#elif defined(_WIN32)
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(lfd, &rfds);
        struct timeval tv;
        tv.tv_sec  = 0;
        tv.tv_usec = 50000; /* 50 ms wake latency without self-connect */
        int src = select(0, &rfds, NULL, NULL, &tv);
        if (src == SOCKET_ERROR) break;
        if (srv->stop_flag) break;
        if (src == 0 || !FD_ISSET(lfd, &rfds)) continue;
#endif
        struct sockaddr_in cli_addr;
        socklen_t cli_len = (socklen_t)sizeof(cli_addr);
        qmx_srv_sock_t cli = accept(lfd, (struct sockaddr *)&cli_addr, &cli_len);
        if (cli == QMX_SRV_INVALID_SOCK) {
            if (srv->stop_flag) break;
#if !defined(_WIN32)
            if (errno == EINTR) continue;
#endif
            break;
        }
        if (srv->stop_flag) {
            qmx_srv_close_sock(cli);
            break;
        }
        srv_handle_client(srv, cli);
        qmx_srv_close_sock(cli);
    }
    return 0;
}

void qmx_server_stop(QmxServer *srv) {
    if (!srv) return;
    srv->stop_flag = 1;
#if !defined(_WIN32) && !defined(__DJGPP__)
    int saved_errno = errno;
    int wfd = srv->wake_pipe[1];
    if (wfd >= 0) {
        char b = 'x';
        ssize_t r = write(wfd, &b, 1u);
        (void)r;
    }
    errno = saved_errno;
#endif
}

void qmx_server_free(QmxServer *srv) {
    if (!srv) return;
#if !defined(_WIN32) && !defined(__DJGPP__)
    if (srv->wake_pipe[1] >= 0) {
        int fd = srv->wake_pipe[1];
        srv->wake_pipe[1] = -1;
        close(fd);
    }
    if (srv->wake_pipe[0] >= 0) {
        int fd = srv->wake_pipe[0];
        srv->wake_pipe[0] = -1;
        close(fd);
    }
#endif
    if ((qmx_srv_sock_t)srv->listen_fd != QMX_SRV_INVALID_SOCK) {
        qmx_srv_close_sock((qmx_srv_sock_t)srv->listen_fd);
        srv->listen_fd = (intptr_t)QMX_SRV_INVALID_SOCK;
    }
    if (srv->lock_inited) {
        srv_lock_destroy(&srv->infer_lock);
        srv->lock_inited = 0;
    }
    free(srv->kv_tokens);
    srv->kv_tokens = NULL;
    srv->kv_len    = 0;
    srv->kv_cap    = 0;
    if (srv->has_tok) {
        qmx_tokenizer_free(&srv->tok);
        srv->has_tok = 0;
    }
    if (srv->model_loaded) {
        qmx_free(&srv->model);
        srv->model_loaded = 0;
    }
}
