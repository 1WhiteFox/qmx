/*
 * Copyright 2026 1WhiteFox
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE
#endif
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200112L
#endif
#ifndef _XOPEN_SOURCE
#define _XOPEN_SOURCE 600
#endif
#if defined(_WIN32) && !defined(__USE_MINGW_ANSI_STDIO)
#define __USE_MINGW_ANSI_STDIO 0
#endif

#include "qmx_app_common.h"
#include "qmx_session.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(_WIN32)
#include <windows.h>
#else
#include <unistd.h>
#if !defined(__DJGPP__)
#include <sys/time.h>
#endif
#endif

#if defined(_WIN32) && defined(__i386__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((used, noinline)) void __qmx_i586_trampoline_cave(void) {
    __asm__ volatile (".fill 560, 1, 0x90\n\t");
}
#endif

#if defined(_WIN32) && !defined(QMX_WIN98_COMPAT)
void qmx_app_init_utf8_args(int *argc_io, char ***argv_io) {
    SetConsoleOutputCP(65001u);
    SetConsoleCP(65001u);
    if (!argc_io || !argv_io) return;
    LPCWSTR wcmd = GetCommandLineW();
    if (!wcmd || wcmd[0] == L'\0') return;
    int need = WideCharToMultiByte(CP_UTF8, 0, wcmd, -1, NULL, 0, NULL, NULL);
    if (need <= 1) return;
    char *u8 = (char *)malloc((size_t)need);
    if (!u8) return;
    if (WideCharToMultiByte(CP_UTF8, 0, wcmd, -1, u8, need, NULL, NULL) <= 0) {
        free(u8);
        return;
    }

    int cap = 16;
    int cnt = 0;
    char **out_argv = (char **)malloc((size_t)cap * sizeof(char *));
    char *dst_buf = (char *)malloc((size_t)need + 1u);
    if (!out_argv || !dst_buf) {
        free(out_argv);
        free(dst_buf);
        free(u8);
        return;
    }

    const char *p = u8;
    char *w = dst_buf;
    while (*p == ' ' || *p == '\t') p++;

    if (*p != '\0') {
        out_argv[cnt++] = w;
        if (*p == '"') {
            p++;
            while (*p != '\0' && *p != '"') *w++ = *p++;
            if (*p == '"') p++;
        } else {
            while (*p != '\0' && *p != ' ' && *p != '\t') *w++ = *p++;
        }
        *w++ = '\0';
    }

    while (*p != '\0') {
        while (*p == ' ' || *p == '\t') p++;
        if (*p == '\0') break;
        if (cnt + 1 >= cap) {
            cap *= 2;
            char **nv = (char **)realloc(out_argv, (size_t)cap * sizeof(char *));
            if (!nv) { free(out_argv); free(dst_buf); free(u8); return; }
            out_argv = nv;
        }
        out_argv[cnt++] = w;
        int in_q = 0;
        while (*p != '\0') {
            if (!in_q && (*p == ' ' || *p == '\t')) break;
            if (*p == '\\') {
                int bs = 0;
                while (*p == '\\') { bs++; p++; }
                if (*p == '"') {
                    for (int k = 0; k < bs / 2; k++) *w++ = '\\';
                    if (bs & 1) {
                        *w++ = '"';
                        p++;
                    } else {
                        if (in_q && p[1] == '"') { *w++ = '"'; p += 2; }
                        else { in_q = !in_q; p++; }
                    }
                } else {
                    for (int k = 0; k < bs; k++) *w++ = '\\';
                }
            } else if (*p == '"') {
                if (in_q && p[1] == '"') { *w++ = '"'; p += 2; }
                else { in_q = !in_q; p++; }
            } else {
                *w++ = *p++;
            }
        }
        *w++ = '\0';
    }
    out_argv[cnt] = NULL;
    free(u8);
    if (cnt > 0) {
        *argc_io = cnt;
        *argv_io = out_argv;
    } else {
        free(out_argv);
        free(dst_buf);
    }
}
#else
void qmx_app_init_utf8_args(int *argc_io, char ***argv_io) {
    (void)argc_io;
    (void)argv_io;
}
#endif

int qmx_app_utf8_expected_len(unsigned char lead) {
    if (lead < 0x80) return 1;
    if ((lead & 0xE0) == 0xC0) return 2;
    if ((lead & 0xF0) == 0xE0) return 3;
    if ((lead & 0xF8) == 0xF0) return 4;
    return 1;
}

void qmx_app_utf8_printer_reset(QmxUtf8Printer *p) {
    if (!p) return;
    p->carry_len = 0;
}

void qmx_app_safe_print(QmxUtf8Printer *p, const char *piece) {
    if (!p || !piece || piece[0] == '\0') return;
    if (piece[1] == '\0' && p->carry_len == 0) {
        unsigned char b = (unsigned char)piece[0];
        if (b < 0x20 && b != '\n' && b != '\r' && b != '\t') return;
        if (b >= 0x7F && b < 0xC0) return;
    }
    char merged[512];
    int m_len = 0;
    if (p->carry_len > 0) {
        memcpy(merged, p->carry, (size_t)p->carry_len);
        m_len = p->carry_len;
        p->carry_len = 0;
    }
    for (const char *s = piece; *s != '\0' && m_len < (int)sizeof(merged) - 2; s++) {
        merged[m_len++] = *s;
    }
    merged[m_len] = '\0';
    int check_back = (m_len < 3) ? m_len : 3;
    for (int back = 1; back <= check_back; back++) {
        int idx = m_len - back;
        unsigned char b = (unsigned char)merged[idx];
        if ((b & 0xC0) == 0x80) continue;
        if (b >= 0xC0) {
            int need = qmx_app_utf8_expected_len(b);
            if (back < need) {
                memcpy(p->carry, merged + idx, (size_t)back);
                p->carry_len = back;
                m_len = idx;
                merged[m_len] = '\0';
            }
        }
        break;
    }
    if (m_len > 0) {
        fwrite(merged, 1, (size_t)m_len, stdout);
        fflush(stdout);
    }
}

float qmx_app_time_ms(void) {
#if defined(_WIN32)
    static LARGE_INTEGER freq;
    static LARGE_INTEGER t0;
    static int init = 0;
    LARGE_INTEGER now;
    if (!init) {
        if (QueryPerformanceFrequency(&freq) && freq.QuadPart > 0) {
            QueryPerformanceCounter(&t0);
            init = 1;
        } else {
            init = -1;
        }
    }
    if (init == 1 && QueryPerformanceCounter(&now)) {
        return (float)((double)(now.QuadPart - t0.QuadPart) * 1000.0 / (double)freq.QuadPart);
    }
    return (float)GetTickCount();
#elif !defined(__DJGPP__)
    static struct timeval t0;
    static int init = 0;
    struct timeval tv;
    if (gettimeofday(&tv, NULL) == 0) {
        if (!init) {
            t0 = tv;
            init = 1;
        }
        return (float)((double)(tv.tv_sec - t0.tv_sec) * 1000.0 +
                       (double)(tv.tv_usec - t0.tv_usec) * 0.001);
    }
    return (float)clock() * (1000.0f / (float)CLOCKS_PER_SEC);
#else
    static clock_t c0;
    static int init = 0;
    clock_t now = clock();
    if (!init) {
        c0 = now;
        init = 1;
    }
    return (float)(now - c0) * (1000.0f / (float)CLOCKS_PER_SEC);
#endif
}

int qmx_app_parse_i32(const char *s, int min_v, int max_v, int fallback) {
    if (!s || s[0] == '\0') return fallback;
    char *end = NULL;
    long long v = strtoll(s, &end, 10);
    if (end == s || *end != '\0') return fallback;
    if (v < (long long)min_v) return min_v;
    if (v > (long long)max_v) return max_v;
    return (int)v;
}

uint32_t qmx_app_parse_u32(const char *s, uint32_t max_v, uint32_t fallback) {
    if (!s || s[0] == '\0' || s[0] == '-') return fallback;
    char *end = NULL;
    unsigned long long v = strtoull(s, &end, 10);
    if (end == s || *end != '\0') return fallback;
    if (v > (unsigned long long)max_v) return max_v;
    return (uint32_t)v;
}

uint64_t qmx_app_parse_u64(const char *s, uint64_t max_v, uint64_t fallback) {
    if (!s || s[0] == '\0' || s[0] == '-') return fallback;
    char *end = NULL;
    unsigned long long v = strtoull(s, &end, 10);
    if (end == s || *end != '\0') return fallback;
    if ((uint64_t)v > max_v) return max_v;
    return (uint64_t)v;
}

#ifdef QMX_WIN98_COMPAT
/* Minimal ISO C99 decimal float parser for Win98/i586: avoids pulling
 * MinGW libmingwex.a ___strtodg (which emits i686-only fcomip/fcmove). */
static int qmx_win98_parse_f64(const char *s, double *out) {
    if (!s || !out) return -1;
    const char *p = s;
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r' || *p == '\v' || *p == '\f') {
        p++;
    }
    int neg = 0;
    if (*p == '-') {
        neg = 1;
        p++;
    } else if (*p == '+') {
        p++;
    }

    uint64_t mant = 0u;
    int exp10 = 0;
    int has_digit = 0;
    while (*p >= '0' && *p <= '9') {
        uint64_t d = (uint64_t)(unsigned char)(*p - '0');
        has_digit = 1;
        if (mant <= 1844674407370955160ULL) {
            mant = mant * 10ULL + d;
        } else if (exp10 < 1000000) {
            exp10++;
        }
        p++;
    }
    if (*p == '.') {
        p++;
        while (*p >= '0' && *p <= '9') {
            uint64_t d = (uint64_t)(unsigned char)(*p - '0');
            has_digit = 1;
            if (mant <= 1844674407370955160ULL) {
                mant = mant * 10ULL + d;
                if (exp10 > -1000000) exp10--;
            }
            p++;
        }
    }
    if (!has_digit) return -1;

    if (*p == 'e' || *p == 'E') {
        p++;
        int eneg = 0;
        if (*p == '-') {
            eneg = 1;
            p++;
        } else if (*p == '+') {
            p++;
        }
        if (*p < '0' || *p > '9') return -1;
        int ev = 0;
        while (*p >= '0' && *p <= '9') {
            int d = (int)(unsigned char)(*p - '0');
            if (ev < 1000000) ev = ev * 10 + d;
            p++;
        }
        exp10 += eneg ? -ev : ev;
    }
    if (*p != '\0') return -1;

    if (mant == 0u) {
        *out = neg ? -0.0 : 0.0;
        return 0;
    }
    if (exp10 > 309) return -1;
    if (exp10 < -350) {
        *out = neg ? -0.0 : 0.0;
        return 0;
    }

    double v = (double)mant;
    int ae = (exp10 < 0) ? -exp10 : exp10;
    double scale = 10.0;
    while (ae > 0) {
        if (ae & 1) {
            if (exp10 < 0) v /= scale;
            else           v *= scale;
        }
        ae >>= 1;
        if (ae > 0) scale *= scale;
    }
    if (neg) v = -v;
    if (!(v == v) || (v - v) != 0.0) return -1;
    *out = v;
    return 0;
}
#endif

float qmx_app_parse_f32(const char *s, float min_v, float max_v, float fallback) {
    if (!s || s[0] == '\0') return fallback;
    double v = 0.0;
#ifdef QMX_WIN98_COMPAT
    if (qmx_win98_parse_f64(s, &v) != 0) return fallback;
#else
    char *end = NULL;
    v = strtod(s, &end);
    if (end == s || *end != '\0') return fallback;
#endif
    /* Reject NaN and +/-Inf portably without requiring -lm isfinite */
    if (!(v == v) || (v - v) != 0.0) return fallback;
    if (v < (double)min_v) return min_v;
    if (v > (double)max_v) return max_v;
    float fv = (float)v;
    if (!(fv == fv) || (fv - fv) != 0.0f) return fallback;
    return fv;
}

const char *qmx_app_quant_label(uint16_t q) {
    if (q == QMX_QUANT_BINARY_1BIT) return "1-bit";
    if (q == QMX_QUANT_TERNARY_158) return "1.58-bit";
    if (q == QMX_QUANT_Q4_SYM)      return "Q4";
    if (q == QMX_QUANT_Q8_SYM)      return "Q8";
    if (q == QMX_QUANT_Q4_ROW32)    return "Q4_R32";
    if (q == QMX_QUANT_Q8_ROW32)    return "Q8_R32";
    return "FP32";
}

QmxBackend qmx_app_parse_backend(const char *s) {
    if (!s) return QMX_BACKEND_AUTO;
    if (strcmp(s, "scalar") == 0)     return QMX_BACKEND_SCALAR;
    if (strcmp(s, "p54c") == 0)       return QMX_BACKEND_P54C;
    if (strcmp(s, "mmx") == 0)        return QMX_BACKEND_MMX;
    if (strcmp(s, "3dnow") == 0)      return QMX_BACKEND_3DNOW;
    if (strcmp(s, "sse") == 0)        return QMX_BACKEND_SSE;
    if (strcmp(s, "sse2") == 0)       return QMX_BACKEND_SSE2;
    if (strcmp(s, "sse3") == 0)       return QMX_BACKEND_SSE3;
    if (strcmp(s, "ssse3") == 0)      return QMX_BACKEND_SSSE3;
    if (strcmp(s, "sse4.1") == 0 || strcmp(s, "sse41") == 0) return QMX_BACKEND_SSE41;
    if (strcmp(s, "sse4.2") == 0 || strcmp(s, "sse42") == 0) return QMX_BACKEND_SSE42;
    if (strcmp(s, "avx") == 0)        return QMX_BACKEND_AVX;
    if (strcmp(s, "avx2") == 0)       return QMX_BACKEND_AVX2;
    if (strcmp(s, "avx512") == 0)     return QMX_BACKEND_AVX512;
    if (strcmp(s, "neon") == 0)       return QMX_BACKEND_NEON;
    if (strcmp(s, "neon_dot") == 0)   return QMX_BACKEND_NEON_DOT;
    if (strcmp(s, "arm_dsp") == 0)    return QMX_BACKEND_ARM_DSP;
    if (strcmp(s, "mcu32") == 0)      return QMX_BACKEND_MCU32;
    if (strcmp(s, "cortex-m0") == 0  || strcmp(s, "m0") == 0)  return QMX_BACKEND_CORTEX_M0;
    if (strcmp(s, "cortex-m23") == 0 || strcmp(s, "m23") == 0) return QMX_BACKEND_CORTEX_M23;
    if (strcmp(s, "cortex-m3") == 0  || strcmp(s, "m3") == 0)  return QMX_BACKEND_CORTEX_M3;
    if (strcmp(s, "cortex-m4") == 0  || strcmp(s, "m4") == 0 || strcmp(s, "m7") == 0) return QMX_BACKEND_CORTEX_M4;
    if (strcmp(s, "cortex-m33") == 0 || strcmp(s, "m33") == 0) return QMX_BACKEND_CORTEX_M33;
    if (strcmp(s, "cortex-m55") == 0 || strcmp(s, "m55") == 0) return QMX_BACKEND_CORTEX_M55;
    return QMX_BACKEND_AUTO;
}

int qmx_app_backend_is_supported(QmxBackend b) {
    if (b == QMX_BACKEND_SCALAR) return 1;
    if (qmx_get_backend_ops(b) == &qmx_ops_scalar) return 0;
    switch (b) {
        case QMX_BACKEND_P54C:
#if defined(__i386__) || defined(__x86_64__) || defined(_M_IX86) || defined(_M_X64)
            return 1;
#else
            return 0;
#endif
        case QMX_BACKEND_MMX:        return qmx_cpu_has_mmx();
        case QMX_BACKEND_3DNOW:      return qmx_cpu_has_3dnow();
        case QMX_BACKEND_SSE:        return qmx_cpu_has_sse();
        case QMX_BACKEND_SSE2:       return qmx_cpu_has_sse2();
        case QMX_BACKEND_SSE3:       return qmx_cpu_has_sse3();
        case QMX_BACKEND_SSSE3:      return qmx_cpu_has_ssse3();
        case QMX_BACKEND_SSE41:      return qmx_cpu_has_sse41();
        case QMX_BACKEND_SSE42:      return qmx_cpu_has_sse42();
        case QMX_BACKEND_AVX:        return qmx_cpu_has_avx();
        case QMX_BACKEND_AVX2:       return qmx_cpu_has_avx2();
        case QMX_BACKEND_AVX512:     return qmx_cpu_has_avx512();
        case QMX_BACKEND_NEON:       return qmx_cpu_has_neon();
        case QMX_BACKEND_NEON_DOT:   return qmx_cpu_has_neon_dot();
        case QMX_BACKEND_ARM_DSP:    return qmx_cpu_has_arm_dsp();
        case QMX_BACKEND_MCU32:
        case QMX_BACKEND_CORTEX_M0:
        case QMX_BACKEND_CORTEX_M23:
        case QMX_BACKEND_CORTEX_M3:
        case QMX_BACKEND_CORTEX_M4:
        case QMX_BACKEND_CORTEX_M33:
        case QMX_BACKEND_CORTEX_M55: return 1;
        default:                     return 0;
    }
}

QmxBackend qmx_app_cycle_backend(QmxBackend cur) {
    int total = (int)QMX_BACKEND_COUNT;
    for (int step = 1; step <= total; step++) {
        QmxBackend next = (QmxBackend)(((int)cur + step) % total);
        if (qmx_app_backend_is_supported(next)) return next;
    }
    return QMX_BACKEND_SCALAR;
}

QmxChatTemplate qmx_app_detect_chat_template_ex(const QmxModelInfo *info, const QmxTokenizer *tok, int has_tok) {
    if (info && info->chat_template_hint > 0u && info->chat_template_hint <= (uint8_t)QMX_CHAT_TULU) {
        return (QmxChatTemplate)info->chat_template_hint;
    }
    if (has_tok && tok) {
        for (uint32_t i = 0; i < tok->special_count; i++) {
            const char *sp = qmx_tokenizer_piece(tok, tok->special_ids[i]);
            if (strcmp(sp, "<\xEF\xBD\x9C" "User" "\xEF\xBD\x9C>") == 0) return QMX_CHAT_DEEPSEEK;
        }
        for (uint32_t i = 0; i < tok->special_count; i++) {
            const char *sp = qmx_tokenizer_piece(tok, tok->special_ids[i]);
            if (strcmp(sp, "<|start_header_id|>") == 0) return QMX_CHAT_LLAMA3;
            if (strcmp(sp, "<|im_start|>") == 0)        return QMX_CHAT_CHATML;
            if (strcmp(sp, "<|turn>") == 0)             return QMX_CHAT_GEMMA4;
            if (strcmp(sp, "<start_of_turn>") == 0)     return QMX_CHAT_GEMMA2;
            if (strcmp(sp, "<|assistant|>") == 0)       return QMX_CHAT_PHI3;
        }
    }
    if (info && info->arch_name[0] != '\0') {
        if (strcmp(info->arch_name, "olmoe") == 0)  return QMX_CHAT_TULU;
        if (strcmp(info->arch_name, "gemma4") == 0) return QMX_CHAT_GEMMA4;
    }
    return QMX_CHAT_NONE;
}

QmxChatTemplate qmx_app_detect_chat_template(const QmxTokenizer *tok, int has_tok) {
    return qmx_app_detect_chat_template_ex(NULL, tok, has_tok);
}

int qmx_app_load_cfg_file(const char *path, QmxRuntimeCfg *out_cfg) {
    if (!path || !out_cfg) return -1;
    memset(out_cfg, 0, sizeof(*out_cfg));
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    int ok = (fread(out_cfg, 1, sizeof(*out_cfg), fp) == sizeof(*out_cfg) &&
              memcmp(out_cfg->magic, "QMXCFG", 6) == 0);
    fclose(fp);
    if (!ok) {
        memset(out_cfg, 0, sizeof(*out_cfg));
        return -1;
    }
    return 0;
}

int qmx_app_save_cfg_file(const char *path, const QmxModelInfo *info, const char *model_path,
                          int steps, float temp, int lang_ru, size_t max_ram_bytes) {
    if (!path || !info) return -1;
    QmxRuntimeCfg cfg;
    memset(&cfg, 0, sizeof(cfg));
    memcpy(cfg.magic, "QMXCFG\0\0", 8);
    cfg.steps        = (uint32_t)steps;
    cfg.ctx_limit    = info->max_seq_len;
    cfg.temp         = temp;
    cfg.backend      = (uint8_t)info->backend;
    cfg.use_kv8      = (uint8_t)info->kv_type;
    cfg.force_stream = (uint8_t)(info->stream_mode ? 1 : 0);
    cfg.lang         = (uint8_t)(lang_ru ? 1 : 0);
    cfg.max_ram_kb   = (uint32_t)(max_ram_bytes / 1024u);
    if (model_path && model_path[0] != '\0') {
        strncpy(cfg.model_file, model_path, sizeof(cfg.model_file) - 1);
    }
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    size_t wr = fwrite(&cfg, 1, sizeof(cfg), fp);
    fclose(fp);
    return (wr == sizeof(cfg)) ? 0 : -1;
}

int qmx_app_probe_self_bundle(const char *exe_path, uint64_t *out_mod_off, uint64_t *out_mod_sz,
                              QmxRuntimeCfg *out_cfg) {
    FILE *f = fopen(exe_path, "rb");
    if (!f) return 0;
    int64_t fsz = qmx_file_size64(f);
    if (fsz < (int64_t)(sizeof(QmxBundleTrailer) + sizeof(QmxHeader))) { fclose(f); return 0; }

    uint64_t b_off = 0u, b_sz = 0u, c_off = 0u;
    int found = 0;

    if (fsz >= (int64_t)(sizeof(QmxBundleTrailer64) + sizeof(QmxHeader)) &&
        qmx_fseek64(f, fsz - (int64_t)sizeof(QmxBundleTrailer64), SEEK_SET) == 0) {
        QmxBundleTrailer64 tr64;
        if (fread(&tr64, 1, sizeof(tr64), f) == sizeof(tr64) && memcmp(tr64.magic, "QMX2", 4) == 0) {
            b_off = tr64.bundle_offset;
            b_sz  = tr64.bundle_size;
            c_off = tr64.cfg_offset;
            found = 1;
        }
    }

    if (!found && qmx_fseek64(f, fsz - (int64_t)sizeof(QmxBundleTrailer), SEEK_SET) == 0) {
        QmxBundleTrailer tr;
        if (fread(&tr, 1, sizeof(tr), f) == sizeof(tr) && memcmp(tr.magic, "QMXP", 4) == 0) {
            b_off = (uint64_t)tr.bundle_offset;
            b_sz  = (uint64_t)tr.bundle_size;
            c_off = (uint64_t)tr.cfg_offset;
            found = 1;
        }
    }

    if (!found || b_off > (uint64_t)fsz || b_sz > (uint64_t)fsz - b_off) {
        fclose(f);
        return 0;
    }
    if (out_cfg && c_off > 0u && c_off <= (uint64_t)fsz - (uint64_t)sizeof(QmxRuntimeCfg)) {
        if (qmx_fseek64(f, (int64_t)c_off, SEEK_SET) == 0) {
            if (fread(out_cfg, 1, sizeof(QmxRuntimeCfg), f) != sizeof(QmxRuntimeCfg)) {
                memset(out_cfg, 0, sizeof(QmxRuntimeCfg));
            }
        }
    }
    fclose(f);
    *out_mod_off = b_off;
    *out_mod_sz  = b_sz;
    return 1;
}

void qmx_app_reload_tokenizer(const QmxModelInfo *info, const char *active_path, uint64_t base_offset,
                              const char *fallback_tok_path, QmxTokenizer *tok, int *has_tok) {
    if (*has_tok) {
        qmx_tokenizer_free(tok);
        *has_tok = 0;
    }
    if (info && info->tokenizer_offset > 0u && info->tokenizer_size > 0u) {
        *has_tok = (qmx_tokenizer_load(tok, active_path,
                                       base_offset + (uint64_t)info->tokenizer_offset,
                                       (uint64_t)info->tokenizer_size) == 0);
    }
    if (!(*has_tok) && fallback_tok_path && fallback_tok_path[0] != '\0') {
        *has_tok = (qmx_tokenizer_load(tok, fallback_tok_path, 0u, 0u) == 0);
    }
}

int qmx_app_load_uri_model_ex(const char *uri, const QmxLoadParams *lp, int verify_crc,
                              QmxModel *model, QmxTokenizer *tok, int *has_tok) {
    if (!uri || !lp || !model) return -1;
    QmxReader rd;
    if (qmx_plugin_open_reader(uri, &rd) != 0) return -1;
    if (verify_crc) {
        uint32_t stored_crc = 0u, calc_crc = 0u;
        int crc_rc = qmx_verify_crc_reader(&rd, &stored_crc, &calc_crc);
        if (crc_rc < 0) {
            fprintf(stderr, "Error: CRC32 mismatch on %s (stored=0x%08X, calc=0x%08X)\n",
                    uri, stored_crc, calc_crc);
            if (rd.close) rd.close(rd.ctx);
            return -1;
        } else if (crc_rc == 1) {
            fprintf(stderr, "[CRC] Warning: %s has no file_crc32 (legacy cartridge); header CRC OK.\n", uri);
        } else {
            fprintf(stderr, "[CRC] Verified OK: %s (file_crc32=0x%08X)\n", uri, stored_crc);
        }
    }
    if (tok && has_tok) {
        *has_tok = 0;
        QmxHeader hdr;
        if (rd.read && rd.size >= sizeof(QmxHeader) &&
            rd.read(rd.ctx, 0u, &hdr, sizeof(QmxHeader)) == 0 &&
            hdr.magic == QMX_MAGIC && hdr.tokenizer_size > 0u) {
            uint64_t tok_off = (hdr.version >= QMX_VERSION_1_1)
                             ? (((uint64_t)hdr.tokenizer_offset_hi << 32u) | (uint64_t)hdr.tokenizer_offset)
                             : (uint64_t)hdr.tokenizer_offset;
            if (qmx_tokenizer_load_reader(tok, &rd, tok_off, (uint64_t)hdr.tokenizer_size) == 0) {
                *has_tok = 1;
            }
        }
    }
    if (qmx_load_from_reader(model, rd, lp) != 0) {
        if (tok && has_tok && *has_tok) {
            qmx_tokenizer_free(tok);
            *has_tok = 0;
        }
        return -1;
    }
    return 0;
}

int qmx_app_load_uri_model(const char *uri, const QmxLoadParams *lp,
                           QmxModel *model, QmxTokenizer *tok, int *has_tok) {
    return qmx_app_load_uri_model_ex(uri, lp, 0, model, tok, has_tok);
}

int qmx_app_run_cli(QmxModel *model, const QmxTokenizer *tok, int has_tok,
                    const char *prompt, const QmxGenParams *params, int debug_tokens) {
    if (!model || !params) return -1;
    QmxModelInfo info;
    QmxStats stats;
    qmx_get_model_info(model, &info);
    qmx_get_stats(model, &stats);

    const char *kv_str = (info.kv_type == QMX_KV_Q8) ? "int8"
                       : ((info.kv_type == QMX_KV_FP16) ? "fp16" : "fp32");
    fprintf(stderr, "[QMX-Runtime] dim=%u | layers=%u | heads=%u/%u | vocab=%u | quant=0x%02x | backend=%s | kv=%s | mode=%s | threads=%d | arena=%.2f KB\n",
            info.hidden_dim, info.num_layers,
            info.num_heads, info.num_kv_heads,
            info.vocab_size, info.primary_quant,
            info.backend_name, kv_str,
            info.stream_mode ? "STREAM" : "RAM",
            info.num_threads,
            (double)((float)stats.arena_used / 1024.0f));
    {
        char accel_st[128];
        qmx_accel_format_status(model, accel_st, sizeof(accel_st));
        if (accel_st[0] != '\0') {
            fprintf(stderr, "[QMX-Accel] %s\n", accel_st);
        }
    }

    if (!prompt) prompt = "";
    char *cli_prompt_heap = NULL;
    const char *effective_prompt = prompt;
    int is_chat_wrapped = 0;
    size_t need_cap = strlen(prompt) + 192u;
    cli_prompt_heap = (char *)malloc(need_cap);
    if (cli_prompt_heap) {
        (void)qmx_session_format_prompt_ex(&info, tok, has_tok, prompt, 1, 0,
                                           cli_prompt_heap, need_cap, &is_chat_wrapped);
        effective_prompt = cli_prompt_heap;
    }

    int max_prompt_tokens = (int)info.max_seq_len;
    int *prompt_tokens = (int *)malloc((size_t)max_prompt_tokens * sizeof(int));
    if (!prompt_tokens) {
        free(cli_prompt_heap);
        return -1;
    }

    int num_prompt_tokens = 0;
    if (has_tok) {
        qmx_tokenizer_encode(tok, effective_prompt, prompt_tokens, &num_prompt_tokens, max_prompt_tokens, 1);
    } else {
        prompt_tokens[0] = 1;
        num_prompt_tokens = 1;
    }
    if (num_prompt_tokens <= 0) {
        prompt_tokens[0] = 1;
        num_prompt_tokens = 1;
    }

    if (debug_tokens && has_tok) {
        fprintf(stderr, "[Debug-Tokens] encoded %d token(s):\n  ", num_prompt_tokens);
        for (int i = 0; i < num_prompt_tokens; i++) {
            fprintf(stderr, "%d:\"%s\" ", prompt_tokens[i], qmx_tokenizer_piece(tok, prompt_tokens[i]));
        }
        fprintf(stderr, "\n");
    }

    QmxUtf8Printer printer;
    qmx_app_utf8_printer_reset(&printer);
    int bos_id = has_tok ? tok->header.bos_id : 1;
    int eos_id = has_tok ? tok->header.eos_id : 2;
    for (int i = 0; i < num_prompt_tokens; i++) {
        if (has_tok && !is_chat_wrapped && prompt_tokens[i] != bos_id && prompt_tokens[i] != eos_id) {
            int prev_t = (i > 0) ? prompt_tokens[i - 1] : -2;
            qmx_app_safe_print(&printer, qmx_tokenizer_decode(tok, prev_t, prompt_tokens[i]));
        }
    }

    QmxGenParams gp = *params;
    gp.check_qa_stop = is_chat_wrapped;
    if (gp.temp <= 0.0f) gp.rep_penalty = 1.0f;

    QmxGenState gen;
    qmx_gen_init(&gen, model, has_tok ? tok : NULL, &gp);
    qmx_gen_begin(&gen, prompt_tokens, num_prompt_tokens, &gp);

    float t_start = qmx_app_time_ms();
    float t_prefill_end = t_start;
    int prefill_marked = 0;

    QmxStepStatus st;
    QmxStepResult res;
    while ((st = qmx_step(&gen, &res)) > 0) {
        if (st == QMX_STEP_PREFILL) {
            if (res.prefill_done >= res.prefill_total) {
                t_prefill_end = qmx_app_time_ms();
                prefill_marked = 1;
            }
        } else if (st == QMX_STEP_TOKEN) {
            if (has_tok) {
                qmx_app_safe_print(&printer, res.piece);
            } else {
                printf("[%d]", res.token);
            }
        } else {
            break;
        }
    }
    printf("\n");

    float t_end = qmx_app_time_ms();
    if (!prefill_marked) t_prefill_end = t_end;

    int total_forwards = (int)(gen.prefill_tokens + gen.decode_tokens);
    float elapsed_ms = t_end - t_start;
    float tok_s = (elapsed_ms > 0.0f) ? ((float)total_forwards * 1000.0f / elapsed_ms) : 0.0f;

    float prefill_ms = t_prefill_end - t_start;
    float prefill_tps = (prefill_ms > 0.0f && gen.prefill_tokens > 0u)
                      ? ((float)gen.prefill_tokens * 1000.0f / prefill_ms) : 0.0f;
    float decode_ms = t_end - t_prefill_end;
    float decode_tps = (decode_ms > 0.0f && gen.decode_tokens > 0u)
                     ? ((float)gen.decode_tokens * 1000.0f / decode_ms) : 0.0f;

    fprintf(stderr, "[Stats] %d tokens in %.2f ms (%.2f tok/s) | step0_checksum=%.6f\n",
            total_forwards, (double)elapsed_ms, (double)tok_s, (double)gen.step0_checksum);
    fprintf(stderr, "[Perf] prefill=%u tok in %.2f ms (%.2f tok/s) | decode=%u tok in %.2f ms (%.2f tok/s)\n",
            gen.prefill_tokens, (double)prefill_ms, (double)prefill_tps,
            gen.decode_tokens, (double)decode_ms, (double)decode_tps);

    if (info.stream_mode) {
        qmx_get_stats(model, &stats);
        uint32_t total_emb = stats.emb_cache_hits + stats.emb_cache_misses;
        float hit_pct = (total_emb > 0u) ? ((float)stats.emb_cache_hits * 100.0f / (float)total_emb) : 0.0f;
        fprintf(stderr, "[Stream] disk_reads=%u (%.1f KB) | emb_lru=%u/%u hits (%.0f%%) | pinned=%u/%u tensors (%.1f KB)\n",
                stats.disk_reads,
                (double)((float)stats.disk_bytes_read / 1024.0f),
                stats.emb_cache_hits, total_emb, (double)hit_pct,
                stats.pinned_tensors, stats.tensor_count,
                (double)((float)stats.pin_pool_bytes / 1024.0f));
    }

    free(prompt_tokens);
    free(cli_prompt_heap);
    return 0;
}

static void burst_append_token(char *out, size_t cap, size_t *pos, const char *tok, size_t tok_len) {
    if (!out || cap == 0u || !pos || !tok || tok_len == 0u) return;
    if (*pos > 0u) {
        if (*pos + 2u >= cap) return;
        out[(*pos)++] = ',';
    }
    size_t avail = (cap > *pos + 1u) ? (cap - *pos - 1u) : 0u;
    size_t n = (tok_len < avail) ? tok_len : avail;
    if (n > 0u) {
        memcpy(out + *pos, tok, n);
        *pos += n;
    }
    out[*pos] = '\0';
}

static int burst_key_is_managed(const char *tok, size_t len,
                                int has_mode, int has_chunk, int has_split, int has_devs) {
    if (has_mode && len >= 6u && strncmp(tok, "burst=", 6u) == 0) return 1;
    if (has_chunk && len >= 12u && strncmp(tok, "burst_chunk=", 12u) == 0) return 1;
    if (has_split && len >= 10u && strncmp(tok, "split_pct=", 10u) == 0) return 1;
    if (has_devs && len >= 8u && strncmp(tok, "devices=", 8u) == 0) return 1;
    return 0;
}

static const char *burst_normalize_mode(const char *m) {
    if (!m || m[0] == '\0') return "";
    if (strcmp(m, "pipe") == 0 || strcmp(m, "1") == 0 || strcmp(m, "auto") == 0) return "pipe";
    if (strcmp(m, "split") == 0) return "split";
    if (strcmp(m, "off") == 0 || strcmp(m, "none") == 0 || strcmp(m, "0") == 0) return "none";
    return "";
}

int qmx_app_compose_burst_opts(const QmxBurstCliOpts *burst, const char *base_opts,
                               char *out_opts, size_t out_cap) {
    if (!out_opts || out_cap == 0u) return -1;
    out_opts[0] = '\0';
    size_t pos = 0u;

    const char *norm_mode = (burst && burst->mode[0] != '\0') ? burst_normalize_mode(burst->mode) : "";
    unsigned cmask = burst ? burst->clear_mask : 0u;
    int has_mode  = (norm_mode[0] != '\0');
    int has_chunk = (burst && burst->chunk > 0);
    int has_split = (burst && burst->split_pct >= 1 && burst->split_pct <= 99);
    int has_devs  = (burst && burst->devices[0] != '\0');

    int strip_mode  = has_mode  || ((cmask & QMX_BURST_CLEAR_MODE) != 0u);
    int strip_chunk = has_chunk || ((cmask & QMX_BURST_CLEAR_CHUNK) != 0u);
    int strip_split = has_split || ((cmask & QMX_BURST_CLEAR_SPLIT) != 0u);
    int strip_devs  = has_devs  || ((cmask & QMX_BURST_CLEAR_DEVICES) != 0u);

    if (base_opts && base_opts[0] != '\0') {
        const char *p = base_opts;
        while (*p != '\0') {
            while (*p == ',' || *p == ';' || *p == ' ' || *p == '\t') p++;
            if (*p == '\0') break;
            const char *s = p;
            while (*p != '\0' && *p != ',' && *p != ';') p++;
            size_t len = (size_t)(p - s);
            while (len > 0u && (s[len - 1u] == ' ' || s[len - 1u] == '\t')) len--;
            if (len > 0u && !burst_key_is_managed(s, len, strip_mode, strip_chunk, strip_split, strip_devs)) {
                burst_append_token(out_opts, out_cap, &pos, s, len);
            }
        }
    }

    char kv[224];
    if (has_mode && !((cmask & QMX_BURST_CLEAR_MODE) != 0u && strcmp(norm_mode, "none") == 0)) {
        int n = snprintf(kv, sizeof(kv), "burst=%s", norm_mode);
        if (n > 0) burst_append_token(out_opts, out_cap, &pos, kv, (size_t)n);
    }
    if (has_chunk) {
        int ch = burst->chunk;
        if (ch < 1) ch = 1;
        if (ch > 64) ch = 64;
        int n = snprintf(kv, sizeof(kv), "burst_chunk=%d", ch);
        if (n > 0) burst_append_token(out_opts, out_cap, &pos, kv, (size_t)n);
    }
    if (has_split) {
        int n = snprintf(kv, sizeof(kv), "split_pct=%d", burst->split_pct);
        if (n > 0) burst_append_token(out_opts, out_cap, &pos, kv, (size_t)n);
    }
    if (has_devs) {
        int n = snprintf(kv, sizeof(kv), "devices=%.191s", burst->devices);
        if (n > 0) burst_append_token(out_opts, out_cap, &pos, kv, (size_t)n);
    }
    return 0;
}

void qmx_app_extract_burst_opts(const char *opts, QmxBurstCliOpts *out_burst) {
    if (!out_burst) return;
    memset(out_burst, 0, sizeof(*out_burst));
    strncpy(out_burst->mode, "off", sizeof(out_burst->mode) - 1u);
    if (!opts || opts[0] == '\0') return;

    const char *p = opts;
    while (*p != '\0') {
        while (*p == ',' || *p == ';' || *p == ' ' || *p == '\t') p++;
        if (*p == '\0') break;
        const char *s = p;
        while (*p != '\0' && *p != ',' && *p != ';') p++;
        size_t len = (size_t)(p - s);
        while (len > 0u && (s[len - 1u] == ' ' || s[len - 1u] == '\t')) len--;
        if (len >= 6u && strncmp(s, "burst=", 6u) == 0) {
            char val[16];
            size_t vn = (len - 6u < sizeof(val) - 1u) ? (len - 6u) : (sizeof(val) - 1u);
            memcpy(val, s + 6u, vn);
            val[vn] = '\0';
            const char *nm = burst_normalize_mode(val);
            if (strcmp(nm, "pipe") == 0 || strcmp(nm, "split") == 0) {
                strncpy(out_burst->mode, nm, sizeof(out_burst->mode) - 1u);
                out_burst->mode[sizeof(out_burst->mode) - 1u] = '\0';
            } else {
                strncpy(out_burst->mode, "off", sizeof(out_burst->mode) - 1u);
                out_burst->mode[sizeof(out_burst->mode) - 1u] = '\0';
            }
        } else if (len >= 12u && strncmp(s, "burst_chunk=", 12u) == 0) {
            char val[16];
            size_t vn = (len - 12u < sizeof(val) - 1u) ? (len - 12u) : (sizeof(val) - 1u);
            memcpy(val, s + 12u, vn);
            val[vn] = '\0';
            out_burst->chunk = qmx_app_parse_i32(val, 1, 64, 0);
        } else if (len >= 10u && strncmp(s, "split_pct=", 10u) == 0) {
            char val[16];
            size_t vn = (len - 10u < sizeof(val) - 1u) ? (len - 10u) : (sizeof(val) - 1u);
            memcpy(val, s + 10u, vn);
            val[vn] = '\0';
            out_burst->split_pct = qmx_app_parse_i32(val, 1, 99, 0);
        } else if (len >= 8u && strncmp(s, "devices=", 8u) == 0) {
            size_t vn = (len - 8u < sizeof(out_burst->devices) - 1u) ? (len - 8u) : (sizeof(out_burst->devices) - 1u);
            memcpy(out_burst->devices, s + 8u, vn);
            out_burst->devices[vn] = '\0';
        }
    }
}

static int app_is_qvx_quiet(void) {
#if defined(_WIN32) && !defined(QMX_WIN98_COMPAT)
    char buf[16];
    DWORD n = GetEnvironmentVariableA("QVX_QUIET", buf, (DWORD)sizeof(buf));
    return (n == 1u && buf[0] == '1') ? 1 : 0;
#else
    const char *q = getenv("QVX_QUIET");
    return (q && q[0] == '1' && q[1] == '\0') ? 1 : 0;
#endif
}

int qmx_app_autoload_qvx_plugin(const char *exe_path) {
#if defined(QMX_ENABLE_DYNAMIC_PLUGINS) && !defined(QMX_NO_PLUGINS) && !defined(QMX_WIN98_COMPAT)
    {
        const char *no_auto = getenv("QMX_NO_QVX_AUTOLOAD");
        if (no_auto && no_auto[0] == '1') return -1;
    }
    if (qmx_plugin_find_accel("auto") != NULL) return 0;

    /* Always prefer OS-resolved executable path over untrusted CWD/argv[0] */
    char self_exe[1024];
    self_exe[0] = '\0';
    const char *resolved_exe = NULL;
#if defined(_WIN32)
    WCHAR wself[1024];
    DWORD wlen = GetModuleFileNameW(NULL, wself, (DWORD)(sizeof(wself) / sizeof(wself[0])));
    if (wlen > 0u && wlen < (DWORD)(sizeof(wself) / sizeof(wself[0]))) {
        int u8n = WideCharToMultiByte(CP_UTF8, 0, wself, -1, self_exe, (int)sizeof(self_exe), NULL, NULL);
        if (u8n > 0) resolved_exe = self_exe;
    }
    if (!resolved_exe) {
        DWORD nlen = GetModuleFileNameA(NULL, self_exe, (DWORD)(sizeof(self_exe) - 1u));
        if (nlen > 0u && nlen < (DWORD)(sizeof(self_exe) - 1u)) {
            self_exe[nlen] = '\0';
            resolved_exe = self_exe;
        }
    }
#elif defined(__linux__)
    ssize_t nlen = readlink("/proc/self/exe", self_exe, sizeof(self_exe) - 1u);
    if (nlen > 0 && (size_t)nlen < sizeof(self_exe)) {
        self_exe[nlen] = '\0';
        resolved_exe = self_exe;
    }
#endif
    if (!resolved_exe && exe_path && exe_path[0] != '\0') {
        resolved_exe = exe_path;
    }

    if (resolved_exe && resolved_exe[0] != '\0') {
        const char *slash = NULL;
        for (const char *p = resolved_exe; *p != '\0'; p++) {
            if (*p == '/' || *p == '\\') slash = p;
        }
        if (slash && (size_t)(slash - resolved_exe) < 768u) {
            char dir[776];
            size_t dlen = (size_t)(slash - resolved_exe);
            memcpy(dir, resolved_exe, dlen);
            dir[dlen] = '\0';
#if defined(_WIN32) && !defined(_WIN64)
            static const char *const k_sub[] = { "", "\\plugins", "\\build\\plugins", "\\..\\qvx\\build\\win32" };
            static const char *const k_libs[] = { "qmx_qvx.dll", "qmx_qvx_win32.dll" };
            static const char k_sep = '\\';
#elif defined(_WIN32)
            static const char *const k_sub[] = { "", "\\plugins", "\\build\\plugins", "\\..\\qvx\\build\\win64" };
            static const char *const k_libs[] = { "qmx_qvx.dll" };
            static const char k_sep = '\\';
#else
            static const char *const k_sub[] = { "", "/plugins", "/build/plugins", "/../qvx/build" };
            static const char *const k_libs[] = { "libqmx_qvx.so" };
            static const char k_sep = '/';
#endif
            for (size_t i = 0u; i < sizeof(k_sub) / sizeof(k_sub[0]); i++) {
                for (size_t j = 0u; j < sizeof(k_libs) / sizeof(k_libs[0]); j++) {
                    char cand[1024];
                    int n = snprintf(cand, sizeof(cand), "%s%s%c%s", dir, k_sub[i], k_sep, k_libs[j]);
                    if (n > 0 && (size_t)n < sizeof(cand)) {
                        if (qmx_plugin_load_shared(cand) == 0 && qmx_plugin_find_accel("auto") != NULL) {
                            return 0;
                        }
                    }
                }
            }
        }
    }
    return -1;
#else
    (void)exe_path;
    return -1;
#endif
}

void qmx_app_prepare_burst_accel(const char *exe_path, const QmxBurstCliOpts *burst,
                                 char *io_accel, size_t accel_cap,
                                 const char *base_opts, char *out_opts, size_t opts_cap) {
    (void)qmx_app_compose_burst_opts(burst, base_opts, out_opts, opts_cap);

    const char *nm = (burst && burst->mode[0] != '\0') ? burst_normalize_mode(burst->mode) : "";
    int burst_active = (strcmp(nm, "pipe") == 0 || strcmp(nm, "split") == 0);
    int has_devs = (burst && burst->devices[0] != '\0');
    int no_auto = (burst && (burst->clear_mask & QMX_BURST_NO_AUTO_ACCEL) != 0u);

    if (!no_auto && (burst_active || has_devs) && io_accel && accel_cap > 0u && io_accel[0] == '\0') {
        strncpy(io_accel, "auto", accel_cap - 1u);
        io_accel[accel_cap - 1u] = '\0';
    }

    int want_accel = (io_accel && io_accel[0] != '\0' &&
                      strcmp(io_accel, "none") != 0 &&
                      strcmp(io_accel, "off") != 0 &&
                      strcmp(io_accel, "cpu") != 0);
    if (want_accel) {
        if (qmx_app_autoload_qvx_plugin(exe_path) != 0 && (burst_active || has_devs) && !app_is_qvx_quiet()) {
            fprintf(stderr, "[QMX-Burst] Accelerator plugin unavailable -> falling back to CPU\n");
        }
    }
}

void qmx_app_qvx_quiet_enter(QmxQvxQuietGuard *guard) {
    if (!guard) return;
    memset(guard, 0, sizeof(*guard));
#if !defined(__DJGPP__) && !defined(QMX_WIN98_COMPAT)
#if defined(_WIN32)
    SetLastError(ERROR_SUCCESS);
    DWORD n = GetEnvironmentVariableA("QVX_QUIET", guard->prev_val, (DWORD)sizeof(guard->prev_val));
    DWORD err = GetLastError();
    if (n > 0u && n < (DWORD)sizeof(guard->prev_val)) {
        guard->had_prev = 1;
    } else if (n == 0u && err != ERROR_ENVVAR_NOT_FOUND) {
        guard->had_prev = 1;
        guard->prev_val[0] = '\0';
    } else if (n >= (DWORD)sizeof(guard->prev_val)) {
        guard->prev_heap = (char *)malloc((size_t)n + 1u);
        if (guard->prev_heap) {
            DWORD n2 = GetEnvironmentVariableA("QVX_QUIET", guard->prev_heap, n + 1u);
            if (n2 > 0u && n2 <= n) {
                guard->had_prev = 1;
            } else {
                free(guard->prev_heap);
                guard->prev_heap = NULL;
            }
        }
    }
    (void)_putenv("QVX_QUIET=1");
    (void)SetEnvironmentVariableA("QVX_QUIET", "1");
    guard->applied = 1;
#else
    const char *prev = getenv("QVX_QUIET");
    if (prev != NULL) {
        size_t len = strlen(prev);
        if (len < sizeof(guard->prev_val)) {
            memcpy(guard->prev_val, prev, len + 1u);
            guard->had_prev = 1;
        } else {
            guard->prev_heap = (char *)malloc(len + 1u);
            if (guard->prev_heap) {
                memcpy(guard->prev_heap, prev, len + 1u);
                guard->had_prev = 1;
            }
        }
    }
    if (setenv("QVX_QUIET", "1", 1) == 0) {
        guard->applied = 1;
    }
#endif
#endif
}

void qmx_app_qvx_quiet_leave(QmxQvxQuietGuard *guard) {
    if (!guard) return;
#if !defined(__DJGPP__) && !defined(QMX_WIN98_COMPAT)
    if (guard->applied) {
#if defined(_WIN32)
        if (guard->had_prev) {
            const char *val = guard->prev_heap ? guard->prev_heap : guard->prev_val;
            if (val[0] != '\0') {
                size_t vlen = strlen(val);
                char *kv = (char *)malloc(10u + vlen + 1u);
                if (kv) {
                    memcpy(kv, "QVX_QUIET=", 10u);
                    memcpy(kv + 10u, val, vlen + 1u);
                    (void)_putenv(kv);
                    free(kv);
                }
            } else {
                (void)_putenv("QVX_QUIET=");
            }
            (void)SetEnvironmentVariableA("QVX_QUIET", val);
        } else {
            (void)_putenv("QVX_QUIET=");
            (void)SetEnvironmentVariableA("QVX_QUIET", NULL);
        }
#else
        if (guard->had_prev) {
            const char *val = guard->prev_heap ? guard->prev_heap : guard->prev_val;
            (void)setenv("QVX_QUIET", val, 1);
        } else {
            (void)unsetenv("QVX_QUIET");
        }
#endif
        guard->applied = 0;
    }
#endif
    free(guard->prev_heap);
    guard->prev_heap = NULL;
    guard->had_prev = 0;
}
