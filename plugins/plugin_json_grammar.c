/*
 * Copyright 2026 1WhiteFox
 * SPDX-License-Identifier: Apache-2.0
 */

#include "qmx_plugin_json_grammar.h"
#include <stdint.h>
#include <string.h>

#define QMX_JSON_MAX_DEPTH  32u
#define QMX_JSON_MAX_WS_RUN 16u

typedef enum {
    JCTX_OBJ = 1,
    JCTX_ARR = 2
} JsonContainer;

typedef enum {
    JS_VALUE = 0,
    JS_OBJ_KEY_OR_END,
    JS_OBJ_KEY_ONLY,
    JS_OBJ_COLON,
    JS_OBJ_COMMA_OR_END,
    JS_ARR_VAL_OR_END,
    JS_ARR_COMMA_OR_END,
    JS_STR,
    JS_STR_ESC,
    JS_STR_U1,
    JS_STR_U2,
    JS_STR_U3,
    JS_STR_U4,
    JS_NUM_NEG,
    JS_NUM_ZERO,
    JS_NUM_INT,
    JS_NUM_DOT,
    JS_NUM_FRAC,
    JS_NUM_EXP_SIGN,
    JS_NUM_EXP_DIGIT,
    JS_NUM_EXP,
    JS_LIT_T1,
    JS_LIT_T2,
    JS_LIT_T3,
    JS_LIT_F1,
    JS_LIT_F2,
    JS_LIT_F3,
    JS_LIT_F4,
    JS_LIT_N1,
    JS_LIT_N2,
    JS_LIT_N3,
    JS_DONE
} JsonState;

typedef struct {
    uint8_t state;
    uint8_t depth;
    uint8_t str_is_key;
    uint8_t utf8_rem;
    uint8_t ws_run;
    uint8_t root_mode;
    uint8_t stack[QMX_JSON_MAX_DEPTH];
} JsonFsm;

typedef struct {
    const QmxTokenizer *tok;
    JsonFsm             fsm;
    int                 started;
    uint64_t            calls;
} QmxJsonGrammarState;

static QmxJsonGrammarState g_jg_state;

static int jg_hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
}

static int jg_is_ws(unsigned char c) {
    return (c == ' ' || c == '\t' || c == '\n' || c == '\r');
}

static void jg_fsm_reset(JsonFsm *f, uint8_t root_mode) {
    memset(f, 0, sizeof(*f));
    f->state     = JS_VALUE;
    f->root_mode = root_mode;
}

static void jg_finish_value(JsonFsm *f) {
    f->ws_run = 0u;
    if (f->depth == 0u) {
        f->state = JS_DONE;
    } else if (f->stack[f->depth - 1u] == JCTX_OBJ) {
        f->state = JS_OBJ_COMMA_OR_END;
    } else {
        f->state = JS_ARR_COMMA_OR_END;
    }
}

static int jg_fsm_is_complete(const JsonFsm *f) {
    if (f->state == JS_DONE) return 1;
    if (f->depth == 0u &&
        (f->state == JS_NUM_ZERO || f->state == JS_NUM_INT ||
         f->state == JS_NUM_FRAC || f->state == JS_NUM_EXP)) {
        return 1;
    }
    return 0;
}

static int jg_fsm_step_byte(JsonFsm *f, unsigned char c) {
reprocess:
    switch (f->state) {
        case JS_STR:
            if (f->utf8_rem > 0u) {
                if ((c & 0xC0u) != 0x80u) return 0;
                f->utf8_rem--;
                return 1;
            }
            if (c == '"') {
                if (f->str_is_key) {
                    f->str_is_key = 0u;
                    f->ws_run     = 0u;
                    f->state      = JS_OBJ_COLON;
                } else {
                    jg_finish_value(f);
                }
                return 1;
            }
            if (c == '\\') {
                f->state = JS_STR_ESC;
                return 1;
            }
            if (c >= 0x20u && c <= 0x7Eu) return 1;
            if (c >= 0xC2u && c <= 0xDFu) { f->utf8_rem = 1u; return 1; }
            if (c >= 0xE0u && c <= 0xEFu) { f->utf8_rem = 2u; return 1; }
            if (c >= 0xF0u && c <= 0xF4u) { f->utf8_rem = 3u; return 1; }
            return 0;

        case JS_STR_ESC:
            if (c == '"' || c == '\\' || c == '/' || c == 'b' ||
                c == 'f' || c == 'n'  || c == 'r' || c == 't') {
                f->state = JS_STR;
                return 1;
            }
            if (c == 'u') {
                f->state = JS_STR_U1;
                return 1;
            }
            return 0;

        case JS_STR_U1:
        case JS_STR_U2:
        case JS_STR_U3:
        case JS_STR_U4:
            if (jg_hex_val((char)c) < 0) return 0;
            f->state = (f->state == JS_STR_U4) ? JS_STR : (uint8_t)(f->state + 1u);
            return 1;

        case JS_VALUE:
        case JS_ARR_VAL_OR_END:
            if (jg_is_ws(c)) {
                if (f->ws_run >= QMX_JSON_MAX_WS_RUN) return 0;
                f->ws_run++;
                return 1;
            }
            f->ws_run = 0u;
            if (f->state == JS_ARR_VAL_OR_END && c == ']') {
                if (f->depth == 0u || f->stack[f->depth - 1u] != JCTX_ARR) return 0;
                f->depth--;
                jg_finish_value(f);
                return 1;
            }
            if (c == '{') {
                if (f->depth >= QMX_JSON_MAX_DEPTH) return 0;
                f->stack[f->depth++] = JCTX_OBJ;
                f->state = JS_OBJ_KEY_OR_END;
                return 1;
            }
            if (c == '[') {
                if (f->depth == 0u && f->root_mode == QMX_JSON_ROOT_OBJECT) return 0;
                if (f->depth >= QMX_JSON_MAX_DEPTH) return 0;
                f->stack[f->depth++] = JCTX_ARR;
                f->state = JS_ARR_VAL_OR_END;
                return 1;
            }
            if (f->depth == 0u && f->root_mode != QMX_JSON_ROOT_ANY) {
                return 0;
            }
            if (c == '"') { f->str_is_key = 0u; f->utf8_rem = 0u; f->state = JS_STR; return 1; }
            if (c == '-') { f->state = JS_NUM_NEG; return 1; }
            if (c == '0') { f->state = JS_NUM_ZERO; return 1; }
            if (c >= '1' && c <= '9') { f->state = JS_NUM_INT; return 1; }
            if (c == 't') { f->state = JS_LIT_T1; return 1; }
            if (c == 'f') { f->state = JS_LIT_F1; return 1; }
            if (c == 'n') { f->state = JS_LIT_N1; return 1; }
            return 0;

        case JS_OBJ_KEY_OR_END:
            if (jg_is_ws(c)) {
                if (f->ws_run >= QMX_JSON_MAX_WS_RUN) return 0;
                f->ws_run++;
                return 1;
            }
            f->ws_run = 0u;
            if (c == '"') { f->str_is_key = 1u; f->utf8_rem = 0u; f->state = JS_STR; return 1; }
            if (c == '}') {
                if (f->depth == 0u || f->stack[f->depth - 1u] != JCTX_OBJ) return 0;
                f->depth--;
                jg_finish_value(f);
                return 1;
            }
            return 0;

        case JS_OBJ_KEY_ONLY:
            if (jg_is_ws(c)) {
                if (f->ws_run >= QMX_JSON_MAX_WS_RUN) return 0;
                f->ws_run++;
                return 1;
            }
            f->ws_run = 0u;
            if (c == '"') { f->str_is_key = 1u; f->utf8_rem = 0u; f->state = JS_STR; return 1; }
            return 0;

        case JS_OBJ_COLON:
            if (jg_is_ws(c)) {
                if (f->ws_run >= QMX_JSON_MAX_WS_RUN) return 0;
                f->ws_run++;
                return 1;
            }
            f->ws_run = 0u;
            if (c == ':') { f->state = JS_VALUE; return 1; }
            return 0;

        case JS_OBJ_COMMA_OR_END:
            if (jg_is_ws(c)) {
                if (f->ws_run >= QMX_JSON_MAX_WS_RUN) return 0;
                f->ws_run++;
                return 1;
            }
            f->ws_run = 0u;
            if (c == ',') { f->state = JS_OBJ_KEY_ONLY; return 1; }
            if (c == '}') {
                if (f->depth == 0u || f->stack[f->depth - 1u] != JCTX_OBJ) return 0;
                f->depth--;
                jg_finish_value(f);
                return 1;
            }
            return 0;

        case JS_ARR_COMMA_OR_END:
            if (jg_is_ws(c)) {
                if (f->ws_run >= QMX_JSON_MAX_WS_RUN) return 0;
                f->ws_run++;
                return 1;
            }
            f->ws_run = 0u;
            if (c == ',') { f->state = JS_VALUE; return 1; }
            if (c == ']') {
                if (f->depth == 0u || f->stack[f->depth - 1u] != JCTX_ARR) return 0;
                f->depth--;
                jg_finish_value(f);
                return 1;
            }
            return 0;

        case JS_NUM_NEG:
            if (c == '0') { f->state = JS_NUM_ZERO; return 1; }
            if (c >= '1' && c <= '9') { f->state = JS_NUM_INT; return 1; }
            return 0;

        case JS_NUM_ZERO:
            if (c == '.') { f->state = JS_NUM_DOT; return 1; }
            if (c == 'e' || c == 'E') { f->state = JS_NUM_EXP_SIGN; return 1; }
            jg_finish_value(f);
            goto reprocess;

        case JS_NUM_INT:
            if (c >= '0' && c <= '9') return 1;
            if (c == '.') { f->state = JS_NUM_DOT; return 1; }
            if (c == 'e' || c == 'E') { f->state = JS_NUM_EXP_SIGN; return 1; }
            jg_finish_value(f);
            goto reprocess;

        case JS_NUM_DOT:
            if (c >= '0' && c <= '9') { f->state = JS_NUM_FRAC; return 1; }
            return 0;

        case JS_NUM_FRAC:
            if (c >= '0' && c <= '9') return 1;
            if (c == 'e' || c == 'E') { f->state = JS_NUM_EXP_SIGN; return 1; }
            jg_finish_value(f);
            goto reprocess;

        case JS_NUM_EXP_SIGN:
            if (c == '+' || c == '-') { f->state = JS_NUM_EXP_DIGIT; return 1; }
            if (c >= '0' && c <= '9') { f->state = JS_NUM_EXP; return 1; }
            return 0;

        case JS_NUM_EXP_DIGIT:
            if (c >= '0' && c <= '9') { f->state = JS_NUM_EXP; return 1; }
            return 0;

        case JS_NUM_EXP:
            if (c >= '0' && c <= '9') return 1;
            jg_finish_value(f);
            goto reprocess;

        case JS_LIT_T1: if (c == 'r') { f->state = JS_LIT_T2; return 1; } return 0;
        case JS_LIT_T2: if (c == 'u') { f->state = JS_LIT_T3; return 1; } return 0;
        case JS_LIT_T3: if (c == 'e') { jg_finish_value(f); return 1; } return 0;

        case JS_LIT_F1: if (c == 'a') { f->state = JS_LIT_F2; return 1; } return 0;
        case JS_LIT_F2: if (c == 'l') { f->state = JS_LIT_F3; return 1; } return 0;
        case JS_LIT_F3: if (c == 's') { f->state = JS_LIT_F4; return 1; } return 0;
        case JS_LIT_F4: if (c == 'e') { jg_finish_value(f); return 1; } return 0;

        case JS_LIT_N1: if (c == 'u') { f->state = JS_LIT_N2; return 1; } return 0;
        case JS_LIT_N2: if (c == 'l') { f->state = JS_LIT_N3; return 1; } return 0;
        case JS_LIT_N3: if (c == 'l') { jg_finish_value(f); return 1; } return 0;

        case JS_DONE:
            if (jg_is_ws(c) && f->ws_run < 4u) {
                f->ws_run++;
                return 1;
            }
            return 0;

        default:
            return 0;
    }
}

static int jg_fsm_feed_str(JsonFsm *f, const char *s) {
    if (!s || s[0] == '\0') return 0;
    for (const unsigned char *p = (const unsigned char *)s; *p != '\0'; p++) {
        if (!jg_fsm_step_byte(f, *p)) return 0;
    }
    return 1;
}

static const char *jg_tok_piece(const QmxTokenizer *tok, uint32_t id, char byte_buf[2]) {
    if (!tok || !tok->string_pool || !tok->vocab_offsets || id >= tok->header.vocab_size) return "";
    const char *p = tok->string_pool + tok->vocab_offsets[id];
    if (p[0] == '<' && p[1] == '0' && (p[2] == 'x' || p[2] == 'X') &&
        p[5] == '>' && p[6] == '\0') {
        int hi = jg_hex_val(p[3]);
        int lo = jg_hex_val(p[4]);
        if (hi >= 0 && lo >= 0) {
            byte_buf[0] = (char)((hi << 4) | lo);
            byte_buf[1] = '\0';
            return byte_buf;
        }
    }
    return p;
}

static int jg_is_special_id(const QmxTokenizer *tok, int32_t id) {
    uint32_t n = tok->special_count;
    if (n == 0u || id < tok->special_ids[0] || id > tok->special_ids[n - 1u]) return 0;
    uint32_t lo = 0u, hi = n;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1u);
        int32_t v = tok->special_ids[mid];
        if (v == id) return 1;
        if (v < id) lo = mid + 1u;
        else hi = mid;
    }
    return 0;
}

/* 0 = normal text token, 1 = non-stop special token, 2 = stop token */
static int jg_classify_token(const QmxTokenizer *tok, uint32_t id, const char *raw_piece) {
    int32_t sid = (int32_t)id;
    if (sid == tok->header.eos_id || (tok->header.eot_id >= 0 && sid == tok->header.eot_id)) {
        return 2;
    }
    if (sid == tok->header.bos_id) {
        return 1;
    }
    if (jg_is_special_id(tok, sid)) {
        if (strcmp(raw_piece, "<|eot_id|>") == 0 ||
            strcmp(raw_piece, "<|im_end|>") == 0 ||
            strcmp(raw_piece, "<|endoftext|>") == 0 ||
            strcmp(raw_piece, "<end_of_turn>") == 0 ||
            strcmp(raw_piece, "<|end|>") == 0 ||
            strcmp(raw_piece, "</s>") == 0) {
            return 2;
        }
        return 1;
    }
    return 0;
}

static void jg_filter_logits(float *logits, uint32_t vocab_size,
                             const int *recent, int recent_cnt, void *ctx) {
    QmxJsonGrammarState *st = (QmxJsonGrammarState *)ctx;
    if (!st || !st->tok || !logits || vocab_size == 0u) return;
    st->calls++;

    if (!st->started) {
        st->started = 1;
    } else if (recent != NULL && recent_cnt > 0) {
        int prev_id = recent[recent_cnt - 1];
        if (prev_id >= 0 && (uint32_t)prev_id < st->tok->header.vocab_size) {
            char bbuf[2];
            const char *raw = st->tok->string_pool + st->tok->vocab_offsets[(uint32_t)prev_id];
            if (jg_classify_token(st->tok, (uint32_t)prev_id, raw) == 0) {
                const char *piece = jg_tok_piece(st->tok, (uint32_t)prev_id, bbuf);
                (void)jg_fsm_feed_str(&st->fsm, piece);
            }
        }
    }

    const QmxTokenizer *tok = st->tok;
    uint32_t lim = vocab_size;
    if (tok->header.vocab_size < lim) lim = tok->header.vocab_size;
    const uint32_t *offsets = tok->vocab_offsets;
    const char     *pool    = tok->string_pool;
    int32_t         eos_id  = tok->header.eos_id;
    int32_t         eot_id  = tok->header.eot_id;
    int32_t         bos_id  = tok->header.bos_id;
    uint32_t        sp_cnt  = tok->special_count;
    int32_t         sp_min  = (sp_cnt > 0u) ? tok->special_ids[0] : 0;
    int32_t         sp_max  = (sp_cnt > 0u) ? tok->special_ids[sp_cnt - 1u] : -1;

    int can_stop = jg_fsm_is_complete(&st->fsm);
    int only_stop = (st->fsm.state == JS_DONE);
    int32_t fallback_eos = (eot_id >= 0 && (uint32_t)eot_id < lim)
                         ? eot_id
                         : ((eos_id >= 0 && (uint32_t)eos_id < lim) ? eos_id : -1);
    float saved_eos = (fallback_eos >= 0) ? logits[fallback_eos] : 0.0f;

    /* Fast path: JSON уже полностью закрыт — оставляем только стоп-токены */
    if (only_stop) {
        uint32_t stop_ids[64];
        float    stop_vals[64];
        uint32_t n_stop = 0u;

        if (eos_id >= 0 && (uint32_t)eos_id < lim && logits[eos_id] > -1e20f) {
            stop_ids[n_stop]   = (uint32_t)eos_id;
            stop_vals[n_stop++] = logits[eos_id];
        }
        if (eot_id >= 0 && (uint32_t)eot_id < lim && eot_id != eos_id && logits[eot_id] > -1e20f) {
            stop_ids[n_stop]   = (uint32_t)eot_id;
            stop_vals[n_stop++] = logits[eot_id];
        }
        for (uint32_t k = 0u; k < sp_cnt && n_stop < 64u; k++) {
            int32_t sid = tok->special_ids[k];
            if (sid < 0 || (uint32_t)sid >= lim || sid == eos_id || sid == eot_id) continue;
            if (logits[sid] <= -1e20f) continue;
            if (jg_classify_token(tok, (uint32_t)sid, pool + offsets[(uint32_t)sid]) == 2) {
                stop_ids[n_stop]   = (uint32_t)sid;
                stop_vals[n_stop++] = logits[sid];
            }
        }

        for (uint32_t i = 0u; i < vocab_size; i++) {
            logits[i] = -1e30f;
        }
        for (uint32_t k = 0u; k < n_stop; k++) {
            logits[stop_ids[k]] = stop_vals[k];
        }
        if (n_stop == 0u && fallback_eos >= 0) {
            logits[fallback_eos] = saved_eos;
        }
        return;
    }

    /* Предвычисление 256-битной маски допустимых первых байтов (1..255) */
    uint64_t allow_b0[4] = { 0u, 0u, 0u, 0u };
    for (uint32_t b = 1u; b < 256u; b++) {
        JsonFsm probe = st->fsm;
        if (jg_fsm_step_byte(&probe, (unsigned char)b)) {
            allow_b0[b >> 6u] |= (1ULL << (b & 63u));
        }
    }
    int in_plain_str = (st->fsm.state == JS_STR && st->fsm.utf8_rem == 0u);

    uint32_t allowed = 0u;
    for (uint32_t i = 0u; i < lim; i++) {
        if (logits[i] <= -1e20f) continue;

        int32_t sid = (int32_t)i;
        if (sid == eos_id || sid == eot_id || sid == bos_id ||
            (sp_cnt > 0u && sid >= sp_min && sid <= sp_max)) {
            const char *raw_sp = pool + offsets[i];
            int cls = jg_classify_token(tok, i, raw_sp);
            if (cls == 2) {
                if (can_stop) {
                    allowed++;
                } else {
                    logits[i] = -1e30f;
                }
                continue;
            }
            if (cls == 1) {
                logits[i] = -1e30f;
                continue;
            }
        }

        const char *raw = pool + offsets[i];
        char bbuf[2];
        const char *piece = (raw[0] == '<') ? jg_tok_piece(tok, i, bbuf) : raw;
        unsigned char b0 = (unsigned char)piece[0];
        if (b0 == 0u || (((allow_b0[b0 >> 6u] >> (b0 & 63u)) & 1ULL) == 0ULL)) {
            logits[i] = -1e30f;
            continue;
        }
        if (piece[1] == '\0') {
            allowed++;
            continue;
        }

        if (in_plain_str) {
            const unsigned char *p = (const unsigned char *)piece;
            while (*p >= 0x20u && *p <= 0x7Eu && *p != '"' && *p != '\\') {
                p++;
            }
            if (*p == '\0') {
                allowed++;
                continue;
            }
            JsonFsm probe = st->fsm;
            if (jg_fsm_feed_str(&probe, (const char *)p)) {
                allowed++;
            } else {
                logits[i] = -1e30f;
            }
            continue;
        }

        JsonFsm probe = st->fsm;
        if (jg_fsm_feed_str(&probe, piece)) {
            allowed++;
        } else {
            logits[i] = -1e30f;
        }
    }
    for (uint32_t i = lim; i < vocab_size; i++) {
        logits[i] = -1e30f;
    }

    if (allowed == 0u && fallback_eos >= 0) {
        logits[fallback_eos] = saved_eos;
    }
}

static void jg_destroy(void *ctx) {
    QmxJsonGrammarState *st = (QmxJsonGrammarState *)ctx;
    if (st) {
        uint8_t rm = st->fsm.root_mode;
        memset(st, 0, sizeof(*st));
        jg_fsm_reset(&st->fsm, rm);
    }
}

static QmxPluginDesc g_jg_desc = {
    QMX_PLUGIN_ABI_VERSION,
    (uint32_t)sizeof(QmxPluginDesc),
    QMX_PLUGIN_SAMPLER,
    "json_grammar",
    "1.4a",
    &g_jg_state,
    jg_destroy,
    { .sampler = { jg_filter_logits } }
};

void qmx_plugin_json_grammar_init(const QmxTokenizer *tok) {
    memset(&g_jg_state, 0, sizeof(g_jg_state));
    g_jg_state.tok = tok;
    jg_fsm_reset(&g_jg_state.fsm, QMX_JSON_ROOT_CONTAINER);
}

void qmx_plugin_json_grammar_reset(void) {
    uint8_t rm = g_jg_state.fsm.root_mode;
    jg_fsm_reset(&g_jg_state.fsm, rm);
    g_jg_state.started = 0;
}

void qmx_plugin_json_grammar_set_root_mode(int mode) {
    uint8_t rm = (mode == QMX_JSON_ROOT_ANY) ? QMX_JSON_ROOT_ANY
               : ((mode == QMX_JSON_ROOT_OBJECT) ? QMX_JSON_ROOT_OBJECT : QMX_JSON_ROOT_CONTAINER);
    g_jg_state.fsm.root_mode = rm;
    if (!g_jg_state.started) {
        jg_fsm_reset(&g_jg_state.fsm, rm);
    }
}

int qmx_plugin_json_grammar_advance_token(int token_id) {
    if (!g_jg_state.tok || token_id < 0 || (uint32_t)token_id >= g_jg_state.tok->header.vocab_size) {
        return 0;
    }
    char bbuf[2];
    const char *raw = g_jg_state.tok->string_pool + g_jg_state.tok->vocab_offsets[(uint32_t)token_id];
    if (jg_classify_token(g_jg_state.tok, (uint32_t)token_id, raw) != 0) return 0;
    const char *piece = jg_tok_piece(g_jg_state.tok, (uint32_t)token_id, bbuf);
    return jg_fsm_feed_str(&g_jg_state.fsm, piece);
}

int qmx_plugin_json_grammar_validate_text(const char *json_text, int root_mode) {
    if (!json_text || json_text[0] == '\0') return 0;
    JsonFsm f;
    uint8_t rm = (root_mode == QMX_JSON_ROOT_ANY) ? QMX_JSON_ROOT_ANY
               : ((root_mode == QMX_JSON_ROOT_OBJECT) ? QMX_JSON_ROOT_OBJECT : QMX_JSON_ROOT_CONTAINER);
    jg_fsm_reset(&f, rm);
    if (!jg_fsm_feed_str(&f, json_text)) return 0;
    return jg_fsm_is_complete(&f);
}

int qmx_plugin_json_grammar_is_complete(void) {
    return jg_fsm_is_complete(&g_jg_state.fsm);
}

uint64_t qmx_plugin_json_grammar_calls(void) {
    return g_jg_state.calls;
}

const QmxPluginDesc *qmx_plugin_json_grammar_desc(void) {
    return &g_jg_desc;
}

#ifdef QMX_PLUGIN_SHARED
QMX_PLUGIN_EXPORT const QmxPluginDesc *qmx_plugin_entry(uint32_t host_abi_version) {
    if (host_abi_version != QMX_PLUGIN_ABI_VERSION) return NULL;
    qmx_plugin_json_grammar_init(NULL);
    return &g_jg_desc;
}
#endif
