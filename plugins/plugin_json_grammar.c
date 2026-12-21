/*
 * Copyright 2026 1WhiteFox
 * SPDX-License-Identifier: Apache-2.0
 */

#include "qmx_plugin_json_grammar.h"
#include <stdint.h>
#include <string.h>

#define QMX_JSON_MAX_DEPTH  32u
#define QMX_JSON_MAX_WS_RUN 16u

#define QMX_JS_MAX_NODES    64u
#define QMX_JS_MAX_PROPS    32u
#define QMX_JS_MAX_ENUMS    32u
#define QMX_JS_POOL_CAP     8192u
#define QMX_JS_MATCH_CAP    64u
#define JS_NODE_ANY         0xFFu

#define JTYPE_OBJECT        (1u << 0)
#define JTYPE_ARRAY         (1u << 1)
#define JTYPE_STRING        (1u << 2)
#define JTYPE_NUMBER        (1u << 3)
#define JTYPE_INTEGER       (1u << 4)
#define JTYPE_BOOLEAN       (1u << 5)
#define JTYPE_NULL          (1u << 6)
#define JTYPE_ANY           0x7Fu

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
    JS_ENUM,
    JS_DONE
} JsonState;

typedef struct {
    uint8_t  type_mask;
    uint8_t  additional_props;
    uint8_t  items_node;
    uint8_t  prop_count;
    uint8_t  enum_count;
    uint32_t required_mask;
    uint16_t prop_off[QMX_JS_MAX_PROPS];
    uint8_t  prop_len[QMX_JS_MAX_PROPS];
    uint8_t  prop_node[QMX_JS_MAX_PROPS];
    uint16_t enum_off[QMX_JS_MAX_ENUMS];
    uint8_t  enum_len[QMX_JS_MAX_ENUMS];
    uint8_t  enum_is_str[QMX_JS_MAX_ENUMS];
} JsonSchemaNode;

typedef struct {
    int            active;
    uint8_t        node_count;
    uint16_t       pool_used;
    JsonSchemaNode nodes[QMX_JS_MAX_NODES];
    char           pool[QMX_JS_POOL_CAP];
} JsonSchema;

typedef struct {
    uint8_t  state;
    uint8_t  depth;
    uint8_t  str_is_key;
    uint8_t  utf8_rem;
    uint8_t  ws_run;
    uint8_t  root_mode;
    uint8_t  cur_node;
    uint8_t  pending_prop;
    uint8_t  match_len;
    uint8_t  match_overflow;
    uint8_t  stack_kind[QMX_JSON_MAX_DEPTH];
    uint8_t  stack_node[QMX_JSON_MAX_DEPTH];
    uint32_t stack_seen[QMX_JSON_MAX_DEPTH];
    char     match_buf[QMX_JS_MATCH_CAP];
} JsonFsm;

typedef struct {
    const QmxTokenizer *tok;
    JsonFsm             fsm;
    JsonSchema          schema;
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

static uint32_t jg_props_mask(uint8_t count) {
    if (count == 0u) return 0u;
    if (count >= 32u) return 0xFFFFFFFFu;
    return (1u << count) - 1u;
}

/* ============================================================================
 * Minimal self-contained JSON Schema parser (0 malloc, compiles into JsonSchema)
 * ============================================================================ */

static const char *js_skip_ws(const char *p, const char *end) {
    while (p < end && jg_is_ws((unsigned char)*p)) p++;
    return p;
}

static const char *js_skip_value(const char *p, const char *end) {
    p = js_skip_ws(p, end);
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
                p = js_skip_value(p, end);
                if (!p) return NULL;
                continue;
            }
            if (*p == open_c) depth++;
            else if (*p == close_c) depth--;
            p++;
        }
        return (depth == 0) ? p : NULL;
    }
    const char *start = p;
    while (p < end && *p != ',' && *p != '}' && *p != ']' && !jg_is_ws((unsigned char)*p)) {
        p++;
    }
    return (p > start) ? p : NULL;
}

static const char *js_raw_string_inner(const char *p, const char *end,
                                       const char **out_inner, size_t *out_len) {
    p = js_skip_ws(p, end);
    if (p >= end || *p != '"') return NULL;
    const char *start = p + 1;
    const char *ve = js_skip_value(p, end);
    if (!ve || ve < start + 1) return NULL;
    *out_inner = start;
    *out_len   = (size_t)((ve - 1) - start);
    return ve;
}

static int js_str_eq(const char *s, size_t len, const char *lit) {
    size_t l = strlen(lit);
    return (len == l && memcmp(s, lit, l) == 0);
}

static int js_pool_add(JsonSchema *sc, const char *s, size_t len, uint16_t *out_off, uint8_t *out_len) {
    if (len == 0u || len >= QMX_JS_MATCH_CAP) return -1;
    if ((size_t)sc->pool_used + len > QMX_JS_POOL_CAP) return -1;
    *out_off = sc->pool_used;
    *out_len = (uint8_t)len;
    memcpy(sc->pool + sc->pool_used, s, len);
    sc->pool_used = (uint16_t)(sc->pool_used + len);
    return 0;
}

static uint8_t js_type_name_bit(const char *s, size_t len) {
    if (js_str_eq(s, len, "object"))  return JTYPE_OBJECT;
    if (js_str_eq(s, len, "array"))   return JTYPE_ARRAY;
    if (js_str_eq(s, len, "string"))  return JTYPE_STRING;
    if (js_str_eq(s, len, "number"))  return JTYPE_NUMBER;
    if (js_str_eq(s, len, "integer")) return JTYPE_INTEGER;
    if (js_str_eq(s, len, "boolean")) return JTYPE_BOOLEAN;
    if (js_str_eq(s, len, "null"))    return JTYPE_NULL;
    return 0u;
}

static int js_add_enum_item(JsonSchema *sc, JsonSchemaNode *nd, const char *vstart, const char *vend) {
    while (vstart < vend && jg_is_ws((unsigned char)*vstart)) vstart++;
    while (vend > vstart && jg_is_ws((unsigned char)vend[-1])) vend--;
    size_t vlen = (size_t)(vend - vstart);
    if (vlen == 0u || vlen >= QMX_JS_MATCH_CAP) return -1;
    if (nd->enum_count >= QMX_JS_MAX_ENUMS) return -1;
    /* Only scalar enum literals (string, number, boolean, null) */
    if (*vstart == '{' || *vstart == '[') return -1;

    uint16_t off = 0u;
    uint8_t  len = 0u;
    if (js_pool_add(sc, vstart, vlen, &off, &len) != 0) return -1;
    uint8_t idx = nd->enum_count++;
    nd->enum_off[idx]    = off;
    nd->enum_len[idx]    = len;
    nd->enum_is_str[idx] = (*vstart == '"') ? 1u : 0u;
    return 0;
}

static int js_parse_node(JsonSchema *sc, const char *p, const char *end,
                         int strict_objects, int depth, uint8_t *out_idx) {
    if (depth >= (int)QMX_JSON_MAX_DEPTH || sc->node_count >= QMX_JS_MAX_NODES) return -1;
    p = js_skip_ws(p, end);
    if (p >= end || *p != '{') return -1;
    const char *obj_end = js_skip_value(p, end);
    if (!obj_end) return -1;

    uint8_t nidx = sc->node_count++;
    JsonSchemaNode *nd = &sc->nodes[nidx];
    memset(nd, 0, sizeof(*nd));
    nd->type_mask        = JTYPE_ANY;
    nd->additional_props = strict_objects ? 0u : 1u;
    nd->items_node       = JS_NODE_ANY;

    int explicit_type = 0;
    int explicit_addl = 0;
    const char *req_start = NULL;
    const char *req_end   = NULL;

    const char *cur = p + 1;
    const char *inner_end = obj_end - 1;
    while (cur < inner_end) {
        cur = js_skip_ws(cur, inner_end);
        if (cur >= inner_end) break;
        if (*cur == ',') { cur++; continue; }

        const char *kstr = NULL;
        size_t klen = 0u;
        const char *after_k = js_raw_string_inner(cur, inner_end, &kstr, &klen);
        if (!after_k) return -1;
        cur = js_skip_ws(after_k, inner_end);
        if (cur >= inner_end || *cur != ':') return -1;
        cur = js_skip_ws(cur + 1, inner_end);
        const char *val_end = js_skip_value(cur, inner_end);
        if (!val_end) return -1;

        if (js_str_eq(kstr, klen, "type")) {
            if (*cur == '"') {
                const char *ts = NULL;
                size_t tl = 0u;
                if (!js_raw_string_inner(cur, val_end, &ts, &tl)) return -1;
                uint8_t bit = js_type_name_bit(ts, tl);
                if (bit == 0u) return -1;
                nd->type_mask = bit;
                explicit_type = 1;
            } else if (*cur == '[') {
                uint8_t mask = 0u;
                const char *ap = cur + 1;
                const char *aend = val_end - 1;
                while (ap < aend) {
                    ap = js_skip_ws(ap, aend);
                    if (ap >= aend) break;
                    if (*ap == ',') { ap++; continue; }
                    const char *ts = NULL;
                    size_t tl = 0u;
                    ap = js_raw_string_inner(ap, aend, &ts, &tl);
                    if (!ap) return -1;
                    uint8_t bit = js_type_name_bit(ts, tl);
                    if (bit == 0u) return -1;
                    mask |= bit;
                }
                if (mask == 0u) return -1;
                nd->type_mask = mask;
                explicit_type = 1;
            } else {
                return -1;
            }
        } else if (js_str_eq(kstr, klen, "properties")) {
            if (*cur != '{') return -1;
            if (!explicit_type) nd->type_mask = JTYPE_OBJECT;
            const char *pp = cur + 1;
            const char *pend = val_end - 1;
            while (pp < pend) {
                pp = js_skip_ws(pp, pend);
                if (pp >= pend) break;
                if (*pp == ',') { pp++; continue; }
                const char *pname = NULL;
                size_t plen = 0u;
                pp = js_raw_string_inner(pp, pend, &pname, &plen);
                if (!pp) return -1;
                pp = js_skip_ws(pp, pend);
                if (pp >= pend || *pp != ':') return -1;
                pp = js_skip_ws(pp + 1, pend);
                const char *pval_end = js_skip_value(pp, pend);
                if (!pval_end) return -1;
                if (nd->prop_count >= QMX_JS_MAX_PROPS) return -1;

                uint8_t child_idx = JS_NODE_ANY;
                if (js_parse_node(sc, pp, pval_end, strict_objects, depth + 1, &child_idx) != 0) {
                    return -1;
                }
                /* Re-fetch nd pointer (same static array, safe) */
                nd = &sc->nodes[nidx];
                uint16_t poff = 0u;
                uint8_t  pl8  = 0u;
                if (js_pool_add(sc, pname, plen, &poff, &pl8) != 0) return -1;
                uint8_t pidx = nd->prop_count++;
                nd->prop_off[pidx]  = poff;
                nd->prop_len[pidx]  = pl8;
                nd->prop_node[pidx] = child_idx;
                pp = pval_end;
            }
        } else if (js_str_eq(kstr, klen, "required")) {
            if (*cur != '[') return -1;
            req_start = cur + 1;
            req_end   = val_end - 1;
        } else if (js_str_eq(kstr, klen, "additionalProperties")) {
            explicit_addl = 1;
            if ((size_t)(val_end - cur) >= 5u && memcmp(cur, "false", 5u) == 0) {
                nd->additional_props = 0u;
            } else if ((size_t)(val_end - cur) >= 4u && memcmp(cur, "true", 4u) == 0) {
                nd->additional_props = 1u;
            } else if (*cur == '{') {
                nd->additional_props = 1u;
            } else {
                return -1;
            }
        } else if (js_str_eq(kstr, klen, "items")) {
            if (*cur != '{') return -1;
            if (!explicit_type) nd->type_mask = JTYPE_ARRAY;
            uint8_t item_idx = JS_NODE_ANY;
            if (js_parse_node(sc, cur, val_end, strict_objects, depth + 1, &item_idx) != 0) {
                return -1;
            }
            nd = &sc->nodes[nidx];
            nd->items_node = item_idx;
        } else if (js_str_eq(kstr, klen, "enum")) {
            if (*cur != '[') return -1;
            const char *ep = cur + 1;
            const char *eend = val_end - 1;
            while (ep < eend) {
                ep = js_skip_ws(ep, eend);
                if (ep >= eend) break;
                if (*ep == ',') { ep++; continue; }
                const char *ev_end = js_skip_value(ep, eend);
                if (!ev_end) return -1;
                if (js_add_enum_item(sc, nd, ep, ev_end) != 0) return -1;
                ep = ev_end;
            }
            if (nd->enum_count == 0u) return -1;
        } else if (js_str_eq(kstr, klen, "const")) {
            if (js_add_enum_item(sc, nd, cur, val_end) != 0) return -1;
        }

        cur = val_end;
    }

    /* Resolve required[] after properties have been parsed */
    if (req_start && req_end) {
        const char *rp = req_start;
        while (rp < req_end) {
            rp = js_skip_ws(rp, req_end);
            if (rp >= req_end) break;
            if (*rp == ',') { rp++; continue; }
            const char *rname = NULL;
            size_t rlen = 0u;
            rp = js_raw_string_inner(rp, req_end, &rname, &rlen);
            if (!rp) return -1;
            int found = -1;
            for (uint8_t k = 0u; k < nd->prop_count; k++) {
                if ((size_t)nd->prop_len[k] == rlen &&
                    memcmp(sc->pool + nd->prop_off[k], rname, rlen) == 0) {
                    found = (int)k;
                    break;
                }
            }
            if (found < 0) {
                /* Required key not in properties: synthesize an unconstrained property slot */
                if (nd->prop_count >= QMX_JS_MAX_PROPS) return -1;
                uint16_t poff = 0u;
                uint8_t  pl8  = 0u;
                if (js_pool_add(sc, rname, rlen, &poff, &pl8) != 0) return -1;
                found = (int)nd->prop_count++;
                nd->prop_off[found]  = poff;
                nd->prop_len[found]  = pl8;
                nd->prop_node[found] = JS_NODE_ANY;
            }
            nd->required_mask |= (1u << (uint32_t)found);
        }
    }

    if (!explicit_addl && nd->prop_count == 0u) {
        /* Free-form object without properties allows arbitrary keys */
        nd->additional_props = 1u;
    }

    *out_idx = nidx;
    return 0;
}

static int jg_schema_parse(JsonSchema *sc, const char *schema_json, int strict_objects) {
    memset(sc, 0, sizeof(*sc));
    if (!schema_json || schema_json[0] == '\0') return -1;
    const char *end = schema_json + strlen(schema_json);
    const char *p = js_skip_ws(schema_json, end);
    const char *obj_end = js_skip_value(p, end);
    if (!obj_end) return -1;
    const char *trail = js_skip_ws(obj_end, end);
    if (trail != end) return -1;

    uint8_t root_idx = JS_NODE_ANY;
    if (js_parse_node(sc, p, obj_end, strict_objects, 0, &root_idx) != 0 || root_idx != 0u) {
        memset(sc, 0, sizeof(*sc));
        return -1;
    }
    sc->active = 1;
    return 0;
}

/* ============================================================================
 * Schema-aware JSON PDA
 * ============================================================================ */

static const JsonSchemaNode *jg_get_node(const JsonSchema *sc, uint8_t idx) {
    if (!sc || !sc->active || idx == JS_NODE_ANY || idx >= sc->node_count) return NULL;
    return &sc->nodes[idx];
}

static const JsonSchemaNode *jg_parent_obj_node(const JsonFsm *f, const JsonSchema *sc) {
    if (!sc || !sc->active || f->depth == 0u) return NULL;
    if (f->stack_kind[f->depth - 1u] != JCTX_OBJ) return NULL;
    return jg_get_node(sc, f->stack_node[f->depth - 1u]);
}

static int jg_enum_exact(const JsonSchema *sc, const JsonSchemaNode *nd, const char *buf, uint8_t len) {
    for (uint8_t i = 0u; i < nd->enum_count; i++) {
        if (nd->enum_len[i] == len && memcmp(sc->pool + nd->enum_off[i], buf, len) == 0) {
            return (int)i;
        }
    }
    return -1;
}

static int jg_enum_has_prefix(const JsonSchema *sc, const JsonSchemaNode *nd,
                              const char *buf, uint8_t len, unsigned char next_c,
                              int *out_exact_idx, int *out_has_longer) {
    int matched = 0;
    *out_exact_idx  = -1;
    *out_has_longer = 0;
    for (uint8_t i = 0u; i < nd->enum_count; i++) {
        uint8_t elen = nd->enum_len[i];
        if (elen < (uint8_t)(len + 1u)) continue;
        const char *es = sc->pool + nd->enum_off[i];
        if (len > 0u && memcmp(es, buf, len) != 0) continue;
        if ((unsigned char)es[len] != next_c) continue;
        matched = 1;
        if (elen == (uint8_t)(len + 1u)) {
            *out_exact_idx = (int)i;
        } else {
            *out_has_longer = 1;
        }
    }
    return matched;
}

static int jg_prop_has_prefix(const JsonSchema *sc, const JsonSchemaNode *pnd,
                              uint32_t seen_mask, const char *buf, uint8_t len, unsigned char next_c) {
    for (uint8_t k = 0u; k < pnd->prop_count; k++) {
        if ((seen_mask & (1u << k)) != 0u) continue;
        if (pnd->prop_len[k] < (uint8_t)(len + 1u)) continue;
        const char *ps = sc->pool + pnd->prop_off[k];
        if (len > 0u && memcmp(ps, buf, len) != 0) continue;
        if ((unsigned char)ps[len] == next_c) return 1;
    }
    return 0;
}

static int jg_prop_find_exact(const JsonSchema *sc, const JsonSchemaNode *pnd,
                              const char *buf, uint8_t len) {
    for (uint8_t k = 0u; k < pnd->prop_count; k++) {
        if (pnd->prop_len[k] == len && memcmp(sc->pool + pnd->prop_off[k], buf, len) == 0) {
            return (int)k;
        }
    }
    return -1;
}

static void jg_fsm_reset(JsonFsm *f, uint8_t root_mode, const JsonSchema *sc) {
    memset(f, 0, sizeof(*f));
    f->state        = JS_VALUE;
    f->root_mode    = root_mode;
    f->cur_node     = (sc && sc->active) ? 0u : JS_NODE_ANY;
    f->pending_prop = 0xFFu;
}

static void jg_finish_value(JsonFsm *f) {
    f->ws_run         = 0u;
    f->match_len      = 0u;
    f->match_overflow = 0u;
    if (f->depth == 0u) {
        f->state = JS_DONE;
    } else if (f->stack_kind[f->depth - 1u] == JCTX_OBJ) {
        f->state = JS_OBJ_COMMA_OR_END;
    } else {
        f->state = JS_ARR_COMMA_OR_END;
    }
}

static int jg_fsm_is_complete(const JsonFsm *f, const JsonSchema *sc) {
    if (f->state == JS_DONE) return 1;
    if (f->depth == 0u) {
        if (f->state == JS_NUM_ZERO || f->state == JS_NUM_INT ||
            f->state == JS_NUM_FRAC || f->state == JS_NUM_EXP) {
            return 1;
        }
        if (f->state == JS_ENUM) {
            const JsonSchemaNode *nd = jg_get_node(sc, f->cur_node);
            if (nd && jg_enum_exact(sc, nd, f->match_buf, f->match_len) >= 0) {
                return 1;
            }
        }
    }
    return 0;
}

static int jg_fsm_step_byte(JsonFsm *f, const JsonSchema *sc, unsigned char c) {
reprocess:
    switch (f->state) {
        case JS_STR: {
            const JsonSchemaNode *pnd = f->str_is_key ? jg_parent_obj_node(f, sc) : NULL;
            if (pnd != NULL && !pnd->additional_props) {
                uint32_t seen = f->stack_seen[f->depth - 1u];
                if (c == '"') {
                    int k = jg_prop_find_exact(sc, pnd, f->match_buf, f->match_len);
                    if (k < 0 || (seen & (1u << (uint32_t)k)) != 0u) return 0;
                    f->stack_seen[f->depth - 1u] |= (1u << (uint32_t)k);
                    f->pending_prop = (uint8_t)k;
                    f->str_is_key   = 0u;
                    f->ws_run       = 0u;
                    f->match_len    = 0u;
                    f->state        = JS_OBJ_COLON;
                    return 1;
                }
                if (f->match_len >= QMX_JS_MATCH_CAP - 1u) return 0;
                if (!jg_prop_has_prefix(sc, pnd, seen, f->match_buf, f->match_len, c)) return 0;
                f->match_buf[f->match_len++] = (char)c;
                return 1;
            }

            if (f->utf8_rem > 0u) {
                if ((c & 0xC0u) != 0x80u) return 0;
                if (f->str_is_key && pnd != NULL) {
                    if (f->match_len < QMX_JS_MATCH_CAP - 1u) f->match_buf[f->match_len++] = (char)c;
                    else f->match_overflow = 1u;
                }
                f->utf8_rem--;
                return 1;
            }
            if (c == '"') {
                if (f->str_is_key) {
                    f->pending_prop = 0xFFu;
                    if (pnd != NULL && !f->match_overflow) {
                        int k = jg_prop_find_exact(sc, pnd, f->match_buf, f->match_len);
                        if (k >= 0) {
                            uint32_t bit = 1u << (uint32_t)k;
                            if ((f->stack_seen[f->depth - 1u] & bit) != 0u) return 0;
                            f->stack_seen[f->depth - 1u] |= bit;
                            f->pending_prop = (uint8_t)k;
                        }
                    }
                    f->str_is_key     = 0u;
                    f->ws_run         = 0u;
                    f->match_len      = 0u;
                    f->match_overflow = 0u;
                    f->state          = JS_OBJ_COLON;
                } else {
                    jg_finish_value(f);
                }
                return 1;
            }
            if (c == '\\') {
                if (f->str_is_key && pnd != NULL) f->match_overflow = 1u;
                f->state = JS_STR_ESC;
                return 1;
            }
            if (c >= 0x20u && c <= 0x7Eu) {
                if (f->str_is_key && pnd != NULL) {
                    if (f->match_len < QMX_JS_MATCH_CAP - 1u) f->match_buf[f->match_len++] = (char)c;
                    else f->match_overflow = 1u;
                }
                return 1;
            }
            if (c >= 0xC2u && c <= 0xDFu) {
                f->utf8_rem = 1u;
                if (f->str_is_key && pnd != NULL) {
                    if (f->match_len < QMX_JS_MATCH_CAP - 1u) f->match_buf[f->match_len++] = (char)c;
                    else f->match_overflow = 1u;
                }
                return 1;
            }
            if (c >= 0xE0u && c <= 0xEFu) {
                f->utf8_rem = 2u;
                if (f->str_is_key && pnd != NULL) {
                    if (f->match_len < QMX_JS_MATCH_CAP - 1u) f->match_buf[f->match_len++] = (char)c;
                    else f->match_overflow = 1u;
                }
                return 1;
            }
            if (c >= 0xF0u && c <= 0xF4u) {
                f->utf8_rem = 3u;
                if (f->str_is_key && pnd != NULL) {
                    if (f->match_len < QMX_JS_MATCH_CAP - 1u) f->match_buf[f->match_len++] = (char)c;
                    else f->match_overflow = 1u;
                }
                return 1;
            }
            return 0;
        }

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

        case JS_ENUM: {
            const JsonSchemaNode *nd = jg_get_node(sc, f->cur_node);
            if (!nd || nd->enum_count == 0u) return 0;
            int exact_idx = -1;
            int has_longer = 0;
            if (f->match_len < QMX_JS_MATCH_CAP - 1u &&
                jg_enum_has_prefix(sc, nd, f->match_buf, f->match_len, c, &exact_idx, &has_longer)) {
                f->match_buf[f->match_len++] = (char)c;
                if (exact_idx >= 0 && (!has_longer || nd->enum_is_str[exact_idx])) {
                    jg_finish_value(f);
                }
                return 1;
            }
            /* Non-prefix byte: if current buffer is already a complete non-string enum literal, finish & reprocess */
            int cur_exact = jg_enum_exact(sc, nd, f->match_buf, f->match_len);
            if (cur_exact >= 0 && !nd->enum_is_str[cur_exact]) {
                jg_finish_value(f);
                goto reprocess;
            }
            return 0;
        }

        case JS_VALUE:
        case JS_ARR_VAL_OR_END: {
            if (jg_is_ws(c)) {
                if (f->ws_run >= QMX_JSON_MAX_WS_RUN) return 0;
                f->ws_run++;
                return 1;
            }
            f->ws_run = 0u;
            if (f->state == JS_ARR_VAL_OR_END && c == ']') {
                if (f->depth == 0u || f->stack_kind[f->depth - 1u] != JCTX_ARR) return 0;
                f->depth--;
                jg_finish_value(f);
                return 1;
            }

            const JsonSchemaNode *nd = jg_get_node(sc, f->cur_node);
            if (nd && nd->enum_count > 0u) {
                int exact_idx = -1;
                int has_longer = 0;
                if (!jg_enum_has_prefix(sc, nd, "", 0u, c, &exact_idx, &has_longer)) return 0;
                f->match_buf[0] = (char)c;
                f->match_len    = 1u;
                f->state        = JS_ENUM;
                if (exact_idx >= 0 && !has_longer && !nd->enum_is_str[exact_idx]) {
                    jg_finish_value(f);
                }
                return 1;
            }

            uint8_t tmask = nd ? nd->type_mask : JTYPE_ANY;
            if (c == '{') {
                if ((tmask & JTYPE_OBJECT) == 0u) return 0;
                if (f->depth >= QMX_JSON_MAX_DEPTH) return 0;
                f->stack_kind[f->depth] = JCTX_OBJ;
                f->stack_node[f->depth] = f->cur_node;
                f->stack_seen[f->depth] = 0u;
                f->depth++;
                f->pending_prop = 0xFFu;
                f->state = JS_OBJ_KEY_OR_END;
                return 1;
            }
            if (c == '[') {
                if ((tmask & JTYPE_ARRAY) == 0u) return 0;
                if (!nd && f->depth == 0u && f->root_mode == QMX_JSON_ROOT_OBJECT) return 0;
                if (f->depth >= QMX_JSON_MAX_DEPTH) return 0;
                f->stack_kind[f->depth] = JCTX_ARR;
                f->stack_node[f->depth] = f->cur_node;
                f->stack_seen[f->depth] = 0u;
                f->depth++;
                f->cur_node = nd ? nd->items_node : JS_NODE_ANY;
                f->state = JS_ARR_VAL_OR_END;
                return 1;
            }
            if (!nd && f->depth == 0u && f->root_mode != QMX_JSON_ROOT_ANY) {
                return 0;
            }
            if (c == '"') {
                if ((tmask & JTYPE_STRING) == 0u) return 0;
                f->str_is_key = 0u; f->utf8_rem = 0u; f->state = JS_STR; return 1;
            }
            if (c == '-') {
                if ((tmask & (JTYPE_NUMBER | JTYPE_INTEGER)) == 0u) return 0;
                f->state = JS_NUM_NEG; return 1;
            }
            if (c == '0') {
                if ((tmask & (JTYPE_NUMBER | JTYPE_INTEGER)) == 0u) return 0;
                f->state = JS_NUM_ZERO; return 1;
            }
            if (c >= '1' && c <= '9') {
                if ((tmask & (JTYPE_NUMBER | JTYPE_INTEGER)) == 0u) return 0;
                f->state = JS_NUM_INT; return 1;
            }
            if (c == 't') {
                if ((tmask & JTYPE_BOOLEAN) == 0u) return 0;
                f->state = JS_LIT_T1; return 1;
            }
            if (c == 'f') {
                if ((tmask & JTYPE_BOOLEAN) == 0u) return 0;
                f->state = JS_LIT_F1; return 1;
            }
            if (c == 'n') {
                if ((tmask & JTYPE_NULL) == 0u) return 0;
                f->state = JS_LIT_N1; return 1;
            }
            return 0;
        }

        case JS_OBJ_KEY_OR_END: {
            if (jg_is_ws(c)) {
                if (f->ws_run >= QMX_JSON_MAX_WS_RUN) return 0;
                f->ws_run++;
                return 1;
            }
            f->ws_run = 0u;
            const JsonSchemaNode *pnd = jg_parent_obj_node(f, sc);
            if (c == '"') {
                if (pnd && !pnd->additional_props) {
                    uint32_t all_m = jg_props_mask(pnd->prop_count);
                    if ((f->stack_seen[f->depth - 1u] & all_m) == all_m) return 0;
                }
                f->str_is_key     = 1u;
                f->utf8_rem       = 0u;
                f->match_len      = 0u;
                f->match_overflow = 0u;
                f->state          = JS_STR;
                return 1;
            }
            if (c == '}') {
                if (f->depth == 0u || f->stack_kind[f->depth - 1u] != JCTX_OBJ) return 0;
                if (pnd && ((f->stack_seen[f->depth - 1u] & pnd->required_mask) != pnd->required_mask)) {
                    return 0;
                }
                f->depth--;
                jg_finish_value(f);
                return 1;
            }
            return 0;
        }

        case JS_OBJ_KEY_ONLY: {
            if (jg_is_ws(c)) {
                if (f->ws_run >= QMX_JSON_MAX_WS_RUN) return 0;
                f->ws_run++;
                return 1;
            }
            f->ws_run = 0u;
            if (c == '"') {
                const JsonSchemaNode *pnd = jg_parent_obj_node(f, sc);
                if (pnd && !pnd->additional_props) {
                    uint32_t all_m = jg_props_mask(pnd->prop_count);
                    if ((f->stack_seen[f->depth - 1u] & all_m) == all_m) return 0;
                }
                f->str_is_key     = 1u;
                f->utf8_rem       = 0u;
                f->match_len      = 0u;
                f->match_overflow = 0u;
                f->state          = JS_STR;
                return 1;
            }
            return 0;
        }

        case JS_OBJ_COLON:
            if (jg_is_ws(c)) {
                if (f->ws_run >= QMX_JSON_MAX_WS_RUN) return 0;
                f->ws_run++;
                return 1;
            }
            f->ws_run = 0u;
            if (c == ':') {
                const JsonSchemaNode *pnd = jg_parent_obj_node(f, sc);
                if (pnd && f->pending_prop < pnd->prop_count) {
                    f->cur_node = pnd->prop_node[f->pending_prop];
                } else {
                    f->cur_node = JS_NODE_ANY;
                }
                f->state = JS_VALUE;
                return 1;
            }
            return 0;

        case JS_OBJ_COMMA_OR_END: {
            if (jg_is_ws(c)) {
                if (f->ws_run >= QMX_JSON_MAX_WS_RUN) return 0;
                f->ws_run++;
                return 1;
            }
            f->ws_run = 0u;
            const JsonSchemaNode *pnd = jg_parent_obj_node(f, sc);
            if (c == ',') {
                if (pnd && !pnd->additional_props) {
                    uint32_t all_m = jg_props_mask(pnd->prop_count);
                    if ((f->stack_seen[f->depth - 1u] & all_m) == all_m) return 0;
                }
                f->state = JS_OBJ_KEY_ONLY;
                return 1;
            }
            if (c == '}') {
                if (f->depth == 0u || f->stack_kind[f->depth - 1u] != JCTX_OBJ) return 0;
                if (pnd && ((f->stack_seen[f->depth - 1u] & pnd->required_mask) != pnd->required_mask)) {
                    return 0;
                }
                f->depth--;
                jg_finish_value(f);
                return 1;
            }
            return 0;
        }

        case JS_ARR_COMMA_OR_END:
            if (jg_is_ws(c)) {
                if (f->ws_run >= QMX_JSON_MAX_WS_RUN) return 0;
                f->ws_run++;
                return 1;
            }
            f->ws_run = 0u;
            if (c == ',') {
                if (f->depth > 0u && f->stack_kind[f->depth - 1u] == JCTX_ARR) {
                    const JsonSchemaNode *and_p = jg_get_node(sc, f->stack_node[f->depth - 1u]);
                    f->cur_node = and_p ? and_p->items_node : JS_NODE_ANY;
                } else {
                    f->cur_node = JS_NODE_ANY;
                }
                f->state = JS_VALUE;
                return 1;
            }
            if (c == ']') {
                if (f->depth == 0u || f->stack_kind[f->depth - 1u] != JCTX_ARR) return 0;
                f->depth--;
                jg_finish_value(f);
                return 1;
            }
            return 0;

        case JS_NUM_NEG:
            if (c == '0') { f->state = JS_NUM_ZERO; return 1; }
            if (c >= '1' && c <= '9') { f->state = JS_NUM_INT; return 1; }
            return 0;

        case JS_NUM_ZERO: {
            const JsonSchemaNode *nd = jg_get_node(sc, f->cur_node);
            int allow_frac = (!nd || (nd->type_mask & JTYPE_NUMBER) != 0u);
            if (c == '.') {
                if (!allow_frac) return 0;
                f->state = JS_NUM_DOT;
                return 1;
            }
            if (c == 'e' || c == 'E') {
                if (!allow_frac) return 0;
                f->state = JS_NUM_EXP_SIGN;
                return 1;
            }
            jg_finish_value(f);
            goto reprocess;
        }

        case JS_NUM_INT: {
            const JsonSchemaNode *nd = jg_get_node(sc, f->cur_node);
            int allow_frac = (!nd || (nd->type_mask & JTYPE_NUMBER) != 0u);
            if (c >= '0' && c <= '9') return 1;
            if (c == '.') {
                if (!allow_frac) return 0;
                f->state = JS_NUM_DOT;
                return 1;
            }
            if (c == 'e' || c == 'E') {
                if (!allow_frac) return 0;
                f->state = JS_NUM_EXP_SIGN;
                return 1;
            }
            jg_finish_value(f);
            goto reprocess;
        }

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

static int jg_fsm_feed_str(JsonFsm *f, const JsonSchema *sc, const char *s) {
    if (!s || s[0] == '\0') return 0;
    for (const unsigned char *p = (const unsigned char *)s; *p != '\0'; p++) {
        if (!jg_fsm_step_byte(f, sc, *p)) return 0;
    }
    return 1;
}

static const char *jg_tok_piece(const QmxTokenizer *tok, uint32_t id, char byte_buf[2]) {
    if (!tok || !tok->string_pool || !tok->vocab_offsets || id >= tok->header.vocab_size) return "";
    const char *p = tok->string_pool + tok->vocab_offsets[id];
    if (p[0] == '<' && p[1] == '0' && (p[2] == 'x' || p[2] == 'X') &&
        p[3] != '\0' && p[4] != '\0' && p[5] == '>' && p[6] == '\0') {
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
            strcmp(raw_piece, "<turn|>") == 0 ||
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
    if (!st || !st->tok || !st->tok->string_pool || !st->tok->vocab_offsets || !logits || vocab_size == 0u) return;
    st->calls++;

    const JsonSchema *sc = st->schema.active ? &st->schema : NULL;

    if (!st->started) {
        st->started = 1;
    } else if (recent != NULL && recent_cnt > 0) {
        int prev_id = recent[recent_cnt - 1];
        if (prev_id >= 0 && (uint32_t)prev_id < st->tok->header.vocab_size) {
            char bbuf[2];
            const char *raw = st->tok->string_pool + st->tok->vocab_offsets[(uint32_t)prev_id];
            if (jg_classify_token(st->tok, (uint32_t)prev_id, raw) == 0) {
                const char *piece = jg_tok_piece(st->tok, (uint32_t)prev_id, bbuf);
                (void)jg_fsm_feed_str(&st->fsm, sc, piece);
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

    int can_stop  = jg_fsm_is_complete(&st->fsm, sc);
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
            stop_ids[n_stop]    = (uint32_t)eos_id;
            stop_vals[n_stop++] = logits[eos_id];
        }
        if (eot_id >= 0 && (uint32_t)eot_id < lim && eot_id != eos_id && logits[eot_id] > -1e20f) {
            stop_ids[n_stop]    = (uint32_t)eot_id;
            stop_vals[n_stop++] = logits[eot_id];
        }
        for (uint32_t k = 0u; k < sp_cnt && n_stop < 64u; k++) {
            int32_t sid = tok->special_ids[k];
            if (sid < 0 || (uint32_t)sid >= lim || sid == eos_id || sid == eot_id) continue;
            if (logits[sid] <= -1e20f) continue;
            if (jg_classify_token(tok, (uint32_t)sid, pool + offsets[(uint32_t)sid]) == 2) {
                stop_ids[n_stop]    = (uint32_t)sid;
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
        if (jg_fsm_step_byte(&probe, sc, (unsigned char)b)) {
            allow_b0[b >> 6u] |= (1ULL << (b & 63u));
        }
    }
    int in_plain_str = (st->fsm.state == JS_STR && st->fsm.utf8_rem == 0u &&
                        !(sc != NULL && st->fsm.str_is_key));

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
            if (jg_fsm_feed_str(&probe, sc, (const char *)p)) {
                allowed++;
            } else {
                logits[i] = -1e30f;
            }
            continue;
        }

        JsonFsm probe = st->fsm;
        if (jg_fsm_feed_str(&probe, sc, piece)) {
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
        jg_fsm_reset(&st->fsm, rm, NULL);
    }
}

static QmxPluginDesc g_jg_desc = {
    QMX_PLUGIN_ABI_VERSION,
    (uint32_t)sizeof(QmxPluginDesc),
    QMX_PLUGIN_SAMPLER,
    "json_grammar",
    "1.4",
    &g_jg_state,
    jg_destroy,
    { .sampler = { jg_filter_logits } }
};

void qmx_plugin_json_grammar_init(const QmxTokenizer *tok) {
    memset(&g_jg_state, 0, sizeof(g_jg_state));
    g_jg_state.tok = tok;
    jg_fsm_reset(&g_jg_state.fsm, QMX_JSON_ROOT_CONTAINER, NULL);
}

void qmx_plugin_json_grammar_reset(void) {
    uint8_t rm = g_jg_state.fsm.root_mode;
    const JsonSchema *sc = g_jg_state.schema.active ? &g_jg_state.schema : NULL;
    jg_fsm_reset(&g_jg_state.fsm, rm, sc);
    g_jg_state.started = 0;
}

void qmx_plugin_json_grammar_set_root_mode(int mode) {
    uint8_t rm = (mode == QMX_JSON_ROOT_ANY) ? QMX_JSON_ROOT_ANY
               : ((mode == QMX_JSON_ROOT_OBJECT) ? QMX_JSON_ROOT_OBJECT : QMX_JSON_ROOT_CONTAINER);
    g_jg_state.fsm.root_mode = rm;
    if (!g_jg_state.started) {
        const JsonSchema *sc = g_jg_state.schema.active ? &g_jg_state.schema : NULL;
        jg_fsm_reset(&g_jg_state.fsm, rm, sc);
    }
}

int qmx_plugin_json_grammar_set_schema_ex(const char *schema_json, int strict_objects) {
    static JsonSchema tmp_sc;
    if (jg_schema_parse(&tmp_sc, schema_json, strict_objects) != 0) {
        return -1;
    }
    g_jg_state.schema = tmp_sc;
    jg_fsm_reset(&g_jg_state.fsm, QMX_JSON_ROOT_ANY, &g_jg_state.schema);
    g_jg_state.started = 0;
    return 0;
}

int qmx_plugin_json_grammar_set_schema(const char *schema_json) {
    return qmx_plugin_json_grammar_set_schema_ex(schema_json, 0);
}

void qmx_plugin_json_grammar_clear_schema(void) {
    memset(&g_jg_state.schema, 0, sizeof(g_jg_state.schema));
    jg_fsm_reset(&g_jg_state.fsm, g_jg_state.fsm.root_mode, NULL);
    g_jg_state.started = 0;
}

int qmx_plugin_json_grammar_advance_token(int token_id) {
    if (!g_jg_state.tok || !g_jg_state.tok->string_pool || !g_jg_state.tok->vocab_offsets ||
        token_id < 0 || (uint32_t)token_id >= g_jg_state.tok->header.vocab_size) {
        return 0;
    }
    char bbuf[2];
    const char *raw = g_jg_state.tok->string_pool + g_jg_state.tok->vocab_offsets[(uint32_t)token_id];
    if (jg_classify_token(g_jg_state.tok, (uint32_t)token_id, raw) != 0) return 0;
    const char *piece = jg_tok_piece(g_jg_state.tok, (uint32_t)token_id, bbuf);
    const JsonSchema *sc = g_jg_state.schema.active ? &g_jg_state.schema : NULL;
    return jg_fsm_feed_str(&g_jg_state.fsm, sc, piece);
}

int qmx_plugin_json_grammar_validate_text(const char *json_text, int root_mode) {
    if (!json_text || json_text[0] == '\0') return 0;
    JsonFsm f;
    uint8_t rm = (root_mode == QMX_JSON_ROOT_ANY) ? QMX_JSON_ROOT_ANY
               : ((root_mode == QMX_JSON_ROOT_OBJECT) ? QMX_JSON_ROOT_OBJECT : QMX_JSON_ROOT_CONTAINER);
    jg_fsm_reset(&f, rm, NULL);
    if (!jg_fsm_feed_str(&f, NULL, json_text)) return 0;
    return jg_fsm_is_complete(&f, NULL);
}

int qmx_plugin_json_grammar_validate_text_schema(const char *json_text,
                                                 const char *schema_json,
                                                 int strict_objects) {
    if (!json_text || json_text[0] == '\0' || !schema_json || schema_json[0] == '\0') return 0;
    JsonSchema sc;
    if (jg_schema_parse(&sc, schema_json, strict_objects) != 0) return 0;
    JsonFsm f;
    jg_fsm_reset(&f, QMX_JSON_ROOT_ANY, &sc);
    if (!jg_fsm_feed_str(&f, &sc, json_text)) return 0;
    return jg_fsm_is_complete(&f, &sc);
}

int qmx_plugin_json_grammar_is_complete(void) {
    const JsonSchema *sc = g_jg_state.schema.active ? &g_jg_state.schema : NULL;
    return jg_fsm_is_complete(&g_jg_state.fsm, sc);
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
