/*
 * Copyright 2026 1WhiteFox
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../include/qmx.h"
#include "../include/qmx_runtime.h"
#include "../include/qmx_tokenizer.h"
#include "../include/qmx_gen.h"
#include "../include/qmx_plugin.h"
#include "../plugins/qmx_plugin_json_grammar.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_failures = 0;

#define EXPECT(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "[FAIL] %s (line %d)\n", (msg), __LINE__); \
        g_failures++; \
    } \
} while (0)

static void test_json_validator_cases(void) {
    EXPECT(qmx_plugin_json_grammar_validate_text("{}", QMX_JSON_ROOT_OBJECT) == 1, "Empty object valid");
    EXPECT(qmx_plugin_json_grammar_validate_text("[]", QMX_JSON_ROOT_CONTAINER) == 1, "Empty array valid in container mode");
    EXPECT(qmx_plugin_json_grammar_validate_text("[]", QMX_JSON_ROOT_OBJECT) == 0, "Root array rejected in object-only mode");
    EXPECT(qmx_plugin_json_grammar_validate_text(
               "{\"ok\":true,\"err\":null,\"n\":-12.5e+2,\"arr\":[0,1,false,\"hi \\\"qmx\\\"\\u0021 \xD0\x9F\xD1\x80\xD0\xB8\xD0\xB2\xD0\xB5\xD1\x82\"]}",
               QMX_JSON_ROOT_OBJECT) == 1,
           "Complex nested JSON with escapes and UTF-8 valid");
    EXPECT(qmx_plugin_json_grammar_validate_text("42", QMX_JSON_ROOT_ANY) == 1, "Scalar root valid in ANY mode");
    EXPECT(qmx_plugin_json_grammar_validate_text("42", QMX_JSON_ROOT_CONTAINER) == 0, "Scalar root rejected in CONTAINER mode");

    /* Invalid JSON cases */
    EXPECT(qmx_plugin_json_grammar_validate_text("{\"a\":1,}", QMX_JSON_ROOT_OBJECT) == 0, "Reject trailing comma in object");
    EXPECT(qmx_plugin_json_grammar_validate_text("[1,2,]", QMX_JSON_ROOT_CONTAINER) == 0, "Reject trailing comma in array");
    EXPECT(qmx_plugin_json_grammar_validate_text("{\"a\":01}", QMX_JSON_ROOT_OBJECT) == 0, "Reject leading zero in number");
    EXPECT(qmx_plugin_json_grammar_validate_text("{\"a\":1.}", QMX_JSON_ROOT_OBJECT) == 0, "Reject trailing dot in number");
    EXPECT(qmx_plugin_json_grammar_validate_text("{\"a\":\"bad\nline\"}", QMX_JSON_ROOT_OBJECT) == 0, "Reject raw newline in string");
    EXPECT(qmx_plugin_json_grammar_validate_text("{\"a\":\"\\u123G\"}", QMX_JSON_ROOT_OBJECT) == 0, "Reject non-hex unicode escape");
    EXPECT(qmx_plugin_json_grammar_validate_text("{a:1}", QMX_JSON_ROOT_OBJECT) == 0, "Reject unquoted key");
    EXPECT(qmx_plugin_json_grammar_validate_text("{\"a\":1}{}", QMX_JSON_ROOT_OBJECT) == 0, "Reject trailing garbage after root object");
    EXPECT(qmx_plugin_json_grammar_validate_text("{\"a\":true", QMX_JSON_ROOT_OBJECT) == 0, "Reject unclosed object");
}

static void test_bpe_multichar_filtering(void) {
    const char *vocab[] = {
        "<unk>", "<s>", "</s>",
        "{\"", "status", "\":", " \"ok\"", ", \"code\": ", "200", "}\n",
        "hello", "bad\n", "{unquoted"
    };
    uint32_t vsz = (uint32_t)(sizeof(vocab) / sizeof(vocab[0]));
    uint32_t offsets[16];
    uint8_t pool[256];
    uint32_t ppos = 0u;
    for (uint32_t i = 0; i < vsz; i++) {
        offsets[i] = ppos;
        size_t sl = strlen(vocab[i]);
        memcpy(pool + ppos, vocab[i], sl + 1u);
        ppos += (uint32_t)(sl + 1u);
    }
    while ((ppos & 3u) != 0u) pool[ppos++] = 0u;

    QmxTokenizerHeader th = { QMX_TOKENIZER_MAGIC, vsz, 0u, 16u, 1, 2, -1, 1u };
    QMX_ALIGNED(16) uint8_t buf[512];
    size_t pos = 0;
    memcpy(buf + pos, &th, sizeof(th)); pos += sizeof(th);
    memcpy(buf + pos, offsets, vsz * sizeof(uint32_t)); pos += vsz * sizeof(uint32_t);
    memcpy(buf + pos, &ppos, sizeof(ppos)); pos += sizeof(ppos);
    memcpy(buf + pos, pool, ppos); pos += ppos;

    QmxTokenizer tok;
    EXPECT(qmx_tokenizer_load_from_memory(&tok, buf, pos) == 0, "Load synthetic BPE tokenizer for JSON grammar");

    qmx_plugin_clear_all();
    qmx_plugin_json_grammar_init(&tok);
    qmx_plugin_json_grammar_set_root_mode(QMX_JSON_ROOT_OBJECT);
    EXPECT(qmx_plugin_register(qmx_plugin_json_grammar_desc()) == 0, "Register json_grammar plugin");

    /* Drive step-by-step: {" + status + ": + "ok" + , "code":  + 200 + }\n -> </s> */
    int seq[] = { 3, 4, 5, 6, 7, 8, 9 };
    int recent[16];
    int recent_cnt = 1;
    recent[0] = 1; /* prompt BOS */

    char assembled[256];
    assembled[0] = '\0';

    for (size_t step = 0; step < sizeof(seq) / sizeof(seq[0]); step++) {
        float logits[16];
        for (uint32_t i = 0; i < vsz; i++) logits[i] = 1.0f;
        logits[10] = 100.0f; /* "hello" - must be masked out outside string */
        logits[11] = 100.0f; /* "bad\n" - always illegal */
        logits[2]  = 100.0f; /* </s> - must be masked before JSON is complete */
        logits[seq[step]] = 5.0f;

        qmx_plugin_run_samplers(logits, vsz, recent, recent_cnt);
        EXPECT(logits[2] < -1e20f, "EOS masked while JSON incomplete");
        EXPECT(logits[11] < -1e20f, "Raw newline token masked");
        EXPECT(logits[seq[step]] > 0.0f, "Valid next JSON token kept unmasked");

        strcat(assembled, vocab[seq[step]]);
        recent[recent_cnt++] = seq[step];
    }

    /* Next step: JSON is now complete -> ONLY EOS (2) should remain unmasked */
    {
        float logits[16];
        for (uint32_t i = 0; i < vsz; i++) logits[i] = 10.0f;
        qmx_plugin_run_samplers(logits, vsz, recent, recent_cnt);
        EXPECT(qmx_plugin_json_grammar_is_complete() == 1, "FSM reports complete after closing brace");
        EXPECT(logits[2] > 0.0f, "EOS unmasked when JSON complete");
        EXPECT(logits[3] < -1e20f && logits[10] < -1e20f, "Non-EOS tokens masked after JS_DONE");
    }

    EXPECT(qmx_plugin_json_grammar_validate_text(assembled, QMX_JSON_ROOT_OBJECT) == 1,
           "Assembled BPE output is 100% valid JSON");

    EXPECT(qmx_plugin_unregister("json_grammar") == 0, "Unregister json_grammar");
    qmx_tokenizer_free(&tok);
}

static void test_e2e_generation(const char *path) {
    QmxModel m;
    QmxLoadParams lp = qmx_load_params_default();
    lp.backend = QMX_BACKEND_SCALAR;
    lp.override_max_seq = 64u;
    int load_rc = qmx_load_ex(&m, path, 0u, 0u, &lp);
    EXPECT(load_rc == 0, "Load test_q4.qmx for JSON grammar E2E");
    if (load_rc != 0) return;

    QmxModelInfo info;
    qmx_get_model_info(&m, &info);
    QmxTokenizer tok;
    EXPECT(qmx_tokenizer_load(&tok, path, info.tokenizer_offset, info.tokenizer_size) == 0, "Load tokenizer");

    qmx_plugin_clear_all();
    qmx_plugin_json_grammar_init(&tok);
    qmx_plugin_json_grammar_set_root_mode(QMX_JSON_ROOT_OBJECT);
    EXPECT(qmx_plugin_register(qmx_plugin_json_grammar_desc()) == 0, "Register json_grammar for E2E");

    int prompt_ids[3] = { 1, 'J', ':' };
    QmxGenParams gp = qmx_gen_params_default();
    gp.temp = 0.0f;
    gp.rep_penalty = 1.0f;
    gp.max_tokens = 24;

    QmxGenState gen;
    qmx_gen_init(&gen, &m, &tok, &gp);
    qmx_gen_begin(&gen, prompt_ids, 3, &gp);

    char out[256];
    out[0] = '\0';
    QmxStepStatus st;
    QmxStepResult res;
    int tok_cnt = 0;
    while ((st = qmx_step(&gen, &res)) > 0) {
        if (st == QMX_STEP_TOKEN && res.piece) {
            if (strlen(out) + strlen(res.piece) + 1u < sizeof(out)) {
                strcat(out, res.piece);
            }
            tok_cnt++;
        } else if (st == QMX_STEP_EOS || st == QMX_STEP_STOP) {
            break;
        }
    }

    const char *first_nb = out;
    while (*first_nb == ' ' || *first_nb == '\t' || *first_nb == '\n' || *first_nb == '\r') first_nb++;
    EXPECT(tok_cnt > 0 && *first_nb == '{', "E2E constrained output starts with optional whitespace then '{'");
    EXPECT(qmx_plugin_json_grammar_calls() >= (uint64_t)tok_cnt, "json_grammar filter invoked on every decode step");
    if (st == QMX_STEP_EOS) {
        EXPECT(qmx_plugin_json_grammar_validate_text(out, QMX_JSON_ROOT_OBJECT) == 1,
               "E2E EOS-terminated output is complete valid JSON");
    }

    EXPECT(qmx_plugin_unregister("json_grammar") == 0, "Unregister json_grammar after E2E");
    qmx_tokenizer_free(&tok);
    qmx_free(&m);
}

static void test_json_schema_validation_and_bpe(void) {
    const char *tool_schema =
        "{"
        "  \"type\": \"object\","
        "  \"properties\": {"
        "    \"action\": {\"type\": \"string\", \"enum\": [\"led_on\", \"led_off\", \"temp\"]},"
        "    \"pin\": {\"type\": \"integer\"},"
        "    \"ok\": {\"type\": \"boolean\"},"
        "    \"tags\": {\"type\": \"array\", \"items\": {\"type\": \"string\"}},"
        "    \"meta\": {\"type\": \"object\", \"properties\": {\"code\": {\"enum\": [1, 10, 200]}}, \"required\": [\"code\"], \"additionalProperties\": false}"
        "  },"
        "  \"required\": [\"action\", \"ok\"],"
        "  \"additionalProperties\": false"
        "}";

    /* Valid cases */
    EXPECT(qmx_plugin_json_grammar_validate_text_schema(
               "{\"action\":\"led_on\",\"ok\":true}", tool_schema, 0) == 1,
           "Schema: minimal required object valid");
    EXPECT(qmx_plugin_json_grammar_validate_text_schema(
               "{\"action\":\"temp\",\"pin\":13,\"ok\":false,\"tags\":[\"mcu\",\"adc\"],\"meta\":{\"code\":10}}",
               tool_schema, 0) == 1,
           "Schema: full nested object with array & numeric enum valid");
    EXPECT(qmx_plugin_json_grammar_validate_text_schema(
               "{\"action\":\"led_off\",\"ok\":true,\"meta\":{\"code\":1}}",
               tool_schema, 0) == 1,
           "Schema: prefix-overlapping numeric enum (1 vs 10) valid");

    /* Invalid cases */
    EXPECT(qmx_plugin_json_grammar_validate_text_schema(
               "{\"action\":\"led_on\"}", tool_schema, 0) == 0,
           "Schema: reject missing required key 'ok'");
    EXPECT(qmx_plugin_json_grammar_validate_text_schema(
               "{\"action\":\"reboot\",\"ok\":true}", tool_schema, 0) == 0,
           "Schema: reject value outside enum");
    EXPECT(qmx_plugin_json_grammar_validate_text_schema(
               "{\"action\":\"led_on\",\"pin\":13.5,\"ok\":true}", tool_schema, 0) == 0,
           "Schema: reject float for integer property");
    EXPECT(qmx_plugin_json_grammar_validate_text_schema(
               "{\"action\":\"led_on\",\"ok\":\"yes\"}", tool_schema, 0) == 0,
           "Schema: reject string for boolean property");
    EXPECT(qmx_plugin_json_grammar_validate_text_schema(
               "{\"action\":\"led_on\",\"ok\":true,\"extra\":1}", tool_schema, 0) == 0,
           "Schema: reject unknown key when additionalProperties=false");
    EXPECT(qmx_plugin_json_grammar_validate_text_schema(
               "{\"action\":\"led_on\",\"action\":\"led_off\",\"ok\":true}", tool_schema, 0) == 0,
           "Schema: reject duplicate property key");
    EXPECT(qmx_plugin_json_grammar_validate_text_schema(
               "{\"action\":\"led_on\",\"ok\":true,\"tags\":[123]}", tool_schema, 0) == 0,
           "Schema: reject wrong array item type");
    EXPECT(qmx_plugin_json_grammar_validate_text_schema(
               "{\"action\":\"led_on\",\"ok\":true,\"meta\":{\"code\":99}}", tool_schema, 0) == 0,
           "Schema: reject nested numeric enum mismatch");

    /* BPE token-level logit masking under strict schema */
    const char *vocab[] = {
        "<unk>", "<s>", "</s>",
        "{\"", "action", "\":\"", "led_on", "reboot", "\",\"", "ok", "\":", "true", "}", "extra"
    };
    uint32_t vsz = (uint32_t)(sizeof(vocab) / sizeof(vocab[0]));
    uint32_t offsets[16];
    uint8_t pool[256];
    uint32_t ppos = 0u;
    for (uint32_t i = 0; i < vsz; i++) {
        offsets[i] = ppos;
        size_t sl = strlen(vocab[i]);
        memcpy(pool + ppos, vocab[i], sl + 1u);
        ppos += (uint32_t)(sl + 1u);
    }
    while ((ppos & 3u) != 0u) pool[ppos++] = 0u;
    QmxTokenizerHeader th = { QMX_TOKENIZER_MAGIC, vsz, 0u, 16u, 1, 2, -1, 1u };
    QMX_ALIGNED(16) uint8_t buf[512];
    size_t pos = 0;
    memcpy(buf + pos, &th, sizeof(th)); pos += sizeof(th);
    memcpy(buf + pos, offsets, vsz * sizeof(uint32_t)); pos += vsz * sizeof(uint32_t);
    memcpy(buf + pos, &ppos, sizeof(ppos)); pos += sizeof(ppos);
    memcpy(buf + pos, pool, ppos); pos += ppos;

    QmxTokenizer tok;
    EXPECT(qmx_tokenizer_load_from_memory(&tok, buf, pos) == 0, "Load BPE tokenizer for json_schema test");
    qmx_plugin_clear_all();
    qmx_plugin_json_grammar_init(&tok);
    EXPECT(qmx_plugin_json_grammar_set_schema(tool_schema) == 0, "Parse tool_schema");
    EXPECT(qmx_plugin_register(qmx_plugin_json_grammar_desc()) == 0, "Register json_grammar with schema");

    int recent[16];
    int recent_cnt = 1;
    recent[0] = 1;
    float logits[16];

    /* Step 0: '{"' allowed, 'extra' masked */
    for (uint32_t i = 0; i < vsz; i++) logits[i] = 1.0f;
    qmx_plugin_run_samplers(logits, vsz, recent, recent_cnt);
    EXPECT(logits[3] > 0.0f && logits[13] < -1e20f, "Schema BPE step 0: allow open-key and mask extra");
    recent[recent_cnt++] = 3;

    /* Step 1: 'action' allowed, 'extra' masked */
    for (uint32_t i = 0; i < vsz; i++) logits[i] = 1.0f;
    qmx_plugin_run_samplers(logits, vsz, recent, recent_cnt);
    EXPECT(logits[4] > 0.0f && logits[13] < -1e20f, "Schema BPE step 1: allow 'action' and mask 'extra'");
    recent[recent_cnt++] = 4;

    /* Step 2: '":"' */
    for (uint32_t i = 0; i < vsz; i++) logits[i] = 1.0f;
    qmx_plugin_run_samplers(logits, vsz, recent, recent_cnt);
    EXPECT(logits[5] > 0.0f, "Schema BPE step 2: allow key-val separator");
    recent[recent_cnt++] = 5;

    /* Step 3: enum 'led_on' allowed, 'reboot' masked */
    for (uint32_t i = 0; i < vsz; i++) logits[i] = 1.0f;
    qmx_plugin_run_samplers(logits, vsz, recent, recent_cnt);
    EXPECT(logits[6] > 0.0f && logits[7] < -1e20f, "Schema BPE step 3: allow enum 'led_on', mask 'reboot'");
    recent[recent_cnt++] = 6;

    /* Step 4: '","' allowed, '}' masked because required 'ok' not emitted yet */
    for (uint32_t i = 0; i < vsz; i++) logits[i] = 1.0f;
    qmx_plugin_run_samplers(logits, vsz, recent, recent_cnt);
    EXPECT(logits[8] > 0.0f && logits[12] < -1e20f, "Schema BPE step 4: mask '}' while required 'ok' missing");
    recent[recent_cnt++] = 8;

    /* Steps 5..8: 'ok' -> '":' -> 'true' -> '}' */
    int rest[4] = { 9, 10, 11, 12 };
    for (int r = 0; r < 4; r++) {
        for (uint32_t i = 0; i < vsz; i++) logits[i] = 1.0f;
        qmx_plugin_run_samplers(logits, vsz, recent, recent_cnt);
        EXPECT(logits[rest[r]] > 0.0f, "Schema BPE remaining valid token kept");
        recent[recent_cnt++] = rest[r];
    }

    /* Final step: complete -> ONLY EOS allowed */
    for (uint32_t i = 0; i < vsz; i++) logits[i] = 1.0f;
    qmx_plugin_run_samplers(logits, vsz, recent, recent_cnt);
    EXPECT(qmx_plugin_json_grammar_is_complete() == 1 && logits[2] > 0.0f && logits[12] < -1e20f,
           "Schema BPE final: complete and only EOS unmasked");

    EXPECT(qmx_plugin_unregister("json_grammar") == 0, "Unregister json_grammar after schema BPE");
    qmx_tokenizer_free(&tok);
}

int main(int argc, char **argv) {
    const char *path = (argc > 1) ? argv[1] : "test_q4.qmx";
    test_json_validator_cases();
    test_bpe_multichar_filtering();
    test_json_schema_validation_and_bpe();
    test_e2e_generation(path);

    if (g_failures == 0) {
        printf("[PASS] JSON Grammar Sampler Plugin (RFC 8259 PDA, json_schema, BPE multi-char, E2E) passed!\n");
        return 0;
    }
    fprintf(stderr, "[FAIL] test_json_grammar had %d failure(s)\n", g_failures);
    return 1;
}
