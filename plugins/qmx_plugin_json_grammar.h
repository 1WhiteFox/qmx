/*
 * Copyright 2026 1WhiteFox
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef QMX_PLUGIN_JSON_GRAMMAR_H
#define QMX_PLUGIN_JSON_GRAMMAR_H

#include "../include/qmx_plugin.h"
#include "../include/qmx_tokenizer.h"

#ifdef __cplusplus
extern "C" {
#endif

#define QMX_JSON_ROOT_ANY       0
#define QMX_JSON_ROOT_CONTAINER 1
#define QMX_JSON_ROOT_OBJECT    2

const QmxPluginDesc *qmx_plugin_json_grammar_desc(void);
void                 qmx_plugin_json_grammar_init(const QmxTokenizer *tok);
void                 qmx_plugin_json_grammar_reset(void);
void                 qmx_plugin_json_grammar_set_root_mode(int mode);
int                  qmx_plugin_json_grammar_set_schema(const char *schema_json);
int                  qmx_plugin_json_grammar_set_schema_ex(const char *schema_json, int strict_objects);
void                 qmx_plugin_json_grammar_clear_schema(void);
int                  qmx_plugin_json_grammar_advance_token(int token_id);
int                  qmx_plugin_json_grammar_validate_text(const char *json_text, int root_mode);
int                  qmx_plugin_json_grammar_validate_text_schema(const char *json_text,
                                                                  const char *schema_json,
                                                                  int strict_objects);
int                  qmx_plugin_json_grammar_is_complete(void);
uint64_t             qmx_plugin_json_grammar_calls(void);

#ifdef __cplusplus
}
#endif

#endif
