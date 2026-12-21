/*
 * Copyright 2026 1WhiteFox
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef QMX_APP_COMMON_H
#define QMX_APP_COMMON_H

#include "../../include/qmx.h"
#include "../../include/qmx_runtime.h"
#include "../../include/qmx_kernels.h"
#include "../../include/qmx_tokenizer.h"
#include "../../include/qmx_gen.h"
#include "../../include/qmx_plugin.h"

#ifdef __cplusplus
extern "C" {
#endif

#pragma pack(push, 1)
typedef struct {
    char     magic[8];
    uint32_t steps;
    uint32_t ctx_limit;
    float    temp;
    uint8_t  backend;
    uint8_t  use_kv8;
    uint8_t  force_stream;
    uint8_t  lang;
    uint32_t max_ram_kb;
    char     model_file[36];
} QmxRuntimeCfg;

typedef struct {
    uint32_t bundle_offset;
    uint32_t bundle_size;
    uint32_t cfg_offset;
    char     magic[4];
} QmxBundleTrailer;

typedef struct {
    uint64_t bundle_offset;
    uint64_t bundle_size;
    uint64_t cfg_offset;
    char     magic[4];
} QmxBundleTrailer64;
#pragma pack(pop)

typedef char assert_qmx_rt_cfg_64b[(sizeof(QmxRuntimeCfg) == 64) ? 1 : -1];
typedef char assert_qmx_trailer_16b[(sizeof(QmxBundleTrailer) == 16) ? 1 : -1];
typedef char assert_qmx_trailer64_28b[(sizeof(QmxBundleTrailer64) == 28) ? 1 : -1];

typedef enum {
    QMX_CHAT_NONE   = 0,
    QMX_CHAT_LLAMA3 = 1,
    QMX_CHAT_CHATML = 2,
    QMX_CHAT_GEMMA2   = 3,
    QMX_CHAT_PHI3     = 4,
    QMX_CHAT_DEEPSEEK = 5,
    QMX_CHAT_GEMMA4   = 6,
    QMX_CHAT_TULU     = 7
} QmxChatTemplate;

typedef struct {
    char carry[4];
    int  carry_len;
} QmxUtf8Printer;

#define QMX_BURST_CLEAR_MODE    1u
#define QMX_BURST_CLEAR_CHUNK   2u
#define QMX_BURST_CLEAR_SPLIT   4u
#define QMX_BURST_CLEAR_DEVICES 8u
#define QMX_BURST_NO_AUTO_ACCEL 16u

typedef struct {
    char     mode[16];     /* "", "off", "none", "auto", "pipe", "split" */
    int      chunk;        /* 0 = unset, 1..64 */
    int      split_pct;    /* 0 = unset, 1..99 */
    char     devices[192]; /* e.g. "vulkan:0=8+cpu_ref:0=8" */
    unsigned clear_mask;   /* QMX_BURST_CLEAR_* / QMX_BURST_NO_AUTO_ACCEL flags */
} QmxBurstCliOpts;

int  qmx_app_compose_burst_opts(const QmxBurstCliOpts *burst, const char *base_opts,
                                char *out_opts, size_t out_cap);
void qmx_app_extract_burst_opts(const char *opts, QmxBurstCliOpts *out_burst);
int  qmx_app_autoload_qvx_plugin(const char *exe_path);
void qmx_app_prepare_burst_accel(const char *exe_path, const QmxBurstCliOpts *burst,
                                 char *io_accel, size_t accel_cap,
                                 const char *base_opts, char *out_opts, size_t opts_cap);

typedef struct {
    int   had_prev;
    int   applied;
    char  prev_val[128];
    char *prev_heap;
} QmxQvxQuietGuard;

void qmx_app_qvx_quiet_enter(QmxQvxQuietGuard *guard);
void qmx_app_qvx_quiet_leave(QmxQvxQuietGuard *guard);

int             qmx_app_utf8_expected_len(unsigned char lead);
void            qmx_app_utf8_printer_reset(QmxUtf8Printer *p);
void            qmx_app_safe_print(QmxUtf8Printer *p, const char *piece);
float           qmx_app_time_ms(void);
const char     *qmx_app_quant_label(uint16_t q);
int             qmx_app_parse_i32(const char *s, int min_v, int max_v, int fallback);
uint32_t        qmx_app_parse_u32(const char *s, uint32_t max_v, uint32_t fallback);
uint64_t        qmx_app_parse_u64(const char *s, uint64_t max_v, uint64_t fallback);
float           qmx_app_parse_f32(const char *s, float min_v, float max_v, float fallback);
QmxBackend      qmx_app_parse_backend(const char *s);
int             qmx_app_backend_is_supported(QmxBackend b);
QmxBackend      qmx_app_cycle_backend(QmxBackend cur);
QmxChatTemplate qmx_app_detect_chat_template(const QmxTokenizer *tok, int has_tok);
QmxChatTemplate qmx_app_detect_chat_template_ex(const QmxModelInfo *info, const QmxTokenizer *tok, int has_tok);

int qmx_app_load_cfg_file(const char *path, QmxRuntimeCfg *out_cfg);
int qmx_app_save_cfg_file(const char *path, const QmxModelInfo *info, const char *model_path,
                          int steps, float temp, int lang_ru, size_t max_ram_bytes);
int qmx_app_probe_self_bundle(const char *exe_path, uint64_t *out_mod_off, uint64_t *out_mod_sz,
                              QmxRuntimeCfg *out_cfg);

void qmx_app_reload_tokenizer(const QmxModelInfo *info, const char *active_path, uint64_t base_offset,
                              const char *fallback_tok_path, QmxTokenizer *tok, int *has_tok);
int  qmx_app_load_uri_model(const char *uri, const QmxLoadParams *lp,
                            QmxModel *model, QmxTokenizer *tok, int *has_tok);
int  qmx_app_load_uri_model_ex(const char *uri, const QmxLoadParams *lp, int verify_crc,
                               QmxModel *model, QmxTokenizer *tok, int *has_tok);

void qmx_app_init_utf8_args(int *argc_io, char ***argv_io);

int qmx_app_run_cli(QmxModel *model, const QmxTokenizer *tok, int has_tok,
                    const char *prompt, const QmxGenParams *params, int debug_tokens);

#ifdef __cplusplus
}
#endif

#endif
