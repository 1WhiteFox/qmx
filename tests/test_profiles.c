#if !defined(_WIN32) && !defined(__DJGPP__)
    #ifndef _POSIX_C_SOURCE
        #define _POSIX_C_SOURCE 200809L
    #endif
#endif
#include "../apps/common/qmx_profiles.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static int g_failures = 0;

#define EXPECT(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "[FAIL] %s (line %d)\n", (msg), __LINE__); \
        g_failures++; \
    } \
} while (0)

int main(void) {
    const char *ini_path = "test_profiles_tmp.ini";
    FILE *fp = fopen(ini_path, "wb");
    EXPECT(fp != NULL, "Create temporary INI file");
    if (!fp) return 1;

    const char *ini_content =
        "# top comment\r\n"
        "; another comment\r\n"
        "[default]\r\n"
        "  threads = 6 # inline comment\r\n"
        "  kv = fp16\r\n"
        "  temp = 0.3\r\n"
        "  ctx = 512\r\n"
        "  prefill_chunk = 16\r\n"
        "\r\n"
        "[model.qwen3]\r\n"
        "  ctx = 2048\r\n"
        "  temp = 0.65\r\n"
        "  top_p = 0.95\r\n"
        "\r\n"
        "[profile.low_ram]\r\n"
        "  model = \"models/qwen3_4b_q4_r32.qmx\"\r\n"
        "  stream = true\r\n"
        "  max_ram_mb = 256\r\n"
        "  kv = q8\r\n"
        "  threads = 4\r\n"
        "  no_autotune = yes\r\n"
        "  lang = ru\r\n"
        "  backend = avx2\r\n";

    fwrite(ini_content, 1, strlen(ini_content), fp);
    fclose(fp);

    QmxProfile p;
    EXPECT(qmx_profile_load_ini("nonexistent_qmx_12345.ini", NULL, NULL, &p) == -1,
           "Missing INI returns -1");

    EXPECT(qmx_profile_load_ini(ini_path, "no_such_profile", NULL, &p) == -2,
           "Unknown requested profile returns -2");

    EXPECT(qmx_profile_load_ini(ini_path, NULL, "C:\\models\\Qwen3_4B.qmx", &p) == 0,
           "Load default + model.qwen3 sections");
    EXPECT(p.threads == 6, "[default] threads=6");
    EXPECT(p.kv_type == QMX_KV_FP16, "[default] kv=fp16");
    EXPECT(p.ctx == 2048u, "[model.qwen3] overrides ctx=2048");
    EXPECT(fabsf(p.temp - 0.65f) < 1e-4f, "[model.qwen3] overrides temp=0.65");
    EXPECT(fabsf(p.top_p - 0.95f) < 1e-4f, "[model.qwen3] sets top_p=0.95");
    EXPECT(p.prefill_chunk == 16, "[default] prefill_chunk=16 preserved");

    EXPECT(qmx_profile_load_ini(ini_path, "LOW_RAM", "models/qwen3_4b_q4_r32.qmx", &p) == 0,
           "Load default + model.qwen3 + profile.low_ram (case-insensitive)");
    EXPECT(strcmp(p.model, "models/qwen3_4b_q4_r32.qmx") == 0, "Unquoted model path parsed");
    EXPECT(p.force_stream == 1, "[profile.low_ram] stream=true");
    EXPECT(p.max_ram_bytes == (size_t)(256ULL * 1024ULL * 1024ULL), "[profile.low_ram] max_ram_mb=256");
    EXPECT(p.kv_type == QMX_KV_Q8, "[profile.low_ram] overrides kv=q8");
    EXPECT(p.threads == 4, "[profile.low_ram] overrides threads=4");
    EXPECT(p.ctx == 2048u, "[model.qwen3] ctx=2048 inherited under profile");
    EXPECT(p.no_autotune == 1, "[profile.low_ram] no_autotune=yes");
    EXPECT(p.lang_ru == 1, "[profile.low_ram] lang=ru");
    EXPECT(p.backend == QMX_BACKEND_AVX2, "[profile.low_ram] backend=avx2");

    QmxProfile cli_ovr;
    qmx_profile_init(&cli_ovr);
    cli_ovr.threads = 8;
    cli_ovr.mask |= QMX_PROF_F_THREADS;
    cli_ovr.temp = 0.0f;
    cli_ovr.mask |= QMX_PROF_F_TEMP;
    qmx_profile_merge(&p, &cli_ovr);
    EXPECT(p.threads == 8, "CLI overrides profile threads");
    EXPECT(fabsf(p.temp) < 1e-6f, "CLI overrides model temp");
    EXPECT(p.force_stream == 1 && p.kv_type == QMX_KV_Q8, "Unset CLI fields keep profile values");

    QmxRuntimeCfg cfg;
    memset(&cfg, 0, sizeof(cfg));
    memcpy(cfg.magic, "QMXCFG\0\0", 8);
    cfg.steps = 96u;
    cfg.ctx_limit = 384u;
    cfg.temp = 0.75f;
    cfg.backend = (uint8_t)QMX_BACKEND_MMX;
    cfg.use_kv8 = (uint8_t)QMX_KV_Q8;
    cfg.force_stream = 1u;
    cfg.lang = 1u;
    cfg.max_ram_kb = 128u;
    strncpy(cfg.model_file, "stories260k.qmx", sizeof(cfg.model_file) - 1u);

    QmxProfile from_cfg;
    qmx_profile_from_cfg(&from_cfg, &cfg);
    EXPECT(from_cfg.steps == 96 && from_cfg.ctx == 384u, "QMX.CFG steps & ctx imported");
    EXPECT(from_cfg.backend == QMX_BACKEND_MMX && from_cfg.kv_type == QMX_KV_Q8, "QMX.CFG backend & kv imported");
    EXPECT(from_cfg.max_ram_bytes == 128u * 1024u, "QMX.CFG max_ram_kb imported");
    EXPECT(strcmp(from_cfg.model, "stories260k.qmx") == 0, "QMX.CFG model_file imported");

    QmxProfile to_save;
    qmx_profile_init(&to_save);
    strncpy(to_save.model, "models/phi3_mini.qmx", sizeof(to_save.model) - 1u);
    to_save.backend = QMX_BACKEND_AVX512;
    to_save.kv_type = QMX_KV_FP16;
    to_save.threads = 8;
    to_save.ctx = 4096u;
    to_save.steps = 256;
    to_save.temp = 0.45f;
    to_save.force_stream = 1;
    to_save.max_ram_bytes = 512ULL * 1024ULL * 1024ULL;
    to_save.lang_ru = 1;
    strncpy(to_save.accel, "auto", sizeof(to_save.accel) - 1u);
    strncpy(to_save.accel_opts, "vram_mb=1024", sizeof(to_save.accel_opts) - 1u);
    strncpy(to_save.burst.mode, "pipe", sizeof(to_save.burst.mode) - 1u);
    to_save.burst.chunk = 4;
    to_save.burst.split_pct = 65;
    strncpy(to_save.burst.devices, "vulkan:0=8+cpu_ref:0=8", sizeof(to_save.burst.devices) - 1u);
    to_save.mask = QMX_PROF_F_MODEL | QMX_PROF_F_BACKEND | QMX_PROF_F_KV | QMX_PROF_F_THREADS |
                   QMX_PROF_F_CTX | QMX_PROF_F_STEPS | QMX_PROF_F_TEMP | QMX_PROF_F_STREAM |
                   QMX_PROF_F_MAX_RAM | QMX_PROF_F_LANG_RU | QMX_PROF_F_ACCEL | QMX_PROF_F_ACCEL_OPTS |
                   QMX_PROF_F_BURST | QMX_PROF_F_BURST_CHUNK | QMX_PROF_F_SPLIT_PCT | QMX_PROF_F_DEVICES;
    EXPECT(qmx_profile_save_ini(ini_path, "profile.saved_tui", &to_save) == 0, "Save new profile section to INI");
    to_save.threads = 6;
    EXPECT(qmx_profile_save_ini(ini_path, "profile.saved_tui", &to_save) == 0, "Update existing profile section in INI");

    QmxProfile reloaded;
    EXPECT(qmx_profile_load_ini(ini_path, "saved_tui", NULL, &reloaded) == 0, "Reload saved INI profile");
    EXPECT(strcmp(reloaded.model, "models/phi3_mini.qmx") == 0, "Saved INI model round-trip");
    EXPECT(reloaded.backend == QMX_BACKEND_AVX512 && reloaded.kv_type == QMX_KV_FP16, "Saved INI backend & kv round-trip");
    EXPECT(reloaded.threads == 6 && reloaded.ctx == 4096u && reloaded.steps == 256, "Saved INI updated threads/ctx/steps round-trip");
    EXPECT(reloaded.max_ram_bytes == (size_t)(512ULL * 1024ULL * 1024ULL) && reloaded.lang_ru == 1, "Saved INI RAM & lang round-trip");
    EXPECT(strcmp(reloaded.accel, "auto") == 0 && strcmp(reloaded.accel_opts, "vram_mb=1024") == 0, "Saved INI accel round-trip");
    EXPECT(strcmp(reloaded.burst.mode, "pipe") == 0 && reloaded.burst.chunk == 4 &&
           reloaded.burst.split_pct == 65 && strcmp(reloaded.burst.devices, "vulkan:0=8+cpu_ref:0=8") == 0,
           "Saved INI burst/chunk/split/devices round-trip");
    EXPECT(qmx_profile_load_ini(ini_path, "low_ram", NULL, &reloaded) == 0 && reloaded.threads == 4,
           "Saving new INI section preserved existing sections");

    remove(ini_path);

    /* Burst CLI option composition, extraction & safe CPU fallback */
    {
        QmxBurstCliOpts b;
        memset(&b, 0, sizeof(b));
        strncpy(b.mode, "pipe", sizeof(b.mode) - 1u);
        b.chunk = 4;
        b.split_pct = 60;
        strncpy(b.devices, "vulkan:0=8+cpu_ref:0=8", sizeof(b.devices) - 1u);

        char composed[256];
        EXPECT(qmx_app_compose_burst_opts(&b, "mode=full", composed, sizeof(composed)) == 0,
               "Compose burst options with base_opts");
        EXPECT(strstr(composed, "mode=full") != NULL, "Preserves base_opts");
        EXPECT(strstr(composed, "burst=pipe") != NULL, "Includes burst=pipe");
        EXPECT(strstr(composed, "burst_chunk=4") != NULL, "Includes burst_chunk=4");
        EXPECT(strstr(composed, "devices=vulkan:0=8+cpu_ref:0=8") != NULL, "Includes devices spec");

        QmxBurstCliOpts parsed;
        qmx_app_extract_burst_opts(composed, &parsed);
        EXPECT(strcmp(parsed.mode, "pipe") == 0, "Round-trip extract burst mode");
        EXPECT(parsed.chunk == 4, "Round-trip extract burst_chunk");
        EXPECT(strcmp(parsed.devices, "vulkan:0=8+cpu_ref:0=8") == 0, "Round-trip extract devices");

        /* Overriding existing burst=none in base_opts cleanly replaces it */
        char replaced[256];
        strncpy(b.mode, "split", sizeof(b.mode) - 1u);
        b.chunk = 0;
        b.split_pct = 55;
        b.devices[0] = '\0';
        EXPECT(qmx_app_compose_burst_opts(&b, "burst=none,vram_mb=512", replaced, sizeof(replaced)) == 0,
               "Compose burst=split replacing burst=none");
        EXPECT(strstr(replaced, "burst=none") == NULL, "Old burst=none stripped");
        EXPECT(strstr(replaced, "burst=split") != NULL, "New burst=split present");
        EXPECT(strstr(replaced, "split_pct=55") != NULL, "split_pct=55 present");
        EXPECT(strstr(replaced, "vram_mb=512") != NULL, "Unrelated vram_mb preserved");

        /* Truncation safety on tiny buffer */
        char tiny[8];
        EXPECT(qmx_app_compose_burst_opts(&b, "vram_mb=512", tiny, sizeof(tiny)) == 0 && tiny[7] == '\0',
               "Small output buffer stays NUL-terminated");

        /* Safe CPU fallback when burst is requested with no accel plugin registered */
        qmx_plugin_clear_all();
        QmxLoadParams lp = qmx_load_params_default();
        lp.accel = "auto";
        lp.accel_opts = composed;
        QmxModel m;
        int rc = qmx_load_ex(&m, "test_q4.qmx", 0u, 0u, &lp);
        EXPECT(rc == 0, "Loading with burst opts and 0 plugins falls back cleanly to CPU");
        if (rc == 0) {
            float *logits = qmx_forward(&m, 1, 0);
            EXPECT(logits != NULL, "CPU fallback forward succeeds");
            qmx_free(&m);
        }
    }

    /* Wave A regressions: NaN/Inf, --burst off over INI devices, burst_chunk=0, INI escaping & long lines, cycle_backend */
    {
        float v_nan = qmx_app_parse_f32("nan", 0.0f, 10.0f, 0.7f);
        float v_inf = qmx_app_parse_f32("inf", 0.0f, 10.0f, 0.7f);
        float v_ninf = qmx_app_parse_f32("-infinity", 0.0f, 10.0f, 0.7f);
        EXPECT(fabsf(v_nan - 0.7f) < 1e-6f, "qmx_app_parse_f32 rejects NaN and returns fallback");
        EXPECT(fabsf(v_inf - 0.7f) < 1e-6f, "qmx_app_parse_f32 rejects +Inf and returns fallback");
        EXPECT(fabsf(v_ninf - 0.7f) < 1e-6f, "qmx_app_parse_f32 rejects -Inf and returns fallback");

        /* INI burst=pipe + devices overridden by CLI --burst off must clear inherited devices */
        QmxProfile ini_b, cli_b;
        qmx_profile_init(&ini_b);
        strncpy(ini_b.burst.mode, "pipe", sizeof(ini_b.burst.mode) - 1u);
        ini_b.burst.chunk = 4;
        ini_b.burst.split_pct = 60;
        strncpy(ini_b.burst.devices, "vulkan:0=8+cpu_ref:0=8", sizeof(ini_b.burst.devices) - 1u);
        ini_b.mask = QMX_PROF_F_BURST | QMX_PROF_F_BURST_CHUNK | QMX_PROF_F_SPLIT_PCT | QMX_PROF_F_DEVICES;

        qmx_profile_init(&cli_b);
        strncpy(cli_b.burst.mode, "off", sizeof(cli_b.burst.mode) - 1u);
        cli_b.mask = QMX_PROF_F_BURST;
        qmx_profile_merge(&ini_b, &cli_b);

        char eff_accel[64] = "";
        char eff_opts[256] = "";
        qmx_app_prepare_burst_accel(NULL, &ini_b.burst, eff_accel, sizeof(eff_accel),
                                    "burst=pipe,devices=vulkan:0+cpu:0,vram_mb=512", eff_opts, sizeof(eff_opts));
        EXPECT(ini_b.burst.devices[0] == '\0', "--burst off clears inherited INI devices");
        EXPECT(eff_accel[0] == '\0', "--burst off must not auto-enable accel");
        EXPECT(strstr(eff_opts, "devices=") == NULL, "--burst off strips inherited devices= from accel_opts");
        EXPECT(strstr(eff_opts, "vram_mb=512") != NULL, "--burst off preserves unrelated accel_opts");

        /* [default] burst=off overridden by CLI --burst pipe + accel_opts="devices=vulkan:0=8,burst_chunk=4" */
        {
            QmxProfile def_off, cli_pipe;
            qmx_profile_init(&def_off);
            strncpy(def_off.burst.mode, "off", sizeof(def_off.burst.mode) - 1u);
            def_off.burst.clear_mask = QMX_BURST_CLEAR_MODE;
            def_off.mask = QMX_PROF_F_BURST;

            QmxProfile merged;
            qmx_profile_init(&merged);
            qmx_profile_merge(&merged, &def_off);

            qmx_profile_init(&cli_pipe);
            strncpy(cli_pipe.burst.mode, "pipe", sizeof(cli_pipe.burst.mode) - 1u);
            strncpy(cli_pipe.accel_opts, "devices=vulkan:0=8,burst_chunk=4", sizeof(cli_pipe.accel_opts) - 1u);
            cli_pipe.mask = QMX_PROF_F_BURST | QMX_PROF_F_ACCEL_OPTS;
            qmx_profile_merge(&merged, &cli_pipe);

            char out_opts[256] = "";
            EXPECT(qmx_app_compose_burst_opts(&merged.burst, merged.accel_opts, out_opts, sizeof(out_opts)) == 0,
                   "Compose burst=pipe over [default] burst=off");
            EXPECT((merged.burst.clear_mask & (QMX_BURST_CLEAR_MODE | QMX_BURST_CLEAR_DEVICES | QMX_BURST_CLEAR_CHUNK)) == 0u,
                   "Non-off --burst pipe clears stale burst=off clear_mask bits");
            EXPECT(strstr(out_opts, "burst=pipe") != NULL, "CLI --burst pipe active");
            EXPECT(strstr(out_opts, "devices=vulkan:0=8") != NULL, "accel_opts devices= preserved after overriding burst=off");
            EXPECT(strstr(out_opts, "burst_chunk=4") != NULL, "accel_opts burst_chunk=4 preserved after overriding burst=off");
        }

        /* --devices "" sets QMX_BURST_CLEAR_DEVICES and strips inherited devices= */
        {
            QmxProfile base_dev, cli_clr_dev;
            qmx_profile_init(&base_dev);
            strncpy(base_dev.burst.mode, "pipe", sizeof(base_dev.burst.mode) - 1u);
            strncpy(base_dev.burst.devices, "vulkan:0=8+cpu_ref:0=8", sizeof(base_dev.burst.devices) - 1u);
            base_dev.mask = QMX_PROF_F_BURST | QMX_PROF_F_DEVICES;

            qmx_profile_init(&cli_clr_dev);
            cli_clr_dev.burst.devices[0] = '\0';
            cli_clr_dev.burst.clear_mask |= QMX_BURST_CLEAR_DEVICES;
            cli_clr_dev.mask = QMX_PROF_F_DEVICES;
            qmx_profile_merge(&base_dev, &cli_clr_dev);

            char out_opts[256] = "";
            EXPECT(qmx_app_compose_burst_opts(&base_dev.burst, "devices=vulkan:0=8,vram_mb=512", out_opts, sizeof(out_opts)) == 0,
                   "Compose with --devices \"\" (QMX_BURST_CLEAR_DEVICES)");
            EXPECT((base_dev.burst.clear_mask & QMX_BURST_CLEAR_DEVICES) != 0u,
                   "QMX_BURST_CLEAR_DEVICES preserved after merge");
            EXPECT(strstr(out_opts, "devices=") == NULL, "--devices \"\" strips devices= from accel_opts");
            EXPECT(strstr(out_opts, "burst=pipe") != NULL, "--devices \"\" keeps burst=pipe");
            EXPECT(strstr(out_opts, "vram_mb=512") != NULL, "--devices \"\" keeps unrelated vram_mb=512");
        }

        /* INI escaping, single-quote comments, burst_chunk=0, split_pct=0, long lines, section sanitization */
        const char *esc_ini = "test_profiles_esc_tmp.ini";
        FILE *ef = fopen(esc_ini, "wb");
        EXPECT(ef != NULL, "Create escaping/long-line INI");
        if (ef) {
            fputs("[default]\n", ef);
            fputs("# ", ef);
            for (int k = 0; k < 2200; k++) fputc('x', ef);
            fputs("threads = 99\n", ef);
            fputs("threads = 3\n", ef);
            fputs("model = 'path/with # hash/m.qmx' # trailing\n", ef);
            fputs("burst_chunk = 0\n", ef);
            fputs("split_pct = 0\n", ef);
            fclose(ef);

            QmxProfile ep;
            EXPECT(qmx_profile_load_ini(esc_ini, NULL, NULL, &ep) == 0, "Load long-line/single-quote INI");
            EXPECT(ep.threads == 3, "Long comment line tail must not be parsed as threads=99");
            EXPECT(strcmp(ep.model, "path/with # hash/m.qmx") == 0, "Single-quoted value keeps internal #");
            EXPECT(ep.burst.chunk == 0, "burst_chunk=0 parses as 0 (unset), not clamped to 1");
            EXPECT(ep.burst.split_pct == 0, "split_pct=0 parses as 0 (unset), not clamped to 1");

            /* Save with quotes, backslashes, and attempted newline injection */
            QmxProfile sp;
            qmx_profile_init(&sp);
            strncpy(sp.model, "C:\\models\\a\"b\n[profile.evil]\nthreads=99", sizeof(sp.model) - 1u);
            sp.threads = 5;
            sp.mask = QMX_PROF_F_MODEL | QMX_PROF_F_THREADS;
            EXPECT(qmx_profile_save_ini(esc_ini, "profile.bad]\n[evil", &sp) != 0,
                   "save_ini rejects section name containing brackets or newlines");
            EXPECT(qmx_profile_save_ini(esc_ini, "profile.safe", &sp) == 0,
                   "save_ini atomically writes sanitized profile");

            QmxProfile chk_evil;
            EXPECT(qmx_profile_load_ini(esc_ini, "evil", NULL, &chk_evil) == -2,
                   "Newline inside model value cannot inject [profile.evil] section");
            QmxProfile chk_safe;
            EXPECT(qmx_profile_load_ini(esc_ini, "safe", NULL, &chk_safe) == 0,
                   "Reload sanitized saved profile");
            EXPECT(strstr(chk_safe.model, "C:\\models\\a\"b") != NULL &&
                   strchr(chk_safe.model, '\n') == NULL,
                   "Saved model preserves quotes/backslashes and strips newlines");
            remove(esc_ini);
        }

        /* qmx_app_cycle_backend must never return an unsupported ISA backend */
        {
            QmxBackend cur = QMX_BACKEND_SCALAR;
            for (int step = 0; step < (int)QMX_BACKEND_COUNT + 2; step++) {
                cur = qmx_app_cycle_backend(cur);
                if (cur == QMX_BACKEND_3DNOW) {
                    EXPECT(qmx_cpu_has_3dnow() != 0, "cycle_backend never selects 3DNow! when CPU lacks it");
                }
                if (cur == QMX_BACKEND_AVX512) {
                    EXPECT(qmx_cpu_has_avx512() != 0, "cycle_backend never selects AVX-512 when CPU lacks it");
                }
            }
        }

        /* Exact QVX_QUIET save/restore across unset, "", "0", "1" */
#if !defined(_WIN32) && !defined(__DJGPP__)
        {
            QmxQvxQuietGuard g;
            const char *v;

            unsetenv("QVX_QUIET");
            qmx_app_qvx_quiet_enter(&g);
            v = getenv("QVX_QUIET");
            EXPECT(v != NULL && strcmp(v, "1") == 0, "quiet_enter sets QVX_QUIET=1 when unset");
            qmx_app_qvx_quiet_leave(&g);
            EXPECT(getenv("QVX_QUIET") == NULL, "quiet_leave restores unset QVX_QUIET");

            setenv("QVX_QUIET", "", 1);
            qmx_app_qvx_quiet_enter(&g);
            v = getenv("QVX_QUIET");
            EXPECT(v != NULL && strcmp(v, "1") == 0, "quiet_enter sets QVX_QUIET=1 over empty string");
            qmx_app_qvx_quiet_leave(&g);
            v = getenv("QVX_QUIET");
            EXPECT(v != NULL && strcmp(v, "") == 0, "quiet_leave restores empty string QVX_QUIET=\"\"");

            setenv("QVX_QUIET", "0", 1);
            qmx_app_qvx_quiet_enter(&g);
            v = getenv("QVX_QUIET");
            EXPECT(v != NULL && strcmp(v, "1") == 0, "quiet_enter sets QVX_QUIET=1 over \"0\"");
            qmx_app_qvx_quiet_leave(&g);
            v = getenv("QVX_QUIET");
            EXPECT(v != NULL && strcmp(v, "0") == 0, "quiet_leave restores QVX_QUIET=\"0\"");

            setenv("QVX_QUIET", "1", 1);
            qmx_app_qvx_quiet_enter(&g);
            v = getenv("QVX_QUIET");
            EXPECT(v != NULL && strcmp(v, "1") == 0, "quiet_enter keeps QVX_QUIET=1");
            qmx_app_qvx_quiet_leave(&g);
            v = getenv("QVX_QUIET");
            EXPECT(v != NULL && strcmp(v, "1") == 0, "quiet_leave restores QVX_QUIET=\"1\"");

            unsetenv("QVX_QUIET");
        }
#endif
    }

    if (g_failures == 0) {
        printf("[PASS] INI profiles parser, precedence ([default] -> [model.*] -> [profile.*] -> CLI) & QMX.CFG tests passed!\n");
        return 0;
    }
    fprintf(stderr, "[FAIL] test_profiles had %d failure(s)\n", g_failures);
    return 1;
}
