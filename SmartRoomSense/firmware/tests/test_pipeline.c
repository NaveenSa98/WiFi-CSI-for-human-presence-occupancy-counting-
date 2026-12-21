/*
 * test_pipeline.c - PC harness for the C pipeline (driven by src/deploy/parity.py and tests/test_parity.py).
 *
 * Build: see src/deploy/parity.py (build_harness) - gcc -std=c99 -ffp-contract=off with every .c file
 * of the smartroom_dsp and smartroom_model components, and -lm.
 *
 * Modes:
 *   test_pipeline amp-table OUT
 *       sr_amplitude(re, im) for re, im = -128..127 (re outer), one value per line.
 *   test_pipeline run PACKETS OUT [--amps] [--samples FILE] [--follows 0|1]
 *       PACKETS: header line, then "timestamp_us,v0,...,v127" (raw CSI) or, with --amps,
 *       "timestamp_us,a0,...,a51" (amplitudes). OUT: one CSV row per window (features, prediction,
 *       decision with the exported settings). --samples: raw float32 window samples, window after window.
 *       --follows: count follows presence (default 1, as on the board and in the dashboard).
 *   test_pipeline decide IN OUT
 *       IN lines: "config,smooth,on,off,on_windows,hold_s,fault_s,count_windows,off_reset_windows,
 *       off_reset_spike_windows,start_on,start_s",
 *       "u,time_s,p,count" (update) or "c,time_s" (fault check). OUT: one line per input line.
 *   test_pipeline decorr BASELINE SAMPLES OUT
 *       f_calc_decorr (sr_calib) of float32 windows against a 52-value baseline profile (see mode_decorr).
 * Exit code: 0 = done without processing errors, 1 = processing errors, 2 = bad usage or input.
 */
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sr_calib.h"
#include "sr_decision.h"
#include "sr_features.h"
#include "sr_model_data.h"
#include "sr_pipeline.h"
#include "sr_predict.h"

#define MAX_LINE 16384
#define MAX_FIELDS 160

/* Split a CSV line (modified in place) into at most max fields; returns the count. */
static int split_csv(char *line, char **fields, int max)
{
    int n = 0;
    char *p = line;
    while (n < max) {
        fields[n++] = p;
        char *comma = strchr(p, ',');
        if (comma == NULL) {
            break;
        }
        *comma = '\0';
        p = comma + 1;
    }
    char *last = fields[n - 1];
    last[strcspn(last, "\r\n")] = '\0';
    return n;
}

/* Parse a whole field as a long long / double; returns 0 on success. */
static int parse_ll(const char *s, long long *out)
{
    char *end = NULL;
    errno = 0;
    *out = strtoll(s, &end, 10);
    return (end == s || *end != '\0' || errno != 0) ? -1 : 0;
}

static int parse_double(const char *s, double *out)
{
    char *end = NULL;
    errno = 0;
    *out = strtod(s, &end);
    return (end == s || *end != '\0' || errno == ERANGE) ? -1 : 0;
}

/* ---------------------------------------------------------------- amp-table */

static int mode_amp_table(const char *out_path)
{
    FILE *out = fopen(out_path, "w");
    if (out == NULL) {
        fprintf(stderr, "cannot write %s\n", out_path);
        return 2;
    }
    for (int re = -128; re < 128; ++re) {
        for (int im = -128; im < 128; ++im) {
            fprintf(out, "%.9g\n", (double)sr_amplitude(re, im));
        }
    }
    fclose(out);
    return 0;
}

/* ---------------------------------------------------------------- run */

typedef struct {
    FILE *out;
    FILE *samples;
    sr_predictor_t predictor;
    sr_decider_t decider;
    sr_features_ws_t ws;
    int follows;
    long windows;
    long errors;
} run_ctx_t;

/* Window callback: features -> models -> decision; one CSV row (and the samples, if asked). */
static void on_window(const sr_window_t *w, void *ctx_ptr)
{
    run_ctx_t *ctx = (run_ctx_t *)ctx_ptr;
    double f[SR_N_MODEL_FEATURES];
    sr_prediction_t pred;
    sr_decision_t dec;
    int rc = sr_model_features(&ctx->predictor, w->samples, &ctx->ws, f);
    if (rc == SR_OK) {
        rc = sr_predict(&ctx->predictor, f, ctx->follows, &pred);
    }
    if (rc == SR_OK) {
        rc = sr_decider_update(&ctx->decider, w->end_s, pred.p_occupied, pred.count, &dec);
    }
    ctx->windows += 1;
    if (ctx->samples != NULL) {
        fwrite(w->samples, sizeof(float), (size_t)SR_WINDOW_SAMPLES * SR_N_SUB, ctx->samples);
    }
    fprintf(ctx->out, "%d,%.17g,%.17g", (int)w->segment, w->start_s, w->end_s);
    if (rc != SR_OK) {
        ctx->errors += 1;
        for (int i = 0; i < SR_N_MODEL_FEATURES + 6; ++i) {
            fputs(",nan", ctx->out);
        }
        fprintf(ctx->out, ",%d\n", rc);
        return;
    }
    for (int i = 0; i < SR_N_MODEL_FEATURES; ++i) {      /* f_calc_decorr is nan without a baseline */
        fprintf(ctx->out, ",%.17g", f[i]);
    }
    fprintf(ctx->out, ",%.17g,%d,%d,%d,%.17g,%d,0\n", pred.p_occupied, (int)pred.count, (int)dec.state,
            dec.device_on, dec.p_smooth, (int)dec.count);
}

/* Static: the pipeline and the run context are large (about 48 KB and 22 KB). */
static sr_pipeline_t g_pipe;
static run_ctx_t g_ctx;

static int mode_run(int argc, char **argv)
{
    const char *packets_path = argv[2], *out_path = argv[3], *samples_path = NULL;
    int amps = 0;
    g_ctx.follows = 1;
    for (int i = 4; i < argc; ++i) {
        if (strcmp(argv[i], "--amps") == 0) {
            amps = 1;
        } else if (strcmp(argv[i], "--samples") == 0 && i + 1 < argc) {
            samples_path = argv[++i];
        } else if (strcmp(argv[i], "--follows") == 0 && i + 1 < argc) {
            g_ctx.follows = atoi(argv[++i]) != 0;
        } else {
            fprintf(stderr, "unknown option %s\n", argv[i]);
            return 2;
        }
    }
    const sr_decision_config_t cfg = {SR_DECISION_SMOOTH_WINDOWS, SR_DECISION_ON_THRESHOLD,
                                      SR_DECISION_OFF_THRESHOLD, SR_DECISION_ON_WINDOWS,
                                      SR_DECISION_OFF_HOLD_S, SR_DECISION_FAULT_AFTER_S,
                                      SR_DECISION_COUNT_WINDOWS, SR_DECISION_OFF_RESET_WINDOWS,
                                      SR_DECISION_OFF_RESET_SPIKE_WINDOWS};
    if (sr_predictor_init(&g_ctx.predictor) != SR_OK || sr_decider_init(&g_ctx.decider, &cfg, 0, 0.0) != SR_OK
        || sr_pipeline_init(&g_pipe, SR_WARMUP_S) != SR_OK) {
        fprintf(stderr, "initialisation failed\n");
        return 2;
    }
    FILE *in = fopen(packets_path, "r");
    g_ctx.out = fopen(out_path, "w");
    g_ctx.samples = samples_path ? fopen(samples_path, "wb") : NULL;
    if (in == NULL || g_ctx.out == NULL || (samples_path && g_ctx.samples == NULL)) {
        fprintf(stderr, "cannot open input or output files\n");
        return 2;
    }
    fputs("segment,start_s,end_s", g_ctx.out);
    for (int i = 0; i < SR_N_FEATURES; ++i) {
        fprintf(g_ctx.out, ",%s", sr_feature_names[i]);
    }
    fputs("," SR_CAL_FEATURE_NAME, g_ctx.out);
    fputs(",p_occupied,count,state,device_on,p_smooth,vote_count,error\n", g_ctx.out);

    static char line[MAX_LINE];
    char *fields[MAX_FIELDS];
    const int want = 1 + (amps ? SR_N_SUB : SR_N_RAW);
    long line_no = 1;
    int status = 0;
    if (fgets(line, sizeof line, in) == NULL) {          /* header */
        fprintf(stderr, "empty packet file\n");
        status = 2;
    }
    while (status == 0 && fgets(line, sizeof line, in) != NULL) {
        ++line_no;
        if (split_csv(line, fields, MAX_FIELDS) != want) {
            fprintf(stderr, "line %ld: expected %d fields\n", line_no, want);
            status = 2;
            break;
        }
        long long ts;
        float amp[SR_N_SUB];
        if (parse_ll(fields[0], &ts) != 0) {
            fprintf(stderr, "line %ld: bad time stamp\n", line_no);
            status = 2;
            break;
        }
        if (amps) {
            for (int i = 0; i < SR_N_SUB && status == 0; ++i) {
                double v;
                if (parse_double(fields[1 + i], &v) != 0) {
                    status = 2;
                }
                amp[i] = (float)v;
            }
        } else {
            int8_t raw[SR_N_RAW];
            for (int i = 0; i < SR_N_RAW && status == 0; ++i) {
                long long v;
                if (parse_ll(fields[1 + i], &v) != 0 || v < -128 || v > 127) {
                    status = 2;
                }
                raw[i] = (int8_t)v;
            }
            if (status == 0) {
                sr_amplitude_from_raw(raw, amp);
            }
        }
        if (status != 0) {
            fprintf(stderr, "line %ld: bad CSI value\n", line_no);
            break;
        }
        sr_pipeline_push(&g_pipe, (uint32_t)(ts & 0xFFFFFFFFLL), amp, on_window, &g_ctx);   /* modulo 2^32 */
    }
    if (status == 0) {
        sr_pipeline_flush(&g_pipe, on_window, &g_ctx);
    }
    fclose(in);
    fclose(g_ctx.out);
    if (g_ctx.samples != NULL) {
        fclose(g_ctx.samples);
    }
    printf("windows %ld errors %ld\n", g_ctx.windows, g_ctx.errors);
    if (status != 0) {
        return status;
    }
    return g_ctx.errors ? 1 : 0;
}

/* ---------------------------------------------------------------- decorr */

/* BASELINE: SR_N_SUB numbers, one per line. SAMPLES: float32 windows (SR_WINDOW_SAMPLES x SR_N_SUB each).
 * OUT: "baseline,rc", then per window "rc,f_calc_decorr,level0,...,level51" (only "rc" on an error). */
static int mode_decorr(const char *baseline_path, const char *samples_path, const char *out_path)
{
    FILE *fb = fopen(baseline_path, "r");
    FILE *fs = fopen(samples_path, "rb");
    FILE *out = fopen(out_path, "w");
    if (fb == NULL || fs == NULL || out == NULL) {
        fprintf(stderr, "cannot open input or output files\n");
        return 2;
    }
    double profile[SR_N_SUB];
    static char line[MAX_LINE];
    int status = 0;
    for (int s = 0; s < SR_N_SUB && status == 0; ++s) {
        if (fgets(line, sizeof line, fb) == NULL) {
            status = 2;
            break;
        }
        line[strcspn(line, "\r\n")] = '\0';
        if (parse_double(line, &profile[s]) != 0) {
            status = 2;
        }
    }
    if (status != 0) {
        fprintf(stderr, "baseline file needs %d numbers\n", SR_N_SUB);
    } else {
        static sr_baseline_t base;
        static float window[SR_WINDOW_SAMPLES * SR_N_SUB];
        float col[SR_WINDOW_SAMPLES];
        int rc = sr_baseline_init(&base, profile);
        fprintf(out, "baseline,%d\n", rc);
        while (rc == SR_OK && fread(window, sizeof window, 1, fs) == 1) {
            double level[SR_N_SUB], value = 0.0;
            int wrc = sr_window_level(window, col, level);
            if (wrc == SR_OK) {
                wrc = sr_decorr(&base, level, &value);
            }
            if (wrc != SR_OK) {
                fprintf(out, "%d\n", wrc);
                continue;
            }
            fprintf(out, "0,%.17g", value);
            for (int s = 0; s < SR_N_SUB; ++s) {
                fprintf(out, ",%.17g", level[s]);
            }
            fputc('\n', out);
        }
    }
    fclose(fb);
    fclose(fs);
    fclose(out);
    return status;
}

/* ---------------------------------------------------------------- decide */

static void print_decision(FILE *out, char kind, int rc, const sr_decision_t *d)
{
    if (rc < 0 || (kind == 'c' && rc == 0)) {
        fprintf(out, "%c,%d\n", kind, rc);
        return;
    }
    fprintf(out, "%c,%d,%d,%d,%d,%.17g,%d,%d\n", kind, rc, (int)d->state, d->device_on, d->has_values,
            d->p_smooth, (int)d->count, d->changed);
}

static int mode_decide(const char *in_path, const char *out_path)
{
    FILE *in = fopen(in_path, "r");
    FILE *out = fopen(out_path, "w");
    if (in == NULL || out == NULL) {
        fprintf(stderr, "cannot open input or output files\n");
        return 2;
    }
    static char line[MAX_LINE];
    char *f[MAX_FIELDS];
    sr_decider_t d;
    int ready = 0, status = 0;
    while (status == 0 && fgets(line, sizeof line, in) != NULL) {
        int n = split_csv(line, f, MAX_FIELDS);
        double a[11];
        int bad = 0;
        for (int i = 1; i < n && i <= 11; ++i) {
            bad |= parse_double(f[i], &a[i - 1]);
        }
        sr_decision_t dec;
        if (strcmp(f[0], "config") == 0 && n == 12 && !bad) {
            sr_decision_config_t cfg = {(int32_t)a[0], a[1], a[2], (int32_t)a[3], a[4], a[5], (int32_t)a[6],
                                        (int32_t)a[7], (int32_t)a[8]};
            int rc = sr_decider_init(&d, &cfg, (int)a[9], a[10]);
            ready = rc == SR_OK;
            fprintf(out, "config,%d\n", rc);
        } else if (strcmp(f[0], "u") == 0 && n == 4 && !bad && ready) {
            int rc = sr_decider_update(&d, a[0], a[1], (int32_t)a[2], &dec);
            print_decision(out, 'u', rc, &dec);
        } else if (strcmp(f[0], "c") == 0 && n == 2 && !bad && ready) {
            int rc = sr_decider_check(&d, a[0], &dec);
            print_decision(out, 'c', rc, &dec);
        } else {
            fprintf(stderr, "bad decide line: %s\n", f[0]);
            status = 2;
        }
    }
    fclose(in);
    fclose(out);
    return status;
}

int main(int argc, char **argv)
{
    if (argc == 3 && strcmp(argv[1], "amp-table") == 0) {
        return mode_amp_table(argv[2]);
    }
    if (argc >= 4 && strcmp(argv[1], "run") == 0) {
        return mode_run(argc, argv);
    }
    if (argc == 4 && strcmp(argv[1], "decide") == 0) {
        return mode_decide(argv[2], argv[3]);
    }
    if (argc == 5 && strcmp(argv[1], "decorr") == 0) {
        return mode_decorr(argv[2], argv[3], argv[4]);
    }
    fprintf(stderr, "usage: %s amp-table OUT | run PACKETS OUT [--amps] [--samples FILE] [--follows 0|1]"
                    " | decide IN OUT | decorr BASELINE SAMPLES OUT\n", argv[0]);
    return 2;
}
