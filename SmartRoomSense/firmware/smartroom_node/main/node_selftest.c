/* Start-up self-test (see node_selftest.h). */
#include "node_selftest.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#include "selftest_data.h"
#include "sr_model_data.h"

/* State shared with the window callback while one case runs. */
typedef struct {
    const node_selftest_case_t *test;
    int32_t next;                       /* index of the next expected window */
    sr_features_ws_t *ws;
    const sr_predictor_t *pr;
    node_selftest_result_t *result;
} case_ctx_t;

/* Count a failed check; keep the text of the first one. */
static void fail(node_selftest_result_t *r, const char *fmt, ...)
{
    if (r->failures == 0) {
        va_list args;
        va_start(args, fmt);
        vsnprintf(r->first_failure, sizeof(r->first_failure), fmt, args);
        va_end(args);
    }
    ++r->failures;
}

/* Pipeline callback: compare one window's time, features and prediction with Python's. */
static void on_window(const sr_window_t *w, void *arg)
{
    case_ctx_t *ctx = (case_ctx_t *)arg;
    node_selftest_result_t *r = ctx->result;
    const node_selftest_case_t *t = ctx->test;
    const int32_t k = ctx->next++;
    if (k >= t->n_windows) {
        fail(r, "%s: extra window %d", t->name, (int)k);
        return;
    }
    const node_selftest_window_t *e = &t->windows[k];
    if (w->segment != e->segment || w->end_s != e->end_s) {
        fail(r, "%s w%d: segment/time %d/%.17g, expected %d/%.17g", t->name, (int)k,
             (int)w->segment, w->end_s, (int)e->segment, e->end_s);
    }

    double f[SR_N_FEATURES];
    int rc = sr_window_features(w->samples, ctx->ws, f);
    if (rc != SR_OK) {
        fail(r, "%s w%d: features error %d", t->name, (int)k, rc);
        return;
    }
    for (int i = 0; i < SR_N_FEATURES; ++i) {
        const double d = fabs(f[i] - e->features[i]) / (1.0 + fabs(e->features[i]));
        if (d > r->max_feature_diff) {
            r->max_feature_diff = d;
        }
        if (!(d <= NODE_SELFTEST_FEATURE_TOL)) {          /* also catches NaN */
            fail(r, "%s w%d: %s = %.9g, expected %.9g", t->name, (int)k, sr_feature_names[i],
                 f[i], e->features[i]);
        }
    }

    sr_prediction_t pred;
    rc = sr_predict(ctx->pr, f, 1, &pred);
    if (rc != SR_OK) {
        fail(r, "%s w%d: predict error %d", t->name, (int)k, rc);
        return;
    }
    const double dp = fabs(pred.p_occupied - e->p_occupied);
    if (dp > r->max_p_diff) {
        r->max_p_diff = dp;
    }
    if (!(dp <= NODE_SELFTEST_P_TOL)) {
        fail(r, "%s w%d: p_occupied %.9f, expected %.9f", t->name, (int)k, pred.p_occupied, e->p_occupied);
    }
    if (pred.count != e->count) {
        fail(r, "%s w%d: count %d, expected %d", t->name, (int)k, (int)pred.count, (int)e->count);
    }
    ++r->windows;
}

int node_selftest_run(sr_pipeline_t *pipe, sr_features_ws_t *ws, const sr_predictor_t *pr,
                      node_selftest_result_t *result)
{
    memset(result, 0, sizeof(*result));
    if (pipe == NULL || ws == NULL || pr == NULL) {
        fail(result, "NULL argument");
        return 0;
    }
    if (strcmp(SR_MODEL_ID, NODE_SELFTEST_MODEL_ID) != 0) {
        fail(result, "self-test data is for model %s, board runs %s: rerun export_selftest",
             NODE_SELFTEST_MODEL_ID, SR_MODEL_ID);
    }

    for (int c = 0; c < NODE_SELFTEST_N_CASES; ++c) {
        const node_selftest_case_t *t = &node_selftest_cases[c];
        case_ctx_t ctx = { t, 0, ws, pr, result };
        if (sr_pipeline_init(pipe, SR_WARMUP_S) != SR_OK) {
            fail(result, "pipeline init failed");
            break;
        }
        for (int32_t i = 0; i < t->n_packets; ++i) {
            float amp[SR_N_SUB];
            sr_amplitude_from_raw(t->raw[i], amp);
            if (sr_pipeline_push(pipe, t->timestamps[i], amp, on_window, &ctx) < 0) {
                fail(result, "%s: push error at packet %d", t->name, (int)i);
                break;
            }
        }
        if (ctx.next != t->n_windows) {
            fail(result, "%s: %d windows, expected %d", t->name, (int)ctx.next, (int)t->n_windows);
        }
        ++result->cases;
    }

    sr_pipeline_init(pipe, SR_WARMUP_S);       /* hand back a clean stream */
    return result->failures == 0;
}
