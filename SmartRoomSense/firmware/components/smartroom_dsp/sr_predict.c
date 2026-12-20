/*
 * sr_predict.c - features -> presence and count with the exported models. See sr_predict.h.
 */
#include "sr_predict.h"

#include <math.h>
#include <stddef.h>
#include <string.h>

#include "sr_trees.h"

#ifndef SR_MODEL_USES_BASELINE
#error "sr_model_data.h is older than sr_predict.c: rerun python -m src.deploy.export_model"
#endif
#if SR_MODEL_USES_BASELINE && SR_BASELINE_N != SR_N_SUB
#error "the exported baseline profile must have one value per subcarrier"
#endif

/* Index of `name` in the feature vector (sr_feature_names, then f_calc_decorr if the models were
 * exported with a baseline), or -1. */
static int32_t feature_index(const char *name)
{
    for (int32_t i = 0; i < SR_N_FEATURES; ++i) {
        if (strcmp(sr_feature_names[i], name) == 0) {
            return i;
        }
    }
    if (SR_MODEL_USES_BASELINE && strcmp(name, SR_CAL_FEATURE_NAME) == 0) {
        return SR_F_CALC_DECORR;
    }
    return -1;
}

/* Column of class `label` in the count model, or -1. */
static int32_t class_column(int32_t label)
{
    for (int32_t c = 0; c < SR_COUNT_N_CLASSES; ++c) {
        if (sr_count_classes[c] == label) {
            return c;
        }
    }
    return -1;
}

int sr_predictor_init(sr_predictor_t *pr)
{
    if (pr == NULL) {
        return SR_ERR_ARG;
    }
    if (sr_forest_check(&sr_presence_model) != SR_OK || sr_forest_check(&sr_count_model) != SR_OK
        || sr_presence_model.n_features != SR_PRESENCE_N_FEATURES
        || sr_count_model.n_features != SR_COUNT_N_FEATURES
        || sr_count_model.n_outputs != SR_COUNT_N_CLASSES) {
        return SR_ERR_MODEL;
    }
    for (int32_t i = 0; i < SR_PRESENCE_N_FEATURES; ++i) {
        pr->presence_index[i] = feature_index(sr_presence_feature_names[i]);
        if (pr->presence_index[i] < 0) {
            return SR_ERR_MODEL;
        }
    }
    for (int32_t i = 0; i < SR_COUNT_N_FEATURES; ++i) {
        pr->count_index[i] = feature_index(sr_count_feature_names[i]);
        if (pr->count_index[i] < 0) {
            return SR_ERR_MODEL;
        }
    }
    pr->one_col = class_column(1);
    pr->two_col = class_column(2);
    pr->uses_baseline = SR_MODEL_USES_BASELINE;
#if SR_MODEL_USES_BASELINE
    if (sr_baseline_init(&pr->baseline, sr_baseline_profile) != SR_OK) {
        return SR_ERR_MODEL;
    }
#endif
    return SR_OK;
}

int sr_model_features(const sr_predictor_t *pr, const float *samples, sr_features_ws_t *ws,
                      double features[SR_N_MODEL_FEATURES])
{
    if (pr == NULL || samples == NULL || ws == NULL || features == NULL) {
        return SR_ERR_ARG;
    }
    int rc = sr_window_features(samples, ws, features);
    if (rc != SR_OK) {
        return rc;
    }
    features[SR_F_CALC_DECORR] = NAN;                 /* not used by models without a baseline */
    if (pr->uses_baseline) {
        double level[SR_N_SUB];
        rc = sr_window_level(samples, ws->col, level);  /* ws->col is free again after sr_window_features */
        if (rc == SR_OK) {
            rc = sr_decorr(&pr->baseline, level, &features[SR_F_CALC_DECORR]);
        }
    }
    return rc;
}

int sr_predict(const sr_predictor_t *pr, const double features[SR_N_MODEL_FEATURES], int follows_presence,
               sr_prediction_t *out)
{
    if (pr == NULL || features == NULL || out == NULL) {
        return SR_ERR_ARG;
    }
    if (follows_presence && (pr->one_col < 0 || pr->two_col < 0)) {
        return SR_ERR_MODEL;
    }
    float xp[SR_PRESENCE_N_FEATURES];
    float xc[SR_COUNT_N_FEATURES];
    for (int32_t i = 0; i < SR_PRESENCE_N_FEATURES; ++i) {
        xp[i] = (float)features[pr->presence_index[i]];
    }
    for (int32_t i = 0; i < SR_COUNT_N_FEATURES; ++i) {
        xc[i] = (float)features[pr->count_index[i]];
    }
    int rc = sr_lgbm_predict(&sr_presence_model, xp, &out->p_occupied);
    if (rc != SR_OK) {
        return rc;
    }
    int32_t best = 0;
    rc = sr_rf_predict(&sr_count_model, xc, out->count_proba, &best);
    if (rc != SR_OK) {
        return rc;
    }
    out->occupied = out->p_occupied >= SR_PRESENCE_THRESHOLD;
    if (!follows_presence) {
        out->count = sr_count_classes[best];
    } else if (!out->occupied) {
        out->count = 0;
    } else {
        out->count = (out->count_proba[pr->two_col] > out->count_proba[pr->one_col]) ? 2 : 1;
    }
    return SR_OK;
}
