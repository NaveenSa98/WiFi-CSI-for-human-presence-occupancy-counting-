/*
 * sr_predict.h - window features -> presence and count, with the exported models (smartroom_model).
 *
 * A port of src/realtime/predict.py OccupancyModel (features_of + predict): each model gets its own
 * features in its own order (matched by name at start-up), p_occupied >= SR_PRESENCE_THRESHOLD means
 * occupied, and the count is the most likely class - or, when the count follows presence (as the
 * dashboard does), 0 if not occupied, else the more likely of 1 and 2 (a tie counts as 1).
 *
 * Feature vector: the SR_N_FEATURES window features (sr_features, SR_F_* order), then f_calc_decorr at
 * SR_F_CALC_DECORR. f_calc_decorr is only computed for models adapted to a place (the export sets
 * SR_MODEL_USES_BASELINE and writes sr_baseline_profile); otherwise that slot is NaN and no model reads it.
 */
#ifndef SR_PREDICT_H
#define SR_PREDICT_H

#include <stdint.h>

#include "sr_calib.h"
#include "sr_dsp_consts.h"
#include "sr_features.h"
#include "sr_model_data.h"
#include "sr_status.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SR_F_CALC_DECORR SR_N_FEATURES              /* index of f_calc_decorr in the feature vector */
#define SR_N_MODEL_FEATURES (SR_N_FEATURES + 1)

typedef struct {
    int32_t presence_index[SR_PRESENCE_N_FEATURES];   /* model input i = features[presence_index[i]] */
    int32_t count_index[SR_COUNT_N_FEATURES];
    int32_t one_col;                                  /* count-model column of class 1 (-1 if none) */
    int32_t two_col;                                  /* count-model column of class 2 (-1 if none) */
    int32_t uses_baseline;                            /* 1: compute f_calc_decorr against `baseline` */
    sr_baseline_t baseline;
} sr_predictor_t;

typedef struct {
    double p_occupied;
    int occupied;
    int32_t count;                                    /* people */
    double count_proba[SR_COUNT_N_CLASSES];           /* in sr_count_classes order */
} sr_prediction_t;

/* Match the models' feature names, prepare the baseline (adapted models) and check both models
 * (sr_forest_check). Returns SR_OK, SR_ERR_ARG, or SR_ERR_MODEL if a feature is unknown, the baseline
 * is unusable or a model is inconsistent. */
int sr_predictor_init(sr_predictor_t *pr);

/* One window (sr_window_t.samples) -> every feature the models need (OccupancyModel.features_of).
 * ws: scratch (sr_features.h). Returns SR_OK, SR_ERR_ARG or SR_ERR_INPUT (see sr_window_features, sr_decorr). */
int sr_model_features(const sr_predictor_t *pr, const float *samples, sr_features_ws_t *ws,
                      double features[SR_N_MODEL_FEATURES]);

/* features[SR_N_MODEL_FEATURES] (sr_model_features) -> *out. follows_presence: see the header comment.
 * Returns SR_OK, SR_ERR_ARG, SR_ERR_INPUT (non-finite feature) or SR_ERR_MODEL (follows_presence
 * without classes 1 and 2). */
int sr_predict(const sr_predictor_t *pr, const double features[SR_N_MODEL_FEATURES], int follows_presence,
               sr_prediction_t *out);

#ifdef __cplusplus
}
#endif

#endif /* SR_PREDICT_H */
