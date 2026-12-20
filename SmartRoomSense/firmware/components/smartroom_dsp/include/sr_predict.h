/*
 * sr_predict.h - window features -> presence and count, with the exported models (smartroom_model).
 *
 * A port of src/realtime/predict.py OccupancyModel.predict: each model gets its own features in its
 * own order (matched by name at start-up), p_occupied >= SR_PRESENCE_THRESHOLD means occupied, and
 * the count is the most likely class - or, when the count follows presence (as the dashboard does),
 * 0 if not occupied, else the more likely of 1 and 2 (a tie counts as 1).
 */
#ifndef SR_PREDICT_H
#define SR_PREDICT_H

#include <stdint.h>

#include "sr_dsp_consts.h"
#include "sr_model_data.h"
#include "sr_status.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int32_t presence_index[SR_PRESENCE_N_FEATURES];   /* model input i = features[presence_index[i]] */
    int32_t count_index[SR_COUNT_N_FEATURES];
    int32_t one_col;                                  /* count-model column of class 1 (-1 if none) */
    int32_t two_col;                                  /* count-model column of class 2 (-1 if none) */
} sr_predictor_t;

typedef struct {
    double p_occupied;
    int occupied;
    int32_t count;                                    /* people */
    double count_proba[SR_COUNT_N_CLASSES];           /* in sr_count_classes order */
} sr_prediction_t;

/* Match the models' feature names to sr_feature_names and check both models (sr_forest_check).
 * Returns SR_OK, SR_ERR_ARG, or SR_ERR_MODEL if a feature is unknown or a model is inconsistent. */
int sr_predictor_init(sr_predictor_t *pr);

/* features[SR_N_FEATURES] (sr_window_features) -> *out. follows_presence: see the header comment.
 * Returns SR_OK, SR_ERR_ARG, SR_ERR_INPUT (non-finite feature) or SR_ERR_MODEL (follows_presence
 * without classes 1 and 2). */
int sr_predict(const sr_predictor_t *pr, const double features[SR_N_FEATURES], int follows_presence,
               sr_prediction_t *out);

#ifdef __cplusplus
}
#endif

#endif /* SR_PREDICT_H */
