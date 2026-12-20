/*
 * sr_calib.h - the calibration feature f_calc_decorr of src/realtime/calibration.py, plain C99.
 *
 * A model adapted to a new place (calibration.save_adapted_model) uses one feature on top of the 13 of
 * sr_features: how much the shape of the window's per-subcarrier level differs from the empty room.
 *   level[s]       = float32 median over time of subcarrier s (calibration.window_level), as a double
 *   f_calc_decorr  = 1 - Pearson correlation(level, baseline profile)  (Baseline.decorr_of_level)
 * It lies in [0, 2]; 0 means the same shape as the empty room.
 *
 * Precision: the level and both means are bit-exact with numpy. numpy takes the two dot products
 * (np.linalg.norm and @) from BLAS, whose summation order depends on the CPU, so they are summed in
 * plain order here; f_calc_decorr then agrees with Python to about 1e-15 (checked by tests/test_calib_c.py).
 *
 * Usage:
 *     sr_baseline_t base;                          // once, from the exported baseline profile
 *     sr_baseline_init(&base, profile);
 *     sr_window_level(window->samples, col, level);  // per window
 *     sr_decorr(&base, level, &value);
 */
#ifndef SR_CALIB_H
#define SR_CALIB_H

#include "sr_dsp_consts.h"
#include "sr_status.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SR_CAL_FEATURE_NAME "f_calc_decorr"   /* calibration.CAL_FEATURE */

/* Empty-room reference, prepared once: the profile minus its mean, and the norm of that. */
typedef struct {
    double ref[SR_N_SUB];
    double ref_norm;
} sr_baseline_t;

/* profile[SR_N_SUB] (calibration baseline_profile.npy) -> *b.
 * Returns SR_OK, SR_ERR_ARG (NULL pointer) or SR_ERR_MODEL (a non-finite value, or a flat profile:
 * correlation undefined), like calibration.Baseline's checks. */
int sr_baseline_init(sr_baseline_t *b, const double profile[SR_N_SUB]);

/* samples[SR_WINDOW_SAMPLES * SR_N_SUB] (row-major time x subcarrier, as from sr_pipeline) -> level[SR_N_SUB].
 * col: scratch for one subcarrier (it is sorted). Returns SR_OK, SR_ERR_ARG (NULL pointer) or
 * SR_ERR_INPUT (a non-finite sample; sr_window_features refuses such a window as well). */
int sr_window_level(const float *samples, float col[SR_WINDOW_SAMPLES], double level[SR_N_SUB]);

/* level[SR_N_SUB] -> *out = f_calc_decorr. Returns SR_OK, SR_ERR_ARG (NULL pointer) or SR_ERR_INPUT
 * (a non-finite level, or a flat window level: correlation undefined, as in decorr_of_level). */
int sr_decorr(const sr_baseline_t *b, const double level[SR_N_SUB], double *out);

#ifdef __cplusplus
}
#endif

#endif /* SR_CALIB_H */
