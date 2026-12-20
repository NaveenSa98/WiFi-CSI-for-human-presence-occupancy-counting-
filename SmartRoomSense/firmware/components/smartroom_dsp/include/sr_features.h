/*
 * sr_features.h - the 13 window features of src/realtime/features.py, plain C99.
 *
 * Input: one window from sr_pipeline (SR_WINDOW_SAMPLES x SR_N_SUB float32, before normalisation).
 * Output: the features in sr_feature_names order (SR_F_* indices), as doubles.
 * Float32 features use numpy's float32 arithmetic in numpy's order; the spectral features use double
 * precision like numpy, with a direct DFT of the bins they need instead of an FFT (equal to ~1e-15),
 * and corr_mean uses an exact identity instead of the 52 x 52 correlation matrix.
 */
#ifndef SR_FEATURES_H
#define SR_FEATURES_H

#include "sr_dsp_consts.h"
#include "sr_status.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Scratch memory for sr_window_features (about 21 KB): keep it static, not on a task stack. */
typedef struct {
    float x[SR_WINDOW_SAMPLES * SR_N_SUB];   /* normalised window; first used to sort for the median */
    float col[SR_WINDOW_SAMPLES];            /* one subcarrier over time, for its medians */
} sr_features_ws_t;

/* samples[SR_WINDOW_SAMPLES * SR_N_SUB] (row-major time x subcarrier) -> out[SR_N_FEATURES].
 * Returns SR_OK, SR_ERR_ARG (NULL pointer) or SR_ERR_INPUT (a non-finite sample, or a window median
 * that is not positive: no usable signal). */
int sr_window_features(const float *samples, sr_features_ws_t *ws, double out[SR_N_FEATURES]);

#ifdef __cplusplus
}
#endif

#endif /* SR_FEATURES_H */
