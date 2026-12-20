/*
 * sr_calib.c - the calibration feature f_calc_decorr, a port of src/realtime/calibration.py. See sr_calib.h.
 *
 * numpy facts this code relies on (the same ones sr_features.c relies on):
 *  - np.median over the time axis of a float32 window is, per subcarrier, the float32 mean of the two
 *    middle values (100 samples: an even count) - sr_np_median_f32;
 *  - ndarray.mean of 52 float64 values is numpy's pairwise sum divided by 52 - sr_np_sum_f64.
 * Stack use: under 1 KB.
 */
#include "sr_calib.h"

#include <math.h>
#include <stddef.h>

#include "sr_npmath.h"

#define N_T SR_WINDOW_SAMPLES
#define N_S SR_N_SUB

/* Sum of a[i] * b[i] in index order (numpy uses BLAS here; see the precision note in sr_calib.h). */
static double dot(const double *a, const double *b)
{
    double acc = 0.0;
    for (int i = 0; i < N_S; ++i) {
        acc += a[i] * b[i];
    }
    return acc;
}

/* out = in - mean(in), the profile centred as calibration._centred does; returns the norm of out. */
static double centre(const double in[N_S], double out[N_S])
{
    const double mean = sr_np_sum_f64(in, N_S) / (double)N_S;
    for (int s = 0; s < N_S; ++s) {
        out[s] = in[s] - mean;
    }
    return sqrt(dot(out, out));
}

/* 1 if every one of the n values is finite. */
static int all_finite(const double *a, int n)
{
    for (int i = 0; i < n; ++i) {
        if (!isfinite(a[i])) {
            return 0;
        }
    }
    return 1;
}

int sr_baseline_init(sr_baseline_t *b, const double profile[SR_N_SUB])
{
    if (b == NULL || profile == NULL) {
        return SR_ERR_ARG;
    }
    if (!all_finite(profile, N_S)) {
        return SR_ERR_MODEL;
    }
    b->ref_norm = centre(profile, b->ref);
    if (b->ref_norm == 0.0) {
        return SR_ERR_MODEL;
    }
    return SR_OK;
}

int sr_window_level(const float *samples, float col[SR_WINDOW_SAMPLES], double level[SR_N_SUB])
{
    if (samples == NULL || col == NULL || level == NULL) {
        return SR_ERR_ARG;
    }
    for (int i = 0; i < N_T * N_S; ++i) {
        if (!isfinite(samples[i])) {
            return SR_ERR_INPUT;
        }
    }
    for (int s = 0; s < N_S; ++s) {
        for (int t = 0; t < N_T; ++t) {
            col[t] = samples[t * N_S + s];
        }
        level[s] = (double)sr_np_median_f32(col, N_T);   /* median in float32, then cast */
    }
    return SR_OK;
}

int sr_decorr(const sr_baseline_t *b, const double level[SR_N_SUB], double *out)
{
    if (b == NULL || level == NULL || out == NULL) {
        return SR_ERR_ARG;
    }
    if (!all_finite(level, N_S)) {
        return SR_ERR_INPUT;
    }
    double centred[N_S];
    const double norm = centre(level, centred);
    if (norm == 0.0) {
        return SR_ERR_INPUT;
    }
    /* calibration.py: 1.0 - centred @ ref / (norm * ref_norm), evaluated left to right */
    *out = 1.0 - dot(centred, b->ref) / (norm * b->ref_norm);
    return SR_OK;
}
