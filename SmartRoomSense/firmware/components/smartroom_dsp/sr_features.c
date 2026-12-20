/*
 * sr_features.c - window features, a port of src/realtime/features.py. See sr_features.h.
 *
 * numpy facts this code relies on (checked against numpy 2.5 in src/deploy/parity.py):
 *  - a sum over the time axis of a (time, subcarrier) float32 array adds the rows in order;
 *  - a mean over the 52 subcarriers is numpy's pairwise sum (sr_np_mean_f32);
 *  - an even-length median is the float32 mean of the two middle values;
 *  - float32 x float64 (centred * Hann window) is computed in float64.
 * Stack use: about 3 KB.
 */
#include "sr_features.h"

#include <math.h>
#include <stddef.h>
#include <string.h>

#include "sr_npmath.h"

#define N_T SR_WINDOW_SAMPLES
#define N_S SR_N_SUB
#define AT(x, t, s) ((x)[(t) * N_S + (s)])

/* Per-subcarrier mean |x[t+lag] - x[t]| over time (features.py _mean_change, squared=False). */
static float mean_abs_change(const float *x, int s, int lag)
{
    float acc = 0.0f;
    for (int t = 0; t + lag < N_T; ++t) {
        acc += fabsf(AT(x, t + lag, s) - AT(x, t, s));
    }
    return acc / (float)(N_T - lag);
}

/* Per-subcarrier sqrt(mean (x[t+lag] - x[t])^2) over time (_mean_change, squared=True). */
static float rms_change(const float *x, int s, int lag)
{
    float acc = 0.0f;
    for (int t = 0; t + lag < N_T; ++t) {
        float d = AT(x, t + lag, s) - AT(x, t, s);
        acc += d * d;
    }
    return sqrtf(acc / (float)(N_T - lag));
}

int sr_window_features(const float *samples, sr_features_ws_t *ws, double out[SR_N_FEATURES])
{
    if (samples == NULL || ws == NULL || out == NULL) {
        return SR_ERR_ARG;
    }
    for (int i = 0; i < N_T * N_S; ++i) {
        if (!isfinite(samples[i])) {
            return SR_ERR_INPUT;
        }
    }

    /* normalise (version A): divide the whole window by its median */
    float *x = ws->x;
    memcpy(x, samples, sizeof ws->x);
    float level = sr_np_median_f32(x, N_T * N_S);             /* sorts x: refilled just below */
    if (!(level > 0.0f) || !isfinite(level)) {
        return SR_ERR_INPUT;
    }
    for (int i = 0; i < N_T * N_S; ++i) {
        x[i] = samples[i] / level;
    }

    float mean[N_S], std[N_S], mad[N_S], ad50[N_S], ad500[N_S], rms500[N_S], denom[N_S];
    double power[SR_DFT_BINS];
    double v[N_T];
    memset(power, 0, sizeof power);

    for (int s = 0; s < N_S; ++s) {
        /* spread over time: mean, std (ddof 0), median absolute deviation */
        float acc = 0.0f;
        for (int t = 0; t < N_T; ++t) {
            acc += AT(x, t, s);
        }
        mean[s] = acc / (float)N_T;
        float ss = 0.0f;
        for (int t = 0; t < N_T; ++t) {
            float d = AT(x, t, s) - mean[s];
            ss += d * d;
        }
        std[s] = sqrtf(ss / (float)N_T);

        for (int t = 0; t < N_T; ++t) {
            ws->col[t] = AT(x, t, s);
        }
        float med = sr_np_median_f32(ws->col, N_T);
        for (int t = 0; t < N_T; ++t) {
            ws->col[t] = fabsf(AT(x, t, s) - med);
        }
        mad[s] = sr_np_median_f32(ws->col, N_T);

        /* changes over 1 sample (50 ms) and 10 samples (500 ms) */
        ad50[s] = mean_abs_change(x, s, 1);
        ad500[s] = mean_abs_change(x, s, 10);
        rms500[s] = rms_change(x, s, 10);

        /* Hann-windowed power spectrum of the centred signal (float64), summed over subcarriers */
        for (int t = 0; t < N_T; ++t) {
            v[t] = (double)(AT(x, t, s) - mean[s]) * sr_hann[t];
        }
        for (int k = 0; k < SR_DFT_BINS; ++k) {
            double re = 0.0, im = 0.0;
            for (int t = 0; t < N_T; ++t) {
                int m = (k * t) % N_T;
                re += v[t] * sr_dft_cos[m];
                im -= v[t] * sr_dft_sin[m];
            }
            power[k] += re * re + im * im;
        }

        /* correlation: std of the centred signal (numpy recomputes its mean), + eps in float32 */
        float cm = 0.0f;
        for (int t = 0; t < N_T; ++t) {
            cm += AT(x, t, s) - mean[s];
        }
        cm = cm / (float)N_T;
        float css = 0.0f;
        for (int t = 0; t < N_T; ++t) {
            float d = (AT(x, t, s) - mean[s]) - cm;
            css += d * d;
        }
        denom[s] = sqrtf(css / (float)N_T) + SR_EPS_STD;
    }

    /* mean of the off-diagonal correlations: with z = standardised signals and S_t = sum_s z[t][s],
     * sum of all entries of z^T z = sum_t S_t^2 and its diagonal = sum_t sum_s z[t][s]^2 */
    double sum_s2 = 0.0, sum_z2 = 0.0;
    for (int t = 0; t < N_T; ++t) {
        double row = 0.0;
        for (int s = 0; s < N_S; ++s) {
            float z = (AT(x, t, s) - mean[s]) / denom[s];
            row += (double)z;
            sum_z2 += (double)z * (double)z;
        }
        sum_s2 += row * row;
    }
    double corr_mean = (sum_s2 - sum_z2) / (double)N_T / ((double)N_S * (double)(N_S - 1));

    /* band powers, slow-to-fast ratio and spectral entropy (power averaged over subcarriers) */
    for (int k = 0; k < SR_DFT_BINS; ++k) {
        power[k] /= (double)N_S;
    }
    double band[4] = {0.0, 0.0, 0.0, 0.0};
    const int lo[4] = {SR_F_POWER_0TO0P5HZ_LO, SR_F_POWER_0P5TO1HZ_LO, SR_F_POWER_1TO3HZ_LO, SR_F_POWER_3TO5HZ_LO};
    const int hi[4] = {SR_F_POWER_0TO0P5HZ_HI, SR_F_POWER_0P5TO1HZ_HI, SR_F_POWER_1TO3HZ_HI, SR_F_POWER_3TO5HZ_HI};
    for (int b = 0; b < 4; ++b) {
        for (int k = lo[b]; k < hi[b]; ++k) {
            band[b] += power[k];
        }
    }
    double used_total = 0.0;
    for (int k = SR_USABLE_LO; k < SR_USABLE_HI; ++k) {
        used_total += power[k];
    }
    double entropy = 0.0;
    for (int k = SR_USABLE_LO; k < SR_USABLE_HI; ++k) {
        double share = power[k] / (used_total + SR_EPS_RATIO);
        entropy -= share * log2(share + SR_EPS_RATIO);
    }
    entropy /= log2((double)(SR_USABLE_HI - SR_USABLE_LO));

    int active = 0;
    float ad50_max = ad50[0];
    for (int s = 0; s < N_S; ++s) {
        active += std[s] > SR_ACTIVE_STD;
        if (ad50[s] > ad50_max) {
            ad50_max = ad50[s];
        }
    }

    out[SR_F_STD_MEAN] = sr_np_mean_f32(std, N_S);
    out[SR_F_MAD_MEAN] = sr_np_mean_f32(mad, N_S);
    out[SR_F_ABSDIFF_50MS_MEAN] = sr_np_mean_f32(ad50, N_S);
    out[SR_F_ABSDIFF_50MS_MAX] = ad50_max;
    out[SR_F_ABSDIFF_500MS_MEAN] = sr_np_mean_f32(ad500, N_S);
    out[SR_F_RMSDIFF_500MS_MEAN] = sr_np_mean_f32(rms500, N_S);
    out[SR_F_POWER_0TO0P5HZ] = band[0];
    out[SR_F_POWER_0P5TO1HZ] = band[1];
    out[SR_F_POWER_1TO3HZ] = band[2];
    out[SR_F_SLOW_TO_FAST] = (band[0] + band[1]) / (band[3] + SR_EPS_RATIO);
    out[SR_F_SPECTRAL_ENTROPY] = entropy;
    out[SR_F_CORR_MEAN] = corr_mean;
    out[SR_F_ACTIVE_SHARE] = (double)active / (double)N_S;
    return SR_OK;
}
