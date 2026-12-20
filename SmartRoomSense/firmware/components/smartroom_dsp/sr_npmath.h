/*
 * sr_npmath.h - private helpers that reproduce numpy's float32 arithmetic order (smartroom_dsp only).
 */
#ifndef SR_NPMATH_H
#define SR_NPMATH_H

#include <stdlib.h>

/* numpy's pairwise_sum for a contiguous float32 array of n <= 128 values (what ndarray.sum / mean use):
 * fewer than 8 values are added in order; otherwise 8 running sums over strided elements are combined
 * as ((r0+r1)+(r2+r3)) + ((r4+r5)+(r6+r7)) and the remaining n % 8 values are added in order. */
static inline float sr_np_sum_f32(const float *a, int n)
{
    if (n < 8) {
        float res = 0.0f;
        for (int i = 0; i < n; ++i) {
            res += a[i];
        }
        return res;
    }
    float r[8];
    for (int k = 0; k < 8; ++k) {
        r[k] = a[k];
    }
    int i = 8;
    for (; i < n - (n % 8); i += 8) {
        for (int k = 0; k < 8; ++k) {
            r[k] += a[i + k];
        }
    }
    float res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; ++i) {
        res += a[i];
    }
    return res;
}

/* The same pairwise_sum for a contiguous float64 array of n <= 128 values (numpy uses one algorithm
 * for both types; only the accumulator type differs). */
static inline double sr_np_sum_f64(const double *a, int n)
{
    if (n < 8) {
        double res = 0.0;
        for (int i = 0; i < n; ++i) {
            res += a[i];
        }
        return res;
    }
    double r[8];
    for (int k = 0; k < 8; ++k) {
        r[k] = a[k];
    }
    int i = 8;
    for (; i < n - (n % 8); i += 8) {
        for (int k = 0; k < 8; ++k) {
            r[k] += a[i + k];
        }
    }
    double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; ++i) {
        res += a[i];
    }
    return res;
}

/* numpy mean of a contiguous float32 array of n <= 128 values. */
static inline float sr_np_mean_f32(const float *a, int n)
{
    return sr_np_sum_f32(a, n) / (float)n;
}

/* qsort comparator for finite floats. */
static inline int sr_cmp_float(const void *pa, const void *pb)
{
    float a = *(const float *)pa, b = *(const float *)pb;
    return (a > b) - (a < b);
}

/* numpy median of n finite floats (sorts buf in place): the middle value, or for an even n the float32
 * mean of the two middle values, (a + b) / 2. */
static inline float sr_np_median_f32(float *buf, int n)
{
    qsort(buf, (size_t)n, sizeof buf[0], sr_cmp_float);
    if (n % 2 == 1) {
        return buf[n / 2];
    }
    return (buf[n / 2 - 1] + buf[n / 2]) / 2.0f;
}

#endif /* SR_NPMATH_H */
