/*
 * sr_pipeline.c - streaming CSI preprocessing, a port of src/realtime/stream.py. See sr_pipeline.h.
 *
 * Every expression keeps numpy's types and order of operations (float32 where stream.py uses float32,
 * double where it uses float64), so the output windows match Python exactly.
 */
#include "sr_pipeline.h"

#include <math.h>
#include <string.h>

#include "sr_npmath.h"

/* Compile-time checks of the assumptions below (C99 has no static_assert). */
typedef char sr_check_ring_size[(SR_SPIKE_RING >= 2 * SR_SPIKE_LOOKAHEAD + 1
                                 && (SR_SPIKE_RING & (SR_SPIKE_RING - 1)) == 0) ? 1 : -1];
typedef char sr_check_spike_width[(SR_SPIKE_WIDTH == 2 * SR_SPIKE_HALF + 1 && SR_SPIKE_WIDTH <= 15) ? 1 : -1];

/* ---------------------------------------------------------------- amplitudes (parse.py) */

float sr_amplitude(int real, int imag)
{
    float a = fabsf((float)real);
    float b = fabsf((float)imag);
    float big = (a > b) ? a : b;
    float small = (a > b) ? b : a;
    if (big == 0.0f) {
        return 0.0f;
    }
    float r = small / big;
    float one_plus_r2 = (float)((double)r * (double)r + 1.0);   /* r*r is exact in double: one rounding */
    return big * sqrtf(one_plus_r2);
}

void sr_amplitude_from_raw(const int8_t raw[SR_N_RAW], float amp[SR_N_SUB])
{
    for (int i = 0; i < SR_N_SUB; ++i) {
        int pos = sr_kept_positions[i];
        amp[i] = sr_amplitude(raw[2 * pos + 1], raw[2 * pos]);    /* pairs are (imag, real) */
    }
}

/* ---------------------------------------------------------------- helpers */

/* Ring slot of packet j of the segment (j >= 0). */
static int slot(int64_t j)
{
    return (int)(j & (SR_SPIKE_RING - 1));
}

/* min(max(j, 0), upper), as stream.py clamps packet indices at the segment edges. */
static int64_t clamp_index(int64_t j, int64_t upper)
{
    if (j < 0) {
        return 0;
    }
    return (j > upper) ? upper : j;
}

/* Sort n (<= 15) floats in place (insertion sort); the middle value is all the filter needs. */
static void sort_small(float *v, int n)
{
    for (int i = 1; i < n; ++i) {
        float x = v[i];
        int j = i - 1;
        while (j >= 0 && v[j] > x) {
            v[j + 1] = v[j];
            --j;
        }
        v[j + 1] = x;
    }
}

/* Grid time k of the segment: start + k * delta, as np.arange generates it. */
static double grid_time(const sr_segment_t *s, int64_t k)
{
    return s->rs_start + (double)k * s->rs_delta;
}

static void segment_init(sr_segment_t *s, int32_t index)
{
    memset(s, 0, sizeof *s);
    s->index = index;
}

/* ---------------------------------------------------------------- windows (_Segment._add_sample) */

static void add_sample(sr_pipeline_t *p, double t, const float sample[SR_N_SUB])
{
    sr_segment_t *s = &p->seg;
    if (t < p->warmup_s) {
        return;
    }
    s->win_time[s->win_next] = t;
    memcpy(s->win_ring[s->win_next], sample, sizeof s->win_ring[0]);
    s->win_next = (s->win_next + 1) % SR_WINDOW_SAMPLES;
    s->win_kept += 1;
    if (s->win_kept < SR_WINDOW_SAMPLES || (s->win_kept - SR_WINDOW_SAMPLES) % SR_STEP_SAMPLES != 0) {
        return;
    }
    /* The ring is full: the oldest sample is in slot win_next. Copy it out in time order. */
    for (int r = 0; r < SR_WINDOW_SAMPLES; ++r) {
        int src = (s->win_next + r) % SR_WINDOW_SAMPLES;
        memcpy(&p->out_samples[r * SR_N_SUB], s->win_ring[src], sizeof s->win_ring[0]);
    }
    sr_window_t w;
    w.segment = s->index;
    w.start_s = s->win_time[s->win_next];
    w.end_s = t;
    w.samples = p->out_samples;
    p->n_emitted += 1;
    if (p->cb != NULL) {
        p->cb(&w, p->cb_ctx);
    }
}

/* ---------------------------------------------------------------- low-pass + 20 Hz (_Segment._filter) */

/* One 100 Hz grid sample: scipy sosfilt (direct form II transposed), then keep every SR_DECIMATE-th. */
static void lowpass_push(sr_pipeline_t *p, const double x[SR_N_SUB])
{
    sr_segment_t *s = &p->seg;
    if (!s->lp_started) {                     /* start at the first sample's level (sosfilt_zi * x[0]) */
        for (int sec = 0; sec < SR_N_SECTIONS; ++sec) {
            for (int j = 0; j < 2; ++j) {
                for (int c = 0; c < SR_N_SUB; ++c) {
                    s->lp_zi[sec][j][c] = sr_lowpass_zi[sec][j] * x[c];
                }
            }
        }
        s->lp_started = 1;
    }
    float sample[SR_N_SUB];
    for (int c = 0; c < SR_N_SUB; ++c) {
        double xc = x[c];
        for (int sec = 0; sec < SR_N_SECTIONS; ++sec) {
            const double *b = sr_lowpass_sos[sec];          /* b0 b1 b2 a0 a1 a2 */
            double xn = b[0] * xc + s->lp_zi[sec][0][c];
            s->lp_zi[sec][0][c] = b[1] * xc - b[4] * xn + s->lp_zi[sec][1][c];
            s->lp_zi[sec][1][c] = b[2] * xc - b[5] * xn;
            xc = xn;
        }
        sample[c] = (float)xc;
    }
    int64_t k = s->lp_k;
    s->lp_k += 1;
    if (k % SR_DECIMATE == 0) {
        add_sample(p, grid_time(s, k), sample);
    }
}

/* ---------------------------------------------------------------- resampling (_Resampler) */

/* One cleaned packet: output every 100 Hz grid point before time t (np.interp formula, double). */
static void resample_push(sr_pipeline_t *p, double t, const float amp[SR_N_SUB])
{
    sr_segment_t *s = &p->seg;
    double y[SR_N_SUB];
    for (int c = 0; c < SR_N_SUB; ++c) {
        y[c] = (double)amp[c];
    }
    if (!s->rs_started) {
        s->rs_start = ceil(t * SR_FS_OUT) / SR_FS_OUT;
        s->rs_delta = (s->rs_start + SR_GRID_STEP) - s->rs_start;
        s->rs_started = 1;
        while (grid_time(s, s->rs_k) < t) {                 /* only if rounding put start below t */
            lowpass_push(p, y);
            s->rs_k += 1;
        }
    } else {
        double g;
        while ((g = grid_time(s, s->rs_k)) < t) {
            if (g == s->rs_prev_t) {
                lowpass_push(p, s->rs_prev_y);
            } else {
                double v[SR_N_SUB];
                double dt = t - s->rs_prev_t;
                double dg = g - s->rs_prev_t;
                for (int c = 0; c < SR_N_SUB; ++c) {
                    v[c] = (y[c] - s->rs_prev_y[c]) / dt * dg + s->rs_prev_y[c];
                }
                lowpass_push(p, v);
            }
            s->rs_k += 1;
        }
    }
    s->rs_prev_t = t;
    memcpy(s->rs_prev_y, y, sizeof y);
}

/* Segment end: the grid stops before the last packet time (np.arange end is exclusive). */
static void resample_close(sr_pipeline_t *p)
{
    sr_segment_t *s = &p->seg;
    if (!s->rs_started) {
        return;
    }
    double n = ceil((s->rs_prev_t - s->rs_start) / SR_GRID_STEP);
    int64_t n_grid = (n > 0.0) ? (int64_t)n : 0;
    while (s->rs_k < n_grid) {                                /* np.interp holds the last value there */
        lowpass_push(p, s->rs_prev_y);
        s->rs_k += 1;
    }
}

/* ---------------------------------------------------------------- spike filter (_SpikeFilter) */

/* Median of the packet means around packet j (indices clamped into [0, upper]). */
static float window_median(const sr_segment_t *s, int64_t j, int64_t upper)
{
    float v[SR_SPIKE_WIDTH];
    for (int m = 0; m < SR_SPIKE_WIDTH; ++m) {
        v[m] = s->sp_mean[slot(clamp_index(j - SR_SPIKE_HALF + m, upper))];
    }
    sort_small(v, SR_SPIKE_WIDTH);
    return v[SR_SPIKE_HALF];
}

/* Output packet sp_next (replaced by the per-subcarrier median of its neighbours if its mean is a
 * spike) and pass it on to the resampler. upper: last packet index that may be used. */
static void spike_emit(sr_pipeline_t *p, int64_t upper)
{
    sr_segment_t *s = &p->seg;
    int64_t i = s->sp_next;
    float med = window_median(s, i, upper);
    float devs[SR_SPIKE_WIDTH];
    for (int m = 0; m < SR_SPIKE_WIDTH; ++m) {
        int64_t c = clamp_index(i - SR_SPIKE_HALF + m, upper);
        devs[m] = fabsf(s->sp_mean[slot(c)] - window_median(s, c, upper));
    }
    float sorted[SR_SPIKE_WIDTH];
    memcpy(sorted, devs, sizeof devs);
    sort_small(sorted, SR_SPIKE_WIDTH);
    float sigma = SR_MAD_SCALE * sorted[SR_SPIKE_HALF];
    float floor_sigma = SR_MIN_SIGMA_FRACTION * med;
    float base = (floor_sigma > sigma) ? floor_sigma : sigma;   /* Python max(sigma, floor) */
    int is_spike = devs[SR_SPIKE_HALF] > SR_N_SIGMA * base;

    float cleaned[SR_N_SUB];
    const float *amp = s->sp_amp[slot(i)];
    if (is_spike) {
        for (int c = 0; c < SR_N_SUB; ++c) {
            float v[SR_SPIKE_WIDTH];
            for (int m = 0; m < SR_SPIKE_WIDTH; ++m) {
                v[m] = s->sp_amp[slot(clamp_index(i - SR_SPIKE_HALF + m, upper))][c];
            }
            sort_small(v, SR_SPIKE_WIDTH);
            cleaned[c] = v[SR_SPIKE_HALF];                     /* odd count: numpy median = middle value */
        }
        amp = cleaned;
    }
    double t = s->sp_time[slot(i)];
    s->sp_next += 1;
    resample_push(p, t, amp);
}

/* Store one packet and output every packet whose 6 later neighbours have now arrived. */
static void segment_push(sr_pipeline_t *p, double t, const float amp[SR_N_SUB])
{
    sr_segment_t *s = &p->seg;
    int k = slot(s->sp_received);
    s->sp_time[k] = t;
    memcpy(s->sp_amp[k], amp, sizeof s->sp_amp[0]);
    s->sp_mean[k] = sr_np_mean_f32(amp, SR_N_SUB);
    s->sp_received += 1;
    while (s->sp_next + SR_SPIKE_LOOKAHEAD < s->sp_received) {
        spike_emit(p, s->sp_received - 1);
    }
}

/* Finish the open segment: remaining packets (edge packet repeated), then the last grid points. */
static void close_segment(sr_pipeline_t *p)
{
    if (!p->has_segment) {
        return;
    }
    sr_segment_t *s = &p->seg;
    int64_t last = s->sp_received - 1;
    while (s->sp_next < s->sp_received) {
        spike_emit(p, last);
    }
    resample_close(p);
    p->has_segment = 0;
}

/* ---------------------------------------------------------------- stream (CsiStream) */

static void reset_stream(sr_pipeline_t *p)
{
    p->has_last_ts = 0;
    p->last_ts = 0;
    p->sum_ms = 0.0;
    p->carry_ms = 0.0;
    p->n_segments = 0;
    p->has_segment = 0;
}

/* Kahan summation of the time-stamp differences (pandas cumsum sums the same way). */
static void add_ms(sr_pipeline_t *p, double value)
{
    double y = value - p->carry_ms;
    double total = p->sum_ms + y;
    p->carry_ms = (total - p->sum_ms) - y;
    p->sum_ms = total;
}

/* np.round(x, 4): x * 1e4, round half to even, / 1e4. */
static double round4(double x)
{
    return rint(x * 10000.0) / 10000.0;
}

int sr_pipeline_init(sr_pipeline_t *p, double warmup_s)
{
    if (p == NULL || !isfinite(warmup_s) || warmup_s < 0.0) {
        return SR_ERR_ARG;
    }
    memset(p, 0, sizeof *p);
    p->warmup_s = warmup_s;
    reset_stream(p);
    return SR_OK;
}

int sr_pipeline_push(sr_pipeline_t *p, uint32_t timestamp_us, const float amp[SR_N_SUB],
                     sr_window_cb_t cb, void *ctx)
{
    if (p == NULL || amp == NULL) {
        return SR_ERR_ARG;
    }
    p->cb = cb;
    p->cb_ctx = ctx;
    p->n_emitted = 0;

    int new_segment;
    if (!p->has_last_ts) {                                   /* first packet of a stream */
        new_segment = 1;
    } else {
        uint32_t diff_us = timestamp_us - p->last_ts;           /* modulo 2^32 */
        double gap_ms = (double)diff_us / 1000.0;
        add_ms(p, gap_ms);
        new_segment = gap_ms > SR_BREAK_MS;
    }
    p->last_ts = timestamp_us;
    p->has_last_ts = 1;

    if (new_segment) {
        close_segment(p);
        segment_init(&p->seg, p->n_segments);
        p->n_segments += 1;
        p->has_segment = 1;
    }
    segment_push(p, round4(p->sum_ms / 1000.0), amp);
    p->cb = NULL;
    return p->n_emitted;
}

int sr_pipeline_flush(sr_pipeline_t *p, sr_window_cb_t cb, void *ctx)
{
    if (p == NULL) {
        return SR_ERR_ARG;
    }
    p->cb = cb;
    p->cb_ctx = ctx;
    p->n_emitted = 0;
    close_segment(p);
    reset_stream(p);
    p->cb = NULL;
    return p->n_emitted;
}

double sr_pipeline_time_s(const sr_pipeline_t *p)
{
    if (p == NULL || !p->has_last_ts) {
        return -1.0;
    }
    return round4(p->sum_ms / 1000.0);
}
