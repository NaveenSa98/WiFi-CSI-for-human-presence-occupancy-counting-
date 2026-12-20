/*
 * sr_pipeline.h - streaming CSI preprocessing: packets in, 5 s windows of 20 Hz amplitude out.
 *
 * A line-by-line port of src/realtime/stream.py (CsiStream) and parse.py (amplitudes), plain C99:
 *   packet clock -> 50 ms segment breaks -> spike filter (7 packets, float32) -> linear resampling to
 *   100 Hz (double) -> Butterworth low-pass (double, scipy sosfilt order) -> every 5th sample (20 Hz)
 *   -> after the 5 s warm-up, a window of 100 samples every 50 samples.
 * The arithmetic follows numpy/scipy step by step, so the windows equal Python's bit for bit
 * (checked by src/deploy/parity.py). Compile with -ffp-contract=off (no fused multiply-add).
 *
 * Usage:
 *     static sr_pipeline_t pipe;              // about 48 KB: keep it static, not on a task stack
 *     sr_pipeline_init(&pipe, SR_WARMUP_S);
 *     for each packet: sr_amplitude_from_raw(raw, amp); sr_pipeline_push(&pipe, timestamp_us, amp, on_window, ctx);
 */
#ifndef SR_PIPELINE_H
#define SR_PIPELINE_H

#include <stdint.h>

#include "sr_dsp_consts.h"
#include "sr_status.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SR_SPIKE_RING 16   /* packets kept by the spike filter: a power of two >= 2 * SR_SPIKE_LOOKAHEAD + 1 */

/* One finished window. `samples` is [SR_WINDOW_SAMPLES][SR_N_SUB] row-major (time, subcarrier),
 * before normalisation, and is valid only during the callback. Times are seconds since the first
 * packet of the stream. */
typedef struct {
    int32_t segment;       /* index of the gap-free segment the window lies in */
    double start_s;        /* time of the first sample */
    double end_s;          /* time of the last sample */
    const float *samples;
} sr_window_t;

typedef void (*sr_window_cb_t)(const sr_window_t *window, void *ctx);

/* State of one gap-free segment (stream.py _Segment). Internal: use the functions below. */
typedef struct {
    int32_t index;
    /* spike filter (_SpikeFilter): packet j is stored in slot j % SR_SPIKE_RING */
    double sp_time[SR_SPIKE_RING];
    float sp_amp[SR_SPIKE_RING][SR_N_SUB];
    float sp_mean[SR_SPIKE_RING];
    int64_t sp_received;   /* packets received in this segment */
    int64_t sp_next;       /* index of the next packet to output */
    /* resampler (_Resampler) */
    int rs_started;
    double rs_start;       /* first grid time */
    double rs_delta;       /* grid step as np.arange computes it */
    int64_t rs_k;          /* next grid index */
    double rs_prev_t;
    double rs_prev_y[SR_N_SUB];
    /* low-pass and decimation */
    int lp_started;
    double lp_zi[SR_N_SECTIONS][2][SR_N_SUB];
    int64_t lp_k;          /* grid samples low-passed so far */
    /* last SR_WINDOW_SAMPLES 20 Hz samples after the warm-up (ring) */
    double win_time[SR_WINDOW_SAMPLES];
    float win_ring[SR_WINDOW_SAMPLES][SR_N_SUB];
    int32_t win_next;      /* ring slot the next sample goes to (= oldest sample once full) */
    int64_t win_kept;      /* samples kept after the warm-up */
} sr_segment_t;

/* The whole stream (stream.py CsiStream). Internal fields: use the functions below. */
typedef struct {
    double warmup_s;
    int has_last_ts;
    uint32_t last_ts;
    double sum_ms;         /* stream time in ms, Kahan-summed from time-stamp differences */
    double carry_ms;
    int32_t n_segments;
    int has_segment;
    sr_segment_t seg;
    float out_samples[SR_WINDOW_SAMPLES * SR_N_SUB];
    sr_window_cb_t cb;     /* callback of the current push/flush call */
    void *cb_ctx;
    int32_t n_emitted;     /* windows emitted by the current push/flush call */
} sr_pipeline_t;

/* |real + i*imag| as numpy computes it for complex64 on the development PC:
 * big * sqrt(1 + r*r), r = small / big, with 1 + r*r rounded once. Exact for every int8 pair. */
float sr_amplitude(int real, int imag);

/* 128 raw CSI values (pairs of imag, real) -> the SR_N_SUB kept amplitudes (parse.py). */
void sr_amplitude_from_raw(const int8_t raw[SR_N_RAW], float amp[SR_N_SUB]);

/* Start an empty stream. warmup_s: samples earlier than this stream time are not used in windows.
 * Returns SR_OK, or SR_ERR_ARG for a NULL pointer or a negative / non-finite warm-up. */
int sr_pipeline_init(sr_pipeline_t *p, double warmup_s);

/* Add one packet (firmware time stamp in us, 32-bit wrapping; SR_N_SUB finite amplitudes).
 * Calls cb (may be NULL) for every window it completes. Returns the number of windows, or SR_ERR_ARG. */
int sr_pipeline_push(sr_pipeline_t *p, uint32_t timestamp_us, const float amp[SR_N_SUB],
                     sr_window_cb_t cb, void *ctx);

/* End of the stream: finish the open segment (may complete one more window), then reset so the next
 * packet starts a new stream. Returns the number of windows, or SR_ERR_ARG. */
int sr_pipeline_flush(sr_pipeline_t *p, sr_window_cb_t cb, void *ctx);

/* Stream time of the latest packet in seconds (the clock of the window times); -1.0 before any packet. */
double sr_pipeline_time_s(const sr_pipeline_t *p);

#ifdef __cplusplus
}
#endif

#endif /* SR_PIPELINE_H */
