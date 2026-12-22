/*
 * sr_decision.h - decision layer: per-window presence probabilities -> a stable device ON/OFF state.
 *
 * A line-by-line port of src/realtime/decision.py (PresenceDecider); see its docstring for the rules:
 * smoothing, hysteresis, fast ON, slow OFF and the FAULT fail-safe. An "unsure" reading
 * (off_threshold <= p_smooth < on_threshold) breaks the occupied run (no ON). A running empty timer is
 * restarted by off_reset_spike_windows occupied readings in a row or by off_reset_windows non-empty
 * readings in a row (no OFF). Times are stream seconds (window end times).
 */
#ifndef SR_DECISION_H
#define SR_DECISION_H

#include <stdint.h>

#include "sr_status.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SR_DECISION_MAX_WINDOWS 64   /* largest smooth_windows / count_windows accepted */

typedef enum {
    SR_STATE_OFF = 0,
    SR_STATE_ON = 1,
    SR_STATE_FAULT = 2               /* no window for fault_after_s: the device is kept ON */
} sr_state_t;

/* Parameters (decision.py DecisionConfig). */
typedef struct {
    int32_t smooth_windows;          /* windows averaged into p_smooth (1 = no smoothing) */
    double on_threshold;             /* p_smooth >= this: an occupied window */
    double off_threshold;            /* p_smooth < this: an empty window (<= on_threshold) */
    int32_t on_windows;              /* occupied windows in a row needed to switch ON */
    double off_hold_s;               /* seconds the empty timer must run to switch OFF */
    double fault_after_s;            /* seconds without a window before FAULT */
    int32_t count_windows;           /* windows in the count majority vote */
    int32_t off_reset_windows;       /* non-empty windows in a row that restart the empty timer (>= 1) */
    int32_t off_reset_spike_windows; /* occupied windows in a row that alone restart it (>= 1) */
} sr_decision_config_t;

/* The state after one window or fault check (decision.py Decision). */
typedef struct {
    double time_s;
    sr_state_t state;
    int device_on;                   /* 1 in ON and FAULT */
    int has_values;                  /* 0 in FAULT: p_smooth and count are then not meaningful */
    double p_smooth;
    int32_t count;                   /* majority-vote count */
    int changed;                     /* 1 if the state changed at this step */
    double off_in_s;                 /* ON with the empty timer running: seconds left before OFF (>= 0);
                                      * otherwise -1. Display only (the dashboard countdown): it is read
                                      * from the decider, never feeds the state, and is not part of
                                      * decision.py's Decision. */
} sr_decision_t;

/* Decider state. Internal fields: use the functions below. */
typedef struct {
    sr_decision_config_t cfg;
    sr_state_t state;
    double p_buf[SR_DECISION_MAX_WINDOWS];      /* ring of the last smooth_windows probabilities */
    int32_t p_head, p_len;
    int32_t c_buf[SR_DECISION_MAX_WINDOWS];     /* ring of the last count_windows counts */
    int32_t c_head, c_len;
    int32_t occupied_run;                       /* occupied windows in a row (saturates) */
    int32_t not_empty_run;                      /* non-empty windows in a row (saturates) */
    int has_empty_since;
    double empty_since;                         /* start of the current run of empty windows */
    double last_s;                              /* time of the last window (or the start time) */
} sr_decider_t;

/* SR_OK if the parameters are valid (the same rules as DecisionConfig, plus the buffer limit). */
int sr_decision_config_check(const sr_decision_config_t *cfg);

/* Start a decider: state ON if start_on else OFF, clock at start_s. Returns SR_OK or SR_ERR_ARG. */
int sr_decider_init(sr_decider_t *d, const sr_decision_config_t *cfg, int start_on, double start_s);

/* Forget all history (decision.py reset). Returns SR_OK or SR_ERR_ARG. */
int sr_decider_reset(sr_decider_t *d, int start_on, double start_s);

/* Apply one window (end time, p_occupied in [0, 1], count >= 0); writes the result to *out.
 * Returns SR_OK, SR_ERR_ARG (bad pointer / p / count) or SR_ERR_INPUT (non-finite or backwards time). */
int sr_decider_update(sr_decider_t *d, double time_s, double p_occupied, int32_t count, sr_decision_t *out);

/* Call regularly (e.g. once a second): enters FAULT if no window came for fault_after_s.
 * Returns 1 and fills *out when the state changes to FAULT, 0 if nothing changed, or SR_ERR_*. */
int sr_decider_check(sr_decider_t *d, double now_s, sr_decision_t *out);

#ifdef __cplusplus
}
#endif

#endif /* SR_DECISION_H */
