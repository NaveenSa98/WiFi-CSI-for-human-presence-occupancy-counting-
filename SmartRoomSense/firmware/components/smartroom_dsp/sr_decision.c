/*
 * sr_decision.c - decision layer, a port of src/realtime/decision.py. See sr_decision.h.
 */
#include "sr_decision.h"

#include <math.h>
#include <stddef.h>

int sr_decision_config_check(const sr_decision_config_t *c)
{
    if (c == NULL) {
        return SR_ERR_ARG;
    }
    if (c->smooth_windows < 1 || c->smooth_windows > SR_DECISION_MAX_WINDOWS
        || c->count_windows < 1 || c->count_windows > SR_DECISION_MAX_WINDOWS || c->on_windows < 1
        || c->off_reset_windows < 1 || c->off_reset_spike_windows < 1) {
        return SR_ERR_ARG;
    }
    /* written so that NaN fails every test */
    if (!(c->off_threshold > 0.0 && c->off_threshold <= c->on_threshold && c->on_threshold <= 1.0)) {
        return SR_ERR_ARG;
    }
    if (!isfinite(c->off_hold_s) || c->off_hold_s < 0.0) {
        return SR_ERR_ARG;
    }
    if (!isfinite(c->fault_after_s) || !(c->fault_after_s > 0.0)) {
        return SR_ERR_ARG;
    }
    return SR_OK;
}

/* Empty both vote buffers and the run counters (the state itself is not touched). */
static void clear_history(sr_decider_t *d)
{
    d->p_head = d->p_len = 0;
    d->c_head = d->c_len = 0;
    d->occupied_run = 0;
    d->not_empty_run = 0;
    d->has_empty_since = 0;
    d->empty_since = 0.0;
}

int sr_decider_reset(sr_decider_t *d, int start_on, double start_s)
{
    if (d == NULL || !isfinite(start_s)) {
        return SR_ERR_ARG;
    }
    d->state = start_on ? SR_STATE_ON : SR_STATE_OFF;
    clear_history(d);
    d->last_s = start_s;
    return SR_OK;
}

int sr_decider_init(sr_decider_t *d, const sr_decision_config_t *cfg, int start_on, double start_s)
{
    if (d == NULL || sr_decision_config_check(cfg) != SR_OK) {
        return SR_ERR_ARG;
    }
    d->cfg = *cfg;
    return sr_decider_reset(d, start_on, start_s);
}

/* Append to a ring of capacity cap (head = oldest); the oldest value drops out when it is full. */
static void push_double(double *buf, int32_t *head, int32_t *len, int32_t cap, double v)
{
    if (*len < cap) {
        buf[(*head + *len) % cap] = v;
        *len += 1;
    } else {
        buf[*head] = v;
        *head = (*head + 1) % cap;
    }
}

static void push_int(int32_t *buf, int32_t *head, int32_t *len, int32_t cap, int32_t v)
{
    if (*len < cap) {
        buf[(*head + *len) % cap] = v;
        *len += 1;
    } else {
        buf[*head] = v;
        *head = (*head + 1) % cap;
    }
}

/* Python's built-in sum() of floats (CPython >= 3.12): the first value, then Neumaier-compensated
 * additions of the rest, plus the compensation at the end if it is finite and non-zero. */
static double python_sum(const double *buf, int32_t head, int32_t len, int32_t cap)
{
    double total = buf[head % cap];
    double c = 0.0;
    for (int32_t i = 1; i < len; ++i) {
        double x = buf[(head + i) % cap];
        double t = total + x;
        if (fabs(total) >= fabs(x)) {
            c += (total - t) + x;
        } else {
            c += (x - t) + total;
        }
        total = t;
    }
    if (c != 0.0 && isfinite(c)) {
        total += c;
    }
    return total;
}

/* Most common count in the vote buffer; a tie goes to the one seen most recently. */
static int32_t majority_count(const sr_decider_t *d)
{
    int32_t cap = d->cfg.count_windows;
    int32_t best = 0;
    int32_t freq[SR_DECISION_MAX_WINDOWS];
    for (int32_t i = 0; i < d->c_len; ++i) {
        int32_t value = d->c_buf[(d->c_head + i) % cap];
        freq[i] = 0;
        for (int32_t j = 0; j < d->c_len; ++j) {
            freq[i] += d->c_buf[(d->c_head + j) % cap] == value;
        }
        if (freq[i] > best) {
            best = freq[i];
        }
    }
    for (int32_t i = d->c_len - 1; i >= 0; --i) {            /* newest first */
        if (freq[i] == best) {
            return d->c_buf[(d->c_head + i) % cap];
        }
    }
    return 0;                                               /* unreachable: the buffer is never empty here */
}

int sr_decider_update(sr_decider_t *d, double time_s, double p_occupied, int32_t count, sr_decision_t *out)
{
    if (d == NULL || out == NULL) {
        return SR_ERR_ARG;
    }
    if (!isfinite(time_s) || time_s < d->last_s) {
        return SR_ERR_INPUT;                                /* call sr_decider_reset after a new time base */
    }
    if (!(isfinite(p_occupied) && p_occupied >= 0.0 && p_occupied <= 1.0) || count < 0) {
        return SR_ERR_ARG;
    }
    const sr_decision_config_t *cfg = &d->cfg;
    sr_state_t before = d->state;
    if (d->state == SR_STATE_FAULT) {                       /* stream is back: stay on, start fresh */
        clear_history(d);
        d->state = SR_STATE_ON;
    }

    d->last_s = time_s;
    push_double(d->p_buf, &d->p_head, &d->p_len, cfg->smooth_windows, p_occupied);
    push_int(d->c_buf, &d->c_head, &d->c_len, cfg->count_windows, count);
    double p_smooth = python_sum(d->p_buf, d->p_head, d->p_len, cfg->smooth_windows) / (double)d->p_len;

    /* ON needs an unbroken run of occupied readings; any other reading (including one in the band
     * off_threshold <= p_smooth < on_threshold) breaks it. */
    if (p_smooth >= cfg->on_threshold) {
        if (d->occupied_run < INT32_MAX) {
            d->occupied_run += 1;
        }
    } else {
        d->occupied_run = 0;
    }
    /* Empty timer (rule 4): an empty reading starts it and ends the run of non-empty readings; it
     * restarts after off_reset_spike_windows occupied readings in a row, or after off_reset_windows
     * non-empty readings in a row. */
    if (p_smooth < cfg->off_threshold) {
        d->not_empty_run = 0;
        if (!d->has_empty_since) {
            d->has_empty_since = 1;
            d->empty_since = time_s;
        }
    } else {
        if (d->not_empty_run < INT32_MAX) {
            d->not_empty_run += 1;
        }
        if (d->occupied_run >= cfg->off_reset_spike_windows || d->not_empty_run >= cfg->off_reset_windows) {
            d->has_empty_since = 0;
        }
    }

    if (d->state == SR_STATE_OFF && d->occupied_run >= cfg->on_windows) {
        d->state = SR_STATE_ON;
    } else if (d->state == SR_STATE_ON && d->has_empty_since && time_s - d->empty_since >= cfg->off_hold_s) {
        d->state = SR_STATE_OFF;
    }

    out->time_s = time_s;
    out->state = d->state;
    out->device_on = d->state != SR_STATE_OFF;
    out->has_values = 1;
    out->p_smooth = p_smooth;
    out->count = majority_count(d);
    out->changed = d->state != before;
    /* Seconds left on the empty timer while ON (display only). Usually > 0: ON with an expired timer
     * would have switched OFF above. It can be 0 only when this window switched OFF -> ON while an old
     * timer still runs, possible only if on_windows < off_reset_spike_windows (not in the deployed
     * config); the next empty window then switches OFF. */
    out->off_in_s = (d->state == SR_STATE_ON && d->has_empty_since)
                        ? fmax(0.0, cfg->off_hold_s - (time_s - d->empty_since))
                        : -1.0;
    return SR_OK;
}

int sr_decider_check(sr_decider_t *d, double now_s, sr_decision_t *out)
{
    if (d == NULL || out == NULL) {
        return SR_ERR_ARG;
    }
    if (!isfinite(now_s)) {
        return SR_ERR_INPUT;
    }
    if (d->state == SR_STATE_FAULT || now_s - d->last_s <= d->cfg.fault_after_s) {
        return 0;
    }
    d->state = SR_STATE_FAULT;
    out->time_s = now_s;
    out->state = SR_STATE_FAULT;
    out->device_on = 1;
    out->has_values = 0;
    out->p_smooth = 0.0;
    out->count = 0;
    out->changed = 1;
    out->off_in_s = -1.0;                                   /* FAULT keeps the device ON: no countdown */
    return 1;
}
