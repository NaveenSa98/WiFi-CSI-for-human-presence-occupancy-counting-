/* Processing task: CSI packets -> pipeline -> features -> models -> decision -> device output
 * (status LED, plus the relay if NODE_RELAY_ENABLED).
 *
 * Everything here runs in one task on core 1, so the pipeline, model and decider state need no
 * locks. Clock of the decision layer: the board's monotonic clock (esp_timer), for window updates
 * and fault checks alike. The packet clock cannot be used for the fault check, because it stops
 * when packets stop. Windows still arrive every 2.5 s of stream time, so the OFF hold and the
 * 15 s fault limit mean the same as in Python, up to the processing delay of a window. */
#include "node_proc.h"

#include <inttypes.h>
#include <stdint.h>
#include "esp_log.h"
#include "esp_system.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/task.h"

#include "node_config.h"
#include "node_csi.h"
#include "node_led.h"
#include "node_mqtt.h"
#include "node_relay.h"
#include "node_selftest.h"
#include "node_wifi.h"
#include "sr_decision.h"
#include "sr_features.h"
#include "sr_model_data.h"
#include "sr_pipeline.h"
#include "sr_predict.h"

_Static_assert(NODE_CSI_RAW_LEN == SR_N_RAW, "CSI packet length differs from the pipeline's");

static const char *TAG = "node_proc";

/* Large working memory: static, not on the task stack (pipeline ~48 KB, features ~21 KB). */
static sr_pipeline_t s_pipe;
static sr_features_ws_t s_ws;
static sr_predictor_t s_predictor;
static sr_decider_t s_decider;

static bool s_initialised;
static bool s_model_ok;
static bool s_device_on;        /* device state last commanded (processing task only) */

/* Statistics for one report period. */
typedef struct {
    uint32_t packets;          /* packets taken from the queue */
    uint32_t gaps;             /* gaps above NODE_GAP_BREAK_US (each one splits a segment) */
    uint32_t max_gap_us;       /* longest gap between consecutive packets */
    uint32_t queue_peak;       /* most packets waiting in the queue at once */
    uint32_t windows;          /* windows that reached the decision layer */
    uint32_t window_errors;    /* windows rejected by features / model / decider */
    uint32_t restarts;         /* new streams after a time-stamp jump */
    uint32_t stale_windows;    /* windows from before a jump, dropped */
    int64_t busy_us;           /* time spent processing packets and windows */
    int64_t max_window_us;     /* slowest window: features + models + decision */
} period_stats_t;

/* Board clock in seconds (monotonic, from boot). */
static double now_s(void)
{
    return (double)esp_timer_get_time() / 1e6;
}

/* Short name of a decision state for the log. */
static const char *state_name(sr_state_t state)
{
    switch (state) {
    case SR_STATE_OFF: return "OFF";
    case SR_STATE_ON: return "ON";
    case SR_STATE_FAULT: return "FAULT";
    default: return "?";
    }
}

/* Show a decision on the device outputs: the LED always, the relay only if NODE_RELAY_ENABLED.
 * Returns the device state now commanded: the relay's when it is enabled, else the decision's
 * (the LED is the stand-in for the device; an LED error does not change what was decided). */
static bool drive_outputs(const sr_decision_t *dec)
{
    const esp_err_t led_err = node_led_show(dec->state);
    if (led_err != ESP_OK && led_err != ESP_ERR_INVALID_STATE) {    /* INVALID_STATE: init failed, logged once */
        ESP_LOGE(TAG, "LED: %s", esp_err_to_name(led_err));
    }
#if NODE_RELAY_ENABLED
    const esp_err_t err = node_relay_set(dec->device_on != 0);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "relay: %s", esp_err_to_name(err));
    }
    return node_relay_is_on();
#else
    return dec->device_on != 0;
#endif
}

/* Drive the outputs from a decision (the only path from the model to them), then hand the
 * decision to MQTT. pred is this window's model output, or NULL for a FAULT from the check. */
static void apply_decision(const sr_decision_t *dec, const sr_prediction_t *pred)
{
    s_device_on = drive_outputs(dec);
    const bool values = dec->has_values != 0 && pred != NULL;
    node_mqtt_state_t msg = {
        .uptime_s = now_s(),
        .state = dec->state,
        .device_on = s_device_on,
        .has_values = values,
        .p_occupied = values ? pred->p_occupied : 0.0,
        .p_smooth = values ? dec->p_smooth : 0.0,
        .count_raw = values ? pred->count : 0,
        .count = values ? dec->count : 0,
        .off_in_s = values ? dec->off_in_s : -1.0,
        .off_hold_s = s_decider.cfg.off_hold_s,
    };                                  /* count_proba: zeros unless filled below */
    if (values) {
        for (int i = 0; i < SR_COUNT_N_CLASSES; ++i) {
            msg.count_proba[i] = pred->count_proba[i];
        }
    }
    node_mqtt_post_state(&msg);         /* copies only; never waits for the network */
}

/* Pipeline callback for the live stream: one finished window -> decision -> device output. */
static void on_window(const sr_window_t *w, void *arg)
{
    period_stats_t *stats = (period_stats_t *)arg;
    const int64_t t0 = esp_timer_get_time();

    double features[SR_N_MODEL_FEATURES];
    sr_prediction_t pred;
    int rc = sr_model_features(&s_predictor, w->samples, &s_ws, features);
    if (rc == SR_OK) {
        rc = sr_predict(&s_predictor, features, 1, &pred);       /* count follows presence */
    }
    if (rc != SR_OK) {
        ++stats->window_errors;
        ESP_LOGW(TAG, "window at %.2f s rejected (error %d)", w->end_s, rc);
        return;
    }

    sr_decision_t dec;
    rc = sr_decider_update(&s_decider, now_s(), pred.p_occupied, pred.count, &dec);
    const int64_t elapsed = esp_timer_get_time() - t0;
    if (rc != SR_OK) {
        ++stats->window_errors;
        ESP_LOGW(TAG, "decision rejected window at %.2f s (error %d)", w->end_s, rc);
        return;
    }
    apply_decision(&dec, &pred);

    ++stats->windows;
    if (elapsed > stats->max_window_us) {
        stats->max_window_us = elapsed;
    }
    ESP_LOGI(TAG, "window %.1f s: p %.3f count %" PRId32 " | p_smooth %.3f vote %" PRId32
             " -> %s%s | %.1f ms",
             w->end_s, pred.p_occupied, pred.count, dec.p_smooth, dec.count, state_name(dec.state),
             dec.changed ? " (changed)" : "", (double)elapsed / 1000.0);
}

/* Pipeline callback for windows completed from before a time-stamp jump: count and drop them. */
static void drop_window(const sr_window_t *w, void *arg)
{
    (void)w;
    ++((period_stats_t *)arg)->stale_windows;
}

/* Packet bookkeeping: count it and measure its gap to the previous one (modulo 2^32). */
static void track_gap(period_stats_t *stats, uint32_t delta_us)
{
    if (delta_us > stats->max_gap_us) {
        stats->max_gap_us = delta_us;
    }
    if (delta_us > NODE_GAP_BREAK_US) {
        ++stats->gaps;
    }
}

/* One health line for the report period. */
static void report(const period_stats_t *stats, double period_s,
                   const node_csi_counters_t *now, const node_csi_counters_t *before)
{
    if (!s_model_ok) {
        ESP_LOGE(TAG, "MODEL SELF-TEST FAILED: stream not processed, device kept ON by the fault rule");
    }
    ESP_LOGI(TAG,
             "pkt/s %.1f | gaps>50ms %" PRIu32 ", max gap %.1f ms | dropped %" PRIu32
             ", bad_len %" PRIu32 ", out_of_range %" PRIu32 " | queue peak %" PRIu32 "/%d"
             " | windows %" PRIu32 ", errors %" PRIu32 ", restarts %" PRIu32 " (stale %" PRIu32 ")"
             " | cpu %.1f%%, max window %.1f ms | state %s, device %s"
             " | heap %u (min %u) | rssi %d | stack free %u",
             stats->packets / period_s, stats->gaps, stats->max_gap_us / 1000.0,
             now->dropped - before->dropped, now->bad_len - before->bad_len,
             now->out_of_range - before->out_of_range, stats->queue_peak, NODE_CSI_QUEUE_LEN,
             stats->windows, stats->window_errors, stats->restarts, stats->stale_windows,
             100.0 * (double)stats->busy_us / (period_s * 1e6), (double)stats->max_window_us / 1000.0,
             state_name(s_decider.state), s_device_on ? "ON" : "OFF",
             (unsigned)esp_get_free_heap_size(), (unsigned)esp_get_minimum_free_heap_size(),
             node_wifi_rssi(), (unsigned)uxTaskGetStackHighWaterMark(NULL));
}

/* Task body: process packets as they arrive; check for FAULT and report on a fixed period. */
static void proc_task(void *arg)
{
    QueueHandle_t queue = (QueueHandle_t)arg;
    const int64_t report_us = (int64_t)NODE_REPORT_PERIOD_MS * 1000;
    const int64_t check_us = (int64_t)NODE_FAULT_CHECK_MS * 1000;

    period_stats_t stats = { 0 };
    node_csi_counters_t before;
    node_csi_get_counters(&before);
    bool has_last = false;
    uint32_t last_ts = 0;
    int64_t report_start = esp_timer_get_time();
    int64_t last_check = report_start;

    for (;;) {
        node_csi_packet_t packet;
        const UBaseType_t waiting = uxQueueMessagesWaiting(queue);
        if (waiting > stats.queue_peak) {
            stats.queue_peak = waiting;
        }
        if (xQueueReceive(queue, &packet, pdMS_TO_TICKS(100)) == pdTRUE) {
            const int64_t t0 = esp_timer_get_time();
            ++stats.packets;
            if (has_last) {
                const uint32_t delta = packet.timestamp_us - last_ts;   /* modulo 2^32 */
                track_gap(&stats, delta);
                if (delta > NODE_RESTART_GAP_US && s_model_ok) {
                    /* As the dashboard engine: finish the old stream, drop what it still completes. */
                    sr_pipeline_flush(&s_pipe, drop_window, &stats);
                    ++stats.restarts;
                    ESP_LOGW(TAG, "time stamp jumped %.1f s: new stream", delta / 1e6);
                }
            }
            has_last = true;
            last_ts = packet.timestamp_us;

            if (s_model_ok) {
                float amp[SR_N_SUB];
                sr_amplitude_from_raw(packet.raw, amp);
                if (sr_pipeline_push(&s_pipe, packet.timestamp_us, amp, on_window, &stats) < 0) {
                    ESP_LOGE(TAG, "pipeline rejected a packet");
                }
            }
            stats.busy_us += esp_timer_get_time() - t0;
        }

        const int64_t now_us = esp_timer_get_time();
        if (now_us - last_check >= check_us) {
            last_check = now_us;
            sr_decision_t dec;
            if (sr_decider_check(&s_decider, now_s(), &dec) == 1) {
                apply_decision(&dec, NULL);
                ESP_LOGW(TAG, "no window for %.0f s: FAULT, device kept ON", SR_DECISION_FAULT_AFTER_S);
            }
        }
        if (now_us - report_start >= report_us) {
            node_csi_counters_t now;
            node_csi_get_counters(&now);
            report(&stats, (double)(now_us - report_start) / 1e6, &now, &before);
            before = now;
            stats = (period_stats_t){ 0 };
            report_start = now_us;
        }
    }
}

esp_err_t node_proc_init(void)
{
    if (s_initialised) {
        return ESP_ERR_INVALID_STATE;
    }
    s_initialised = true;
    s_model_ok = false;
    ESP_LOGI(TAG, "model %s", SR_MODEL_ID);

    int rc = sr_predictor_init(&s_predictor);
    if (rc != SR_OK) {
        ESP_LOGE(TAG, "models failed their check (error %d)", rc);
        return ESP_OK;
    }
    if (sr_pipeline_init(&s_pipe, SR_WARMUP_S) != SR_OK) {
        ESP_LOGE(TAG, "pipeline init failed");
        return ESP_OK;
    }

    node_selftest_result_t result;
    const int64_t t0 = esp_timer_get_time();
    const int passed = node_selftest_run(&s_pipe, &s_ws, &s_predictor, &result);
    const double ms = (double)(esp_timer_get_time() - t0) / 1000.0;
    if (passed) {
        ESP_LOGI(TAG, "self-test PASS: %d cases, %d windows, max feature diff %.2g, max p diff %.2g (%.0f ms)",
                 (int)result.cases, (int)result.windows, result.max_feature_diff, result.max_p_diff, ms);
        s_model_ok = true;
    } else {
        ESP_LOGE(TAG, "self-test FAIL (%d failed checks): %s", (int)result.failures, result.first_failure);
    }
    return ESP_OK;
}

bool node_proc_model_ok(void)
{
    return s_model_ok;
}

esp_err_t node_proc_start(void)
{
    QueueHandle_t queue = node_csi_queue();
    if (!s_initialised || queue == NULL) {
        return ESP_ERR_INVALID_STATE;
    }
    const sr_decision_config_t cfg = {
        .smooth_windows = SR_DECISION_SMOOTH_WINDOWS,
        .on_threshold = SR_DECISION_ON_THRESHOLD,
        .off_threshold = SR_DECISION_OFF_THRESHOLD,
        .on_windows = SR_DECISION_ON_WINDOWS,
        .off_hold_s = SR_DECISION_OFF_HOLD_S,
        .fault_after_s = SR_DECISION_FAULT_AFTER_S,
        .count_windows = SR_DECISION_COUNT_WINDOWS,
        .off_reset_windows = SR_DECISION_OFF_RESET_WINDOWS,
        .off_reset_spike_windows = SR_DECISION_OFF_RESET_SPIKE_WINDOWS,
    };
    /* Start OFF (outputs OFF: the LED shows blue until the first decision), with the clock at now:
     * FAULT if no window within 15 s. */
    if (sr_decider_init(&s_decider, &cfg, 0, now_s()) != SR_OK) {
        ESP_LOGE(TAG, "decision config rejected");
        return ESP_ERR_INVALID_ARG;
    }
    BaseType_t ok = xTaskCreatePinnedToCore(proc_task, "node_proc", NODE_PROC_TASK_STACK, queue,
                                            NODE_PROC_TASK_PRIORITY, NULL, NODE_PROC_TASK_CORE);
    return ok == pdPASS ? ESP_OK : ESP_ERR_NO_MEM;
}
