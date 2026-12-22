/* MQTT reporting: the latest decision goes to the broker on the PC; the device output (LED / relay)
 * never depends on it.
 *
 * The processing task only copies a small struct (node_mqtt_post_state, never blocks); a separate
 * low-priority task formats the JSON and publishes it. If the broker is unreachable, messages are
 * skipped (counted in health), not queued: the dashboard only needs the latest state. */
#pragma once

#include <stdbool.h>
#include <stdint.h>
#include "esp_err.h"
#include "sr_decision.h"
#include "sr_model_data.h"

/* One decision, as published on <prefix>/state. */
typedef struct {
    double uptime_s;          /* board clock (s since boot) when the decision was made */
    sr_state_t state;         /* OFF / ON / FAULT */
    bool device_on;           /* device state commanded after this decision (LED; the relay if enabled) */
    bool has_values;          /* false in FAULT: the fields below are then not published */
    double p_occupied;        /* this window's model probability */
    double p_smooth;          /* smoothed probability (decision input) */
    int32_t count_raw;        /* this window's count model output (follows presence) */
    int32_t count;            /* majority-vote count, for display only */
    double count_proba[SR_COUNT_N_CLASSES];   /* raw count-model probabilities, sr_count_classes order */
    double off_in_s;          /* ON with the empty timer running: seconds left before OFF; < 0 = not
                               * running (published as null). Display only. */
    double off_hold_s;        /* the decider's hold (s the empty timer must run), always published */
} node_mqtt_state_t;

/* Start the MQTT client and the publishing task. Call once, after Wi-Fi has an IP address.
 * Returns ESP_OK (also when NODE_MQTT_ENABLED is 0: nothing is started then),
 * ESP_ERR_INVALID_STATE if called twice, ESP_ERR_NO_MEM, or the client's start error. */
esp_err_t node_mqtt_start(void);

/* Hand the latest decision to the publishing task. Safe to call from any task, before or after
 * node_mqtt_start; never blocks. A state not yet published when the next one comes is replaced
 * (counted as "overwritten" in health). */
void node_mqtt_post_state(const node_mqtt_state_t *state);
