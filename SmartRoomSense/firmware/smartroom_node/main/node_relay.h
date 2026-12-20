/* Relay output: the only place in the firmware that drives the relay pin. */
#pragma once

#include <stdbool.h>
#include "esp_err.h"

/* Configure NODE_RELAY_GPIO with the relay OFF. The OFF level is written before the pin becomes
 * an output, so the firmware itself never pulses the relay. Returns ESP_OK or the GPIO error. */
esp_err_t node_relay_init(void);

/* Switch the device ON (true) or OFF (false). Logs only when the state changes.
 * Returns ESP_OK, ESP_ERR_INVALID_STATE before node_relay_init, or the GPIO error. */
esp_err_t node_relay_set(bool on);

/* State last commanded (false before init). */
bool node_relay_is_on(void);

/* Click test for the wiring: ON/OFF NODE_RELAY_TEST_CYCLES times, ending OFF. Blocks for
 * 2 * cycles * NODE_RELAY_TEST_HALF_MS. Returns ESP_OK or the first error. */
esp_err_t node_relay_selftest(void);
