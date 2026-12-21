/* Device-state LED: the on-board WS2812 RGB LED shows the decision (see NODE_LED_GPIO in node_config.h).
 * blue = starting (no decision yet), off = OFF, white = ON, red = FAULT. */
#pragma once

#include "esp_err.h"
#include "sr_decision.h"

/* Create the LED driver and show blue (starting). Call once, before any other task uses the LED.
 * Returns ESP_OK, ESP_ERR_INVALID_STATE if called twice, or the led_strip / RMT error. */
esp_err_t node_led_init(void);

/* Show a decision state. The LED is only rewritten when the colour changes, and the change is logged.
 * Call from one task at a time (the processing task). Returns ESP_OK, ESP_ERR_INVALID_STATE if
 * node_led_init did not succeed, ESP_ERR_INVALID_ARG for an unknown state, or the led_strip error. */
esp_err_t node_led_show(sr_state_t state);
