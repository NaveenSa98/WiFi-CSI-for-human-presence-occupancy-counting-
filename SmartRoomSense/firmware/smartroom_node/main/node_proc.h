/* Processing: CSI packets -> pipeline -> features -> models -> decision -> device output (LED / relay), on core 1. */
#pragma once

#include <stdbool.h>
#include "esp_err.h"

/* Check the models and run the start-up self-test (node_selftest.h). Call once, before
 * node_proc_start, from a task with at least 8 KB of stack. Returns ESP_OK when the check ran
 * (whatever its result: see node_proc_model_ok), or ESP_ERR_INVALID_STATE if called twice. */
esp_err_t node_proc_init(void);

/* True if the models loaded and the self-test passed. When false the stream is not processed,
 * so no windows come, the decision layer goes to FAULT and the device is kept ON (fail-safe). */
bool node_proc_model_ok(void);

/* Start the processing task on NODE_PROC_TASK_CORE. Call after node_proc_init and node_csi_start.
 * Returns ESP_OK, ESP_ERR_INVALID_STATE (no init or no queue) or ESP_ERR_NO_MEM. */
esp_err_t node_proc_start(void);
