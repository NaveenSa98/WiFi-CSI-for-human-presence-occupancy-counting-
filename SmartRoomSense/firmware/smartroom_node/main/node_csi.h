/* CSI capture: the Wi-Fi callback checks each packet and hands it to a queue. Nothing heavy runs
 * in the callback, because it runs inside the Wi-Fi task. */
#pragma once

#include <stdint.h>
#include "esp_err.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"

/* Raw CSI values per packet (LLTF only: 64 subcarriers x (imag, real)); EXPECTED_LEN in Python. */
#define NODE_CSI_RAW_LEN 128

/* One accepted packet, as the recorder would have logged it. */
typedef struct {
    uint32_t timestamp_us;            /* rx_ctrl.timestamp: 32-bit microsecond counter (wraps) */
    int8_t raw[NODE_CSI_RAW_LEN];     /* gain-compensated values, (imag, real) pairs */
} node_csi_packet_t;

/* Running totals since start (they only grow; wrap after 2^32). */
typedef struct {
    uint32_t from_router;   /* packets from the router's BSSID */
    uint32_t queued;        /* accepted and put in the queue */
    uint32_t dropped;       /* accepted but the queue was full */
    uint32_t bad_len;       /* length other than NODE_CSI_RAW_LEN */
    uint32_t out_of_range;  /* a compensated value outside int8 (never seen in the recordings) */
} node_csi_counters_t;

/* Create the packet queue and start CSI from the connected access point.
 * Call after node_wifi_connect(). Returns ESP_OK or the first ESP-IDF error. */
esp_err_t node_csi_start(void);

/* The queue that receives node_csi_packet_t items (NULL before node_csi_start). */
QueueHandle_t node_csi_queue(void);

/* Snapshot of the counters. */
void node_csi_get_counters(node_csi_counters_t *out);
