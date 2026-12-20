/* Wi-Fi station connection and the router ping that makes the CSI packets. */
#pragma once

#include <stdint.h>
#include "esp_err.h"

/* Connect to WIFI_SSID (wifi_creds.h), wait for an IP address, then turn power saving off.
 * Reconnects by itself after a disconnect. Aborts on an ESP-IDF setup error. */
void node_wifi_connect(void);

/* Copy the BSSID of the access point we are connected to into bssid[6].
 * Returns ESP_OK, or the error of esp_wifi_sta_get_ap_info (e.g. not connected). */
esp_err_t node_wifi_get_bssid(uint8_t bssid[6]);

/* Latest RSSI of the access point in dBm, or 0 when not connected. */
int node_wifi_rssi(void);

/* Ping the gateway NODE_PING_RATE_HZ times a second, forever. Returns ESP_OK or the ping error. */
esp_err_t node_wifi_start_ping(void);
