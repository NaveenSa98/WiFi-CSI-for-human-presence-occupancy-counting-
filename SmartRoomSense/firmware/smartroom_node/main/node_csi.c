/* CSI capture. The CSI configuration, router filter and gain handling copy firmware/csi_recv_router
 * exactly, so the values match the recordings the models were trained on. */
#include "node_csi.h"

#include <stdatomic.h>
#include <stdbool.h>
#include <string.h>
#include "esp_csi_gain_ctrl.h"
#include "esp_log.h"
#include "esp_mac.h"
#include "esp_wifi.h"

#include "node_config.h"
#include "node_wifi.h"

static const char *TAG = "node_csi";

/* Packets used to learn the gain baseline before the gain is fixed (recorder: 100). */
#define GAIN_LEARN_PACKETS 100u

static QueueHandle_t s_queue;
static uint8_t s_bssid[6];

static _Atomic uint32_t s_from_router;
static _Atomic uint32_t s_queued;
static _Atomic uint32_t s_dropped;
static _Atomic uint32_t s_bad_len;
static _Atomic uint32_t s_out_of_range;

/* Add one to a counter; relaxed order is enough for statistics. */
static inline void count(_Atomic uint32_t *counter)
{
    atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed);
}

/* Recorder gain step: learn the baseline from the first packets, then force it, and return the
 * compensation factor for this packet. Runs only in the Wi-Fi task, so plain statics are safe. */
static float gain_compensation(const wifi_pkt_rx_ctrl_t *rx_ctrl)
{
    static uint32_t s_seen;                  /* router packets so far (recorder's s_count) */
    uint8_t agc_gain = 0;
    int8_t fft_gain = 0;
    float compensate = 1.0f;

    esp_csi_gain_ctrl_get_rx_gain(rx_ctrl, &agc_gain, &fft_gain);
    if (s_seen < GAIN_LEARN_PACKETS) {
        esp_csi_gain_ctrl_record_rx_gain(agc_gain, fft_gain);
    } else if (s_seen == GAIN_LEARN_PACKETS) {
        uint8_t agc_base = 0;
        int8_t fft_base = 0;
        esp_csi_gain_ctrl_get_rx_gain_baseline(&agc_base, &fft_base);
        esp_csi_gain_ctrl_set_rx_force_gain(agc_base, fft_base);
        ESP_LOGI(TAG, "gain fixed: fft_force %d, agc_force %d", fft_base, agc_base);
    }
    esp_csi_gain_ctrl_get_gain_compensation(&compensate, agc_gain, fft_gain);
    if (s_seen < UINT32_MAX) {
        ++s_seen;
    }
    return compensate;
}

/* Wi-Fi CSI callback: keep router packets of the right length, compensate, queue without waiting. */
static void csi_rx_cb(void *ctx, wifi_csi_info_t *info)
{
    (void)ctx;
    if (info == NULL || info->buf == NULL || memcmp(info->mac, s_bssid, sizeof(s_bssid)) != 0) {
        return;
    }
    count(&s_from_router);
    /* The recorder ran the gain step for every router packet, whatever its length. */
    const float gain = gain_compensation(&info->rx_ctrl);

    if (info->len != NODE_CSI_RAW_LEN) {
        count(&s_bad_len);
        return;
    }

    node_csi_packet_t packet;
    packet.timestamp_us = info->rx_ctrl.timestamp;
    for (int i = 0; i < NODE_CSI_RAW_LEN; ++i) {
        /* Recorder: (int16_t)(gain * buf[i]), i.e. truncation toward zero. Values outside int8
         * (or NaN) cannot go through the int8 amplitude path, so the packet is rejected. */
        const float value = gain * (float)info->buf[i];
        if (!(value > -129.0f && value < 128.0f)) {
            count(&s_out_of_range);
            return;
        }
        packet.raw[i] = (int8_t)(int)value;
    }

    if (xQueueSend(s_queue, &packet, 0) == pdTRUE) {
        count(&s_queued);
    } else {
        count(&s_dropped);
    }
}

esp_err_t node_csi_start(void)
{
    s_queue = xQueueCreate(NODE_CSI_QUEUE_LEN, sizeof(node_csi_packet_t));
    if (s_queue == NULL) {
        return ESP_ERR_NO_MEM;
    }
    esp_err_t err = node_wifi_get_bssid(s_bssid);
    if (err != ESP_OK) {
        return err;
    }

    /* LLTF only, for router compatibility (recorder settings for the ESP32-S3). */
    wifi_csi_config_t csi_config = {
        .lltf_en = true,
        .htltf_en = false,
        .stbc_htltf2_en = false,
        .ltf_merge_en = true,
        .channel_filter_en = true,
        .manu_scale = true,
        .shift = true,
    };
    err = esp_wifi_set_csi_config(&csi_config);
    if (err == ESP_OK) {
        err = esp_wifi_set_csi_rx_cb(csi_rx_cb, NULL);
    }
    if (err == ESP_OK) {
        err = esp_wifi_set_csi(true);
    }
    if (err == ESP_OK) {
        ESP_LOGI(TAG, "CSI on, router " MACSTR, MAC2STR(s_bssid));
    }
    return err;
}

QueueHandle_t node_csi_queue(void)
{
    return s_queue;
}

void node_csi_get_counters(node_csi_counters_t *out)
{
    out->from_router = atomic_load_explicit(&s_from_router, memory_order_relaxed);
    out->queued = atomic_load_explicit(&s_queued, memory_order_relaxed);
    out->dropped = atomic_load_explicit(&s_dropped, memory_order_relaxed);
    out->bad_len = atomic_load_explicit(&s_bad_len, memory_order_relaxed);
    out->out_of_range = atomic_load_explicit(&s_out_of_range, memory_order_relaxed);
}
