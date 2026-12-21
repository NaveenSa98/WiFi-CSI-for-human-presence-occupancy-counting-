/* SmartRoomSense node: on-device CSI occupancy sensing for an energy-saving smart room.
 *
 * Start-up: outputs OFF (relay, if enabled) and status LED blue -> model check + self-test on
 * recorded packets -> Wi-Fi -> CSI -> processing task on core 1 (pipeline -> features -> models ->
 * decision -> LED / relay) -> router ping -> MQTT reporting to the broker on the PC (node_mqtt.h). */
#include "esp_event.h"
#include "esp_log.h"
#include "esp_netif.h"
#include "nvs_flash.h"

#include "node_config.h"
#include "node_csi.h"
#include "node_led.h"
#include "node_mqtt.h"
#include "node_proc.h"
#include "node_relay.h"
#include "node_wifi.h"

static const char *TAG = "smartroom_node";

/* Initialise NVS (needed by Wi-Fi); erase and retry if the partition layout changed. */
static void init_nvs(void)
{
    esp_err_t err = nvs_flash_init();
    if (err == ESP_ERR_NVS_NO_FREE_PAGES || err == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        err = nvs_flash_init();
    }
    ESP_ERROR_CHECK(err);
}

void app_main(void)
{
#if NODE_RELAY_ENABLED
    /* Relay first: put the pin at OFF as early as possible after reset. */
    ESP_ERROR_CHECK(node_relay_init());
#if NODE_RELAY_SELFTEST
    ESP_ERROR_CHECK(node_relay_selftest());
#endif
#endif

    /* Status LED: blue until the first decision. Not fatal: without it the board still senses,
     * decides and reports over MQTT. */
    const esp_err_t led_err = node_led_init();
    if (led_err != ESP_OK) {
        ESP_LOGE(TAG, "status LED unavailable: %s", esp_err_to_name(led_err));
    }

    /* Before Wi-Fi, so the self-test has the CPU to itself and no packets wait meanwhile.
     * A failed self-test does not stop the board: it then keeps the device ON (fail-safe). */
    ESP_ERROR_CHECK(node_proc_init());

    init_nvs();
    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());

    node_wifi_connect();
    /* The processing task's queue is created by node_csi_start, so CSI starts first; packets that
     * arrive before the task runs simply wait in the queue. */
    ESP_ERROR_CHECK(node_csi_start());
    ESP_ERROR_CHECK(node_proc_start());
    ESP_ERROR_CHECK(node_wifi_start_ping());
    /* Last: reporting only. A broker that is down does not stop the board (it keeps retrying). */
    ESP_ERROR_CHECK(node_mqtt_start());
    ESP_LOGI(TAG, "running");
}
