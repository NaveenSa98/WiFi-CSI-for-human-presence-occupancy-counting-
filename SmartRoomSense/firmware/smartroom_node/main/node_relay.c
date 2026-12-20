/* Relay output on NODE_RELAY_GPIO (low-level trigger module).
 * GPIO 4 on the ESP32-S3 is not a strapping pin (those are 0, 3, 45, 46) and is not used by the
 * N16R8's octal PSRAM/flash interface (at most GPIO 33-37), so driving it cannot affect boot. */
#include "node_relay.h"

#include <stdatomic.h>
#include "driver/gpio.h"
#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "soc/soc_caps.h"

#include "node_config.h"

static const char *TAG = "node_relay";

_Static_assert(NODE_RELAY_ACTIVE_LEVEL == 0 || NODE_RELAY_ACTIVE_LEVEL == 1,
               "NODE_RELAY_ACTIVE_LEVEL must be 0 or 1");
_Static_assert(((1ULL << NODE_RELAY_GPIO) & SOC_GPIO_VALID_OUTPUT_GPIO_MASK) != 0,
               "NODE_RELAY_GPIO cannot be an output");

#define RELAY_PIN       ((gpio_num_t)NODE_RELAY_GPIO)
#define LEVEL_ON        (NODE_RELAY_ACTIVE_LEVEL)
#define LEVEL_OFF       (1 - NODE_RELAY_ACTIVE_LEVEL)

/* Written by one task, read by others (MQTT later), hence atomic. */
static _Atomic bool s_ready;
static _Atomic bool s_on;

esp_err_t node_relay_init(void)
{
    /* Latch the OFF level first: the pin still floats as an input at this point, and when output
     * is enabled below it starts at OFF instead of whatever the register held. */
    esp_err_t err = gpio_set_level(RELAY_PIN, LEVEL_OFF);
    if (err != ESP_OK) {
        return err;
    }
    /* Input stays enabled so gpio_get_level reads the real pad level back for the log. */
    const gpio_config_t config = {
        .pin_bit_mask = 1ULL << NODE_RELAY_GPIO,
        .mode = GPIO_MODE_INPUT_OUTPUT,
        .pull_up_en = GPIO_PULLUP_DISABLE,
        .pull_down_en = GPIO_PULLDOWN_DISABLE,
        .intr_type = GPIO_INTR_DISABLE,
    };
    err = gpio_config(&config);
    if (err != ESP_OK) {
        return err;
    }
    atomic_store(&s_on, false);
    atomic_store(&s_ready, true);
    ESP_LOGI(TAG, "relay on GPIO %d ready: OFF (pin level %d)", NODE_RELAY_GPIO,
             gpio_get_level(RELAY_PIN));
    return ESP_OK;
}

esp_err_t node_relay_set(bool on)
{
    if (!atomic_load(&s_ready)) {
        return ESP_ERR_INVALID_STATE;
    }
    esp_err_t err = gpio_set_level(RELAY_PIN, on ? LEVEL_ON : LEVEL_OFF);
    if (err != ESP_OK) {
        return err;
    }
    if (atomic_exchange(&s_on, on) != on) {
        ESP_LOGI(TAG, "device %s (pin level %d)", on ? "ON" : "OFF", gpio_get_level(RELAY_PIN));
    }
    return ESP_OK;
}

bool node_relay_is_on(void)
{
    return atomic_load(&s_on);
}

esp_err_t node_relay_selftest(void)
{
    ESP_LOGI(TAG, "click test: %d x ON/OFF", NODE_RELAY_TEST_CYCLES);
    for (int i = 0; i < NODE_RELAY_TEST_CYCLES; ++i) {
        esp_err_t err = node_relay_set(true);
        vTaskDelay(pdMS_TO_TICKS(NODE_RELAY_TEST_HALF_MS));
        if (err == ESP_OK) {
            err = node_relay_set(false);
        }
        vTaskDelay(pdMS_TO_TICKS(NODE_RELAY_TEST_HALF_MS));
        if (err != ESP_OK) {
            node_relay_set(false);              /* best effort: never leave it ON */
            return err;
        }
    }
    ESP_LOGI(TAG, "click test done, relay OFF");
    return ESP_OK;
}
