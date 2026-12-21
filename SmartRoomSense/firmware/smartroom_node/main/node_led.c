/* Device-state LED on NODE_LED_GPIO, driven by the espressif/led_strip component (RMT backend).
 * GPIO 48 on the ESP32-S3 is not a strapping pin (those are 0, 3, 45, 46) and is not used by the
 * N16R8's octal flash/PSRAM interface (GPIO 33-37). */
#include "node_led.h"

#include <stdint.h>
#include "esp_log.h"
#include "led_strip.h"
#include "soc/soc_caps.h"

#include "node_config.h"

static const char *TAG = "node_led";

_Static_assert(((1ULL << NODE_LED_GPIO) & SOC_GPIO_VALID_OUTPUT_GPIO_MASK) != 0,
               "NODE_LED_GPIO cannot be an output");
_Static_assert(NODE_LED_BRIGHTNESS >= 1 && NODE_LED_BRIGHTNESS <= 255, "NODE_LED_BRIGHTNESS must be 1-255");

#define LED_RMT_RESOLUTION_HZ (10 * 1000 * 1000)    /* 10 MHz: 0.1 us ticks for the WS2812 timing */

typedef enum { COLOUR_STARTING, COLOUR_OFF, COLOUR_ON, COLOUR_FAULT, COLOUR_COUNT } colour_t;

typedef struct {
    uint8_t red, green, blue;
    const char *name;
} colour_spec_t;

static const colour_spec_t COLOURS[COLOUR_COUNT] = {
    [COLOUR_STARTING] = { 0, 0, NODE_LED_BRIGHTNESS, "blue (starting)" },
    [COLOUR_OFF] = { 0, 0, 0, "off (device OFF)" },
    [COLOUR_ON] = { NODE_LED_BRIGHTNESS, NODE_LED_BRIGHTNESS, NODE_LED_BRIGHTNESS, "white (device ON)" },
    [COLOUR_FAULT] = { NODE_LED_BRIGHTNESS, 0, 0, "red (FAULT, device ON)" },
};

static led_strip_handle_t s_strip;     /* NULL until node_led_init succeeds */
static int s_shown = -1;               /* colour on the LED; -1 = unknown (before init or after an error) */

/* Write one colour to the LED unless it is already shown. */
static esp_err_t show_colour(colour_t colour)
{
    if (s_strip == NULL) {
        return ESP_ERR_INVALID_STATE;
    }
    if ((int)colour == s_shown) {
        return ESP_OK;
    }
    const colour_spec_t *c = &COLOURS[colour];
    esp_err_t err = led_strip_set_pixel(s_strip, 0, c->red, c->green, c->blue);
    if (err == ESP_OK) {
        err = led_strip_refresh(s_strip);
    }
    if (err != ESP_OK) {
        s_shown = -1;                   /* unknown: the next call writes again */
        return err;
    }
    s_shown = (int)colour;
    ESP_LOGI(TAG, "LED %s", c->name);
    return ESP_OK;
}

esp_err_t node_led_init(void)
{
    if (s_strip != NULL) {
        return ESP_ERR_INVALID_STATE;
    }
    const led_strip_config_t strip_config = {
        .strip_gpio_num = NODE_LED_GPIO,
        .max_leds = 1,
        .led_model = LED_MODEL_WS2812,
        .color_component_format = LED_STRIP_COLOR_COMPONENT_FMT_GRB,   /* WS2812 byte order */
        .flags = { .invert_out = 0 },
    };
    const led_strip_rmt_config_t rmt_config = {
        .clk_src = RMT_CLK_SRC_DEFAULT,
        .resolution_hz = LED_RMT_RESOLUTION_HZ,
        .mem_block_symbols = 0,         /* driver default */
        .flags = { .with_dma = 0 },     /* one LED: no DMA needed */
    };
    led_strip_handle_t strip = NULL;
    const esp_err_t err = led_strip_new_rmt_device(&strip_config, &rmt_config, &strip);
    if (err != ESP_OK) {
        return err;
    }
    s_strip = strip;
    ESP_LOGI(TAG, "status LED on GPIO %d ready", NODE_LED_GPIO);
    return show_colour(COLOUR_STARTING);
}

esp_err_t node_led_show(sr_state_t state)
{
    switch (state) {
    case SR_STATE_OFF: return show_colour(COLOUR_OFF);
    case SR_STATE_ON: return show_colour(COLOUR_ON);
    case SR_STATE_FAULT: return show_colour(COLOUR_FAULT);
    default: return ESP_ERR_INVALID_ARG;
    }
}
