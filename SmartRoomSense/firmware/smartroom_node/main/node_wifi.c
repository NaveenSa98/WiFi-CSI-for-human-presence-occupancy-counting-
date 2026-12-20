/* Wi-Fi station connection and router ping. Settings follow firmware/csi_recv_router. */
#include "node_wifi.h"

#include <stdatomic.h>
#include <string.h>
#include "freertos/FreeRTOS.h"
#include "freertos/event_groups.h"
#include "esp_event.h"
#include "esp_log.h"
#include "esp_netif.h"
#include "esp_wifi.h"
#include "lwip/ip4_addr.h"
#include "ping/ping_sock.h"

#include "node_config.h"
#include "wifi_creds.h"

static const char *TAG = "node_wifi";

#define WIFI_GOT_IP_BIT BIT0

static EventGroupHandle_t s_wifi_events;
static esp_netif_t *s_sta_netif;

/* Ping session (NULL until node_wifi_start_ping). Written by app_main's task, read by the
 * event task, hence atomic. */
static _Atomic(esp_ping_handle_t) s_ping;

/* Wi-Fi/IP events: connect at start, reconnect after a drop, flag the IP address.
 * The ping is paused while Wi-Fi is down: otherwise every send fails and logs an error 100 times
 * a second. It resumes on the next IP address, so CSI comes back without a reset. */
static void wifi_event_handler(void *arg, esp_event_base_t base, int32_t id, void *data)
{
    (void)arg;
    if (base == WIFI_EVENT && id == WIFI_EVENT_STA_START) {
        esp_wifi_connect();
    } else if (base == WIFI_EVENT && id == WIFI_EVENT_STA_DISCONNECTED) {
        const wifi_event_sta_disconnected_t *info = (const wifi_event_sta_disconnected_t *)data;
        esp_ping_handle_t ping = atomic_load(&s_ping);
        if (ping != NULL) {
            esp_ping_stop(ping);
        }
        ESP_LOGW(TAG, "Wi-Fi disconnected (reason %d), retrying", info != NULL ? (int)info->reason : -1);
        esp_wifi_connect();
    } else if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP) {
        xEventGroupSetBits(s_wifi_events, WIFI_GOT_IP_BIT);
        esp_ping_handle_t ping = atomic_load(&s_ping);
        if (ping != NULL) {
            ESP_LOGI(TAG, "Wi-Fi back: ping resumed");
            esp_ping_start(ping);
        }
    }
}

void node_wifi_connect(void)
{
    s_wifi_events = xEventGroupCreate();
    if (s_wifi_events == NULL) {
        ESP_ERROR_CHECK(ESP_ERR_NO_MEM);
    }
    s_sta_netif = esp_netif_create_default_wifi_sta();

    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));
    ESP_ERROR_CHECK(esp_event_handler_register(WIFI_EVENT, ESP_EVENT_ANY_ID, wifi_event_handler, NULL));
    ESP_ERROR_CHECK(esp_event_handler_register(IP_EVENT, IP_EVENT_STA_GOT_IP, wifi_event_handler, NULL));

    wifi_config_t wifi_config = { 0 };
    strlcpy((char *)wifi_config.sta.ssid, WIFI_SSID, sizeof(wifi_config.sta.ssid));
    strlcpy((char *)wifi_config.sta.password, WIFI_PASS, sizeof(wifi_config.sta.password));

    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &wifi_config));
    ESP_ERROR_CHECK(esp_wifi_start());

    ESP_LOGI(TAG, "Connecting to %s ...", WIFI_SSID);
    xEventGroupWaitBits(s_wifi_events, WIFI_GOT_IP_BIT, pdFALSE, pdTRUE, portMAX_DELAY);

    /* No power saving: keeps the CSI cadence and time stamps stable (as in the recorder). */
    ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));
}

esp_err_t node_wifi_get_bssid(uint8_t bssid[6])
{
    wifi_ap_record_t ap = { 0 };
    esp_err_t err = esp_wifi_sta_get_ap_info(&ap);
    if (err == ESP_OK) {
        memcpy(bssid, ap.bssid, 6);
    }
    return err;
}

int node_wifi_rssi(void)
{
    wifi_ap_record_t ap = { 0 };
    return esp_wifi_sta_get_ap_info(&ap) == ESP_OK ? ap.rssi : 0;
}

esp_err_t node_wifi_start_ping(void)
{
    esp_netif_ip_info_t ip_info;
    esp_err_t err = esp_netif_get_ip_info(s_sta_netif, &ip_info);
    if (err != ESP_OK) {
        return err;
    }
    ESP_LOGI(TAG, "got ip: " IPSTR ", gateway: " IPSTR, IP2STR(&ip_info.ip), IP2STR(&ip_info.gw));

    esp_ping_config_t ping_config = ESP_PING_DEFAULT_CONFIG();
    ping_config.count = 0;                                  /* forever */
    ping_config.interval_ms = 1000 / NODE_PING_RATE_HZ;
    /* The ping task is stop-and-wait: a lost reply would block it for the default 1 s timeout.
     * CSI comes from every reply that does arrive, so a short timeout loses nothing. */
    ping_config.timeout_ms = NODE_PING_TIMEOUT_MS;
    ping_config.task_stack_size = NODE_PING_TASK_STACK;
    ping_config.data_size = 1;
    ping_config.target_addr.u_addr.ip4.addr = ip4_addr_get_u32(&ip_info.gw);
    ping_config.target_addr.type = ESP_IPADDR_TYPE_V4;

    esp_ping_callbacks_t callbacks = { 0 };
    esp_ping_handle_t ping = NULL;
    err = esp_ping_new_session(&ping_config, &callbacks, &ping);
    if (err != ESP_OK) {
        return err;
    }
    atomic_store(&s_ping, ping);        /* from now on the event handler pauses / resumes it */
    return esp_ping_start(ping);
}
