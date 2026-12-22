/* MQTT reporting to the broker on the PC (Mosquitto). See node_mqtt.h.
 *
 * Tasks involved:
 *  - processing task (core 1): node_mqtt_post_state copies the decision under a spinlock and
 *    sets a notification bit; it never waits for the network.
 *  - esp-mqtt's own task: connects, reconnects every NODE_MQTT_RECONNECT_MS, runs the event
 *    handler below.
 *  - our publishing task (core 0, low priority): formats JSON and publishes. It only publishes
 *    while connected, so it never waits on a broker that is down (esp-mqtt holds its client lock
 *    during a connect attempt, which can take seconds). */
#include "node_mqtt.h"

#include <inttypes.h>
#include <stdatomic.h>
#include <stdio.h>
#include "esp_log.h"
#include "esp_system.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "mqtt_client.h"

#include "node_config.h"
#include "node_csi.h"
#include "node_proc.h"
#include "node_wifi.h"
#include "sr_model_data.h"

/* The state message writes count_proba as exactly three numbers, for people 0, 1, 2 (the classes
 * the dashboard expects; sr_count_classes is {0, 1, 2} for this model). */
_Static_assert(SR_COUNT_N_CLASSES == 3, "state JSON writes three count probabilities");

static const char *TAG = "node_mqtt";

#define TOPIC_STATE   NODE_MQTT_TOPIC_PREFIX "/state"
#define TOPIC_STATUS  NODE_MQTT_TOPIC_PREFIX "/status"
#define TOPIC_HEALTH  NODE_MQTT_TOPIC_PREFIX "/health"
#define MSG_ONLINE    "online"
#define MSG_OFFLINE   "offline"

/* Notification bits for the publishing task. */
#define NOTIFY_STATE      (1u << 0)   /* a new decision was posted */
#define NOTIFY_CONNECTED  (1u << 1)   /* the client (re)connected to the broker */

/* Largest JSON message; both formats stay well below it (checked at run time). */
#define JSON_MAX 384

/* Shared with the processing task: guarded by s_lock (short copies only). */
static portMUX_TYPE s_lock = portMUX_INITIALIZER_UNLOCKED;
static node_mqtt_state_t s_latest;
static uint32_t s_seq;              /* number of decisions posted (seq of s_latest) */
static bool s_have_state;
static bool s_pending;              /* s_latest not yet taken by the publishing task */
static uint32_t s_overwritten;      /* decisions replaced before they were published */
static TaskHandle_t s_task;

/* Set by the esp-mqtt event handler, read by the publishing task. */
static atomic_bool s_connected;
static atomic_uint s_connects;

/* Owned by the publishing task. */
static esp_mqtt_client_handle_t s_client;
static uint32_t s_sent;             /* state messages handed to the network */
static uint32_t s_failed;           /* publish or formatting errors */
static uint32_t s_skipped;          /* state messages not sent because the broker was unreachable */

static bool s_started;

/* Wake the publishing task with the given bit (no-op before it exists). */
static void notify(uint32_t bit)
{
    taskENTER_CRITICAL(&s_lock);
    TaskHandle_t task = s_task;
    taskEXIT_CRITICAL(&s_lock);
    if (task != NULL) {
        xTaskNotify(task, bit, eSetBits);
    }
}

void node_mqtt_post_state(const node_mqtt_state_t *state)
{
    if (state == NULL) {
        return;
    }
    taskENTER_CRITICAL(&s_lock);
    if (s_pending) {
        ++s_overwritten;
    }
    s_latest = *state;
    ++s_seq;
    s_have_state = true;
    s_pending = true;
    taskEXIT_CRITICAL(&s_lock);
    notify(NOTIFY_STATE);
}

/* Short name of a decision state, as published. */
static const char *state_name(sr_state_t state)
{
    switch (state) {
    case SR_STATE_OFF: return "OFF";
    case SR_STATE_ON: return "ON";
    case SR_STATE_FAULT: return "FAULT";
    default: return "?";
    }
}

/* Why the sensor is (not) giving decisions: model self-test, stream, or fine. */
static const char *sensor_name(sr_state_t state)
{
    if (!node_proc_model_ok()) {
        return "model_failed";
    }
    return state == SR_STATE_FAULT ? "no_stream" : "ok";
}

/* JSON for <prefix>/state. Values that do not exist in FAULT are null; off_in_s is null unless the
 * empty timer is running while ON. Returns the length, or -1 if the buffer was too small. */
static int format_state(char *buf, size_t size, uint32_t seq, const node_mqtt_state_t *s)
{
    char off_in[16] = "null";
    if (s->has_values && s->off_in_s >= 0.0) {
        snprintf(off_in, sizeof(off_in), "%.1f", s->off_in_s);   /* <= off_hold_s: always fits */
    }
    int n;
    if (s->has_values) {
        n = snprintf(buf, size,
                     "{\"seq\":%" PRIu32 ",\"presence\":%s,\"p_occupied\":%.4f,\"p_smooth\":%.4f,"
                     "\"count\":%" PRId32 ",\"count_raw\":%" PRId32 ",\"count_proba\":[%.4f,%.4f,%.4f],"
                     "\"state\":\"%s\",\"device\":\"%s\","
                     "\"sensor\":\"%s\",\"model_id\":\"%s\",\"uptime_s\":%.1f,"
                     "\"off_in_s\":%s,\"off_hold_s\":%.1f}",
                     seq, s->state == SR_STATE_ON ? "true" : "false", s->p_occupied, s->p_smooth,
                     s->count, s->count_raw, s->count_proba[0], s->count_proba[1], s->count_proba[2],
                     state_name(s->state), s->device_on ? "ON" : "OFF",
                     sensor_name(s->state), SR_MODEL_ID, s->uptime_s, off_in, s->off_hold_s);
    } else {
        n = snprintf(buf, size,
                     "{\"seq\":%" PRIu32 ",\"presence\":null,\"p_occupied\":null,\"p_smooth\":null,"
                     "\"count\":null,\"count_raw\":null,\"count_proba\":null,\"state\":\"%s\",\"device\":\"%s\","
                     "\"sensor\":\"%s\",\"model_id\":\"%s\",\"uptime_s\":%.1f,"
                     "\"off_in_s\":null,\"off_hold_s\":%.1f}",
                     seq, state_name(s->state), s->device_on ? "ON" : "OFF",
                     sensor_name(s->state), SR_MODEL_ID, s->uptime_s, s->off_hold_s);
    }
    return (n < 0 || (size_t)n >= size) ? -1 : n;
}

/* JSON for <prefix>/health: board resources and running totals since boot.
 * Returns the length, or -1 if the buffer was too small. */
static int format_health(char *buf, size_t size, bool connected)
{
    node_csi_counters_t csi;
    node_csi_get_counters(&csi);
    taskENTER_CRITICAL(&s_lock);
    const uint32_t overwritten = s_overwritten;
    const uint32_t posted = s_seq;
    const sr_state_t state = s_have_state ? s_latest.state : SR_STATE_OFF;
    taskEXIT_CRITICAL(&s_lock);

    const int n = snprintf(buf, size,
        "{\"uptime_s\":%.1f,\"model_id\":\"%s\",\"model_ok\":%s,\"state\":\"%s\",\"sensor\":\"%s\","
        "\"heap_free\":%u,\"heap_min\":%u,\"rssi\":%d,"
        "\"csi_router\":%" PRIu32 ",\"csi_dropped\":%" PRIu32 ",\"csi_bad_len\":%" PRIu32
        ",\"csi_out_of_range\":%" PRIu32 ","
        "\"mqtt_connected\":%s,\"mqtt_connects\":%u,\"states_posted\":%" PRIu32 ",\"states_sent\":%" PRIu32
        ",\"states_skipped\":%" PRIu32 ",\"states_overwritten\":%" PRIu32 ",\"publish_failed\":%" PRIu32
        ",\"mqtt_stack_free\":%u}",
        (double)esp_timer_get_time() / 1e6, SR_MODEL_ID, node_proc_model_ok() ? "true" : "false",
        state_name(state), sensor_name(state),
        (unsigned)esp_get_free_heap_size(), (unsigned)esp_get_minimum_free_heap_size(), node_wifi_rssi(),
        csi.from_router, csi.dropped, csi.bad_len, csi.out_of_range,
        connected ? "true" : "false", (unsigned)atomic_load(&s_connects), posted, s_sent,
        s_skipped, overwritten, s_failed, (unsigned)uxTaskGetStackHighWaterMark(NULL));
    return (n < 0 || (size_t)n >= size) ? -1 : n;
}

/* Publish one message; true if esp-mqtt accepted it. */
static bool publish(const char *topic, const char *payload, int len, int qos, int retain)
{
    if (esp_mqtt_client_publish(s_client, topic, payload, len, qos, retain) < 0) {
        ++s_failed;
        return false;
    }
    return true;
}

/* Take the latest decision (if any) and publish it, or count it as skipped when offline. */
static void send_latest_state(bool connected)
{
    node_mqtt_state_t state;
    taskENTER_CRITICAL(&s_lock);
    const bool have = s_have_state;
    const uint32_t seq = s_seq;
    state = s_latest;
    s_pending = false;
    taskEXIT_CRITICAL(&s_lock);
    if (!have) {
        return;
    }
    if (!connected) {
        ++s_skipped;
        return;
    }
    char json[JSON_MAX];
    const int len = format_state(json, sizeof(json), seq, &state);
    if (len < 0) {
        ++s_failed;
        ESP_LOGE(TAG, "state message too long");
        return;
    }
    if (publish(TOPIC_STATE, json, len, 0, 0)) {
        ++s_sent;
    }
}

/* Health: always on the serial log, and to the broker when connected. */
static void send_health(bool connected)
{
    char json[JSON_MAX];
    const int len = format_health(json, sizeof(json), connected);
    if (len < 0) {
        ++s_failed;
        ESP_LOGE(TAG, "health message too long");
        return;
    }
    ESP_LOGI(TAG, "health %s", json);
    if (connected) {
        publish(TOPIC_HEALTH, json, len, 0, 0);
    }
}

/* Publishing task: waits for a new decision, a (re)connect or the health period. */
static void mqtt_task(void *arg)
{
    (void)arg;
    const TickType_t health_ticks = pdMS_TO_TICKS(NODE_MQTT_HEALTH_PERIOD_MS);
    TickType_t last_health = xTaskGetTickCount();

    for (;;) {
        const TickType_t since = xTaskGetTickCount() - last_health;
        const TickType_t wait = since >= health_ticks ? 0 : health_ticks - since;
        uint32_t bits = 0;
        xTaskNotifyWait(0, UINT32_MAX, &bits, wait);
        const bool connected = atomic_load(&s_connected);

        bool send_state = (bits & NOTIFY_STATE) != 0;
        if ((bits & NOTIFY_CONNECTED) && connected) {
            /* Overwrites the retained "offline" (last will) left by an earlier connection. */
            publish(TOPIC_STATUS, MSG_ONLINE, sizeof(MSG_ONLINE) - 1, 1, 1);
            send_health(true);
            last_health = xTaskGetTickCount();
            send_state = true;          /* the dashboard gets the current state at once */
        }
        if (send_state) {
            send_latest_state(connected);
        }
        if (xTaskGetTickCount() - last_health >= health_ticks) {
            last_health = xTaskGetTickCount();
            send_health(connected);
        }
    }
}

/* esp-mqtt events (its own task): track the connection and wake the publishing task. */
static void mqtt_event_handler(void *arg, esp_event_base_t base, int32_t id, void *data)
{
    (void)arg;
    (void)base;
    (void)data;
    switch ((esp_mqtt_event_id_t)id) {
    case MQTT_EVENT_CONNECTED:
        atomic_store(&s_connected, true);
        atomic_fetch_add(&s_connects, 1u);
        ESP_LOGI(TAG, "connected to %s", NODE_MQTT_BROKER_URI);
        notify(NOTIFY_CONNECTED);
        break;
    case MQTT_EVENT_DISCONNECTED:
        if (atomic_exchange(&s_connected, false)) {
            ESP_LOGW(TAG, "lost the broker; retrying every %d s (device output keeps working)",
                     NODE_MQTT_RECONNECT_MS / 1000);
        } else {
            ESP_LOGW(TAG, "broker %s not reachable; retrying in %d s",
                     NODE_MQTT_BROKER_URI, NODE_MQTT_RECONNECT_MS / 1000);
        }
        break;
    default:
        break;
    }
}

esp_err_t node_mqtt_start(void)
{
    if (s_started) {
        return ESP_ERR_INVALID_STATE;
    }
    s_started = true;
    if (NODE_MQTT_ENABLED == 0) {
        ESP_LOGI(TAG, "MQTT disabled (NODE_MQTT_ENABLED = 0)");
        return ESP_OK;
    }

    const esp_mqtt_client_config_t cfg = {
        .broker.address.uri = NODE_MQTT_BROKER_URI,
        .credentials.client_id = NODE_MQTT_CLIENT_ID,
        .session.last_will = {
            .topic = TOPIC_STATUS,
            .msg = MSG_OFFLINE,
            .msg_len = sizeof(MSG_OFFLINE) - 1,
            .qos = 1,
            .retain = 1,
        },
        .session.keepalive = NODE_MQTT_KEEPALIVE_S,
        .network.reconnect_timeout_ms = NODE_MQTT_RECONNECT_MS,
    };
    s_client = esp_mqtt_client_init(&cfg);
    if (s_client == NULL) {
        return ESP_ERR_NO_MEM;
    }
    esp_err_t err = esp_mqtt_client_register_event(s_client, MQTT_EVENT_ANY, mqtt_event_handler, NULL);
    if (err != ESP_OK) {
        return err;
    }

    /* The task exists before the client starts, so the first CONNECTED notification reaches it. */
    TaskHandle_t task = NULL;
    if (xTaskCreatePinnedToCore(mqtt_task, "node_mqtt", NODE_MQTT_TASK_STACK, NULL,
                                NODE_MQTT_TASK_PRIORITY, &task, NODE_MQTT_TASK_CORE) != pdPASS) {
        return ESP_ERR_NO_MEM;
    }
    taskENTER_CRITICAL(&s_lock);
    s_task = task;
    taskEXIT_CRITICAL(&s_lock);

    ESP_LOGI(TAG, "broker %s, topics %s/{state,status,health}", NODE_MQTT_BROKER_URI, NODE_MQTT_TOPIC_PREFIX);
    return esp_mqtt_client_start(s_client);
}
