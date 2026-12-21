/* Build-time settings of the SmartRoomSense node, in one place. */
#pragma once

/* Ping to the router: every reply carries one CSI packet. Same rate and timeouts as the recorder. */
#define NODE_PING_RATE_HZ          100
#define NODE_PING_TIMEOUT_MS       20
#define NODE_PING_TASK_STACK       3072

/* CSI callback -> processing task. 128 packets = 1.28 s of slack at 100 packets/s; a window takes
 * ~260 ms, during which step 3 saw at most 30 packets waiting. Costs 132 B per packet (~17 KB). */
#define NODE_CSI_QUEUE_LEN         128

/* Processing task: pinned to core 1, away from the Wi-Fi task (core 0).
 * Step 3 measured 2.1 KB free of 8 KB; 12 KB leaves a wide margin. */
#define NODE_PROC_TASK_CORE        1
#define NODE_PROC_TASK_PRIORITY    5
#define NODE_PROC_TASK_STACK       12288

/* Health log on the serial monitor. */
#define NODE_REPORT_PERIOD_MS      5000

/* Device-state indicator: the on-board WS2812 RGB LED on GPIO 48 (espressif/led_strip component).
 * blue = starting (no decision yet), off = device OFF, white = device ON (like the light it stands
 * for; all three channels at NODE_LED_BRIGHTNESS, ~3 x 8 mA at 100), red = FAULT (device ON).
 * It stands in for the controlled light; it is always used. */
#define NODE_LED_GPIO              48
#define NODE_LED_BRIGHTNESS        100  /* 1-255 per colour channel; 255 is glaring at close range */

/* Relay output. 0 = disabled: the LED is the only device output and GPIO 4 is never touched
 * (relay switching caused brownout resets on 2026-12-21). 1 = the relay follows the decision too. */
#define NODE_RELAY_ENABLED         0

/* Relay module: 1 channel, low-level trigger, IN wired to GPIO 4 (VCC -> 3V3, GND -> GND).
 * Low level = relay energised (device ON); high level = released (device OFF). */
#define NODE_RELAY_GPIO            4
#define NODE_RELAY_ACTIVE_LEVEL    0

/* 1 = click test at boot (relay ON/OFF NODE_RELAY_TEST_CYCLES times) to check the wiring.
 * Step 2 only; set to 0 once the wiring is confirmed. Only used when NODE_RELAY_ENABLED is 1. */
#define NODE_RELAY_SELFTEST        0
#define NODE_RELAY_TEST_CYCLES     3
#define NODE_RELAY_TEST_HALF_MS    1000

/* A gap above this between packets splits the stream into segments (SR_BREAK_MS in Python);
 * counted in the health log only, the pipeline does the split itself. */
#define NODE_GAP_BREAK_US          50000u

/* A time-stamp jump above this (board reset, outage) starts a new stream, and windows still
 * completed from before the jump are dropped (RESTART_GAP_S in src/dashboard/engine.py). */
#define NODE_RESTART_GAP_US        2000000u

/* How often the decision layer checks for a missing stream (FAULT after SR_DECISION_FAULT_AFTER_S). */
#define NODE_FAULT_CHECK_MS        1000

/* MQTT reporting (step 4). 0 = off: the board runs exactly as in step 3 (used for the
 * MQTT on/off resource comparison in step 6). */
#define NODE_MQTT_ENABLED          1

/* Broker: Mosquitto on the PC. Set to the PC's IPv4 address on the same Wi-Fi (ipconfig);
 * if the router gives the PC a new address, change it here and rebuild. */
#define NODE_MQTT_BROKER_URI       "mqtt://192.168.1.8:1883"
#define NODE_MQTT_CLIENT_ID        "smartroom-roomA"

/* Topics: <prefix>/state (every window, ~2.5 s), <prefix>/status (online/offline, retained,
 * offline set by the broker as last will), <prefix>/health (every NODE_MQTT_HEALTH_PERIOD_MS). */
#define NODE_MQTT_TOPIC_PREFIX     "smartroom/roomA"
#define NODE_MQTT_HEALTH_PERIOD_MS 30000

/* Keep-alive: the broker publishes the last will ("offline") if it hears nothing for
 * 1.5 x this (Mosquitto rule), i.e. ~15 s after the board dies or loses Wi-Fi. */
#define NODE_MQTT_KEEPALIVE_S      10
#define NODE_MQTT_RECONNECT_MS     5000

/* Our publishing task: low priority, on core 0, so it never competes with processing on core 1. */
#define NODE_MQTT_TASK_CORE        0
#define NODE_MQTT_TASK_PRIORITY    3
#define NODE_MQTT_TASK_STACK       4096
