idf_component_register(SRCS "app_main.c" "node_wifi.c" "node_csi.c" "node_proc.c" "node_relay.c" "node_led.c"
                            "node_mqtt.c" "node_selftest.c" "selftest_data.c"
                       INCLUDE_DIRS "."
                       REQUIRES esp_wifi esp_netif esp_event esp_timer esp_driver_gpio nvs_flash
                                lwip log mqtt smartroom_dsp smartroom_model)

target_compile_options(${COMPONENT_LIB} PRIVATE -Wall -Wextra -Werror)
