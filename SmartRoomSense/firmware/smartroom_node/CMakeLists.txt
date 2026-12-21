# SmartRoomSense node: on-board CSI presence detection, device output (status LED, optional relay) and MQTT reporting.
cmake_minimum_required(VERSION 3.16)

# Shared components: smartroom_model (trees + exported models) and smartroom_dsp (pipeline,
# features, decision). Both are checked bit-for-bit against Python by src/deploy/parity.py.
set(EXTRA_COMPONENT_DIRS "${CMAKE_CURRENT_LIST_DIR}/../components")

include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(smartroom_node)
