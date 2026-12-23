# SmartRoomSense

**Camera-free human presence detection with Wi-Fi signals, running entirely on an ESP32-S3.**

SmartRoomSense watches a room through the Wi-Fi signal of an ordinary home router.
When people move or sit in the room, they change how the Wi-Fi signal travels.
A small ESP32-S3 board measures these changes, decides **on the board itself** whether
the room is occupied, and switches a device **ON** when someone is present and **OFF**
after the room has stayed empty for a while. A web dashboard shows the result live.

> MSc capstone project (Data Science and Artificial Intelligence, University of Moratuwa).

---

## What it does

| | |
|---|---|
| **Main task** | Detect whether the room is **occupied or empty** |
| **Extra task** | Estimate the number of people (**0, 1 or 2**), shown on the dashboard only |
| **Device control** | Device ON when someone is present, OFF after 90 s of an empty room (the board LED stands in for a light or a fan) |
| **Hardware** | One ESP32-S3 board + the existing home router. No camera, no wearable |
| **Privacy** | No images. No raw signal leaves the board, only the results |

The device is controlled **only by presence**. The people count is for display, so a wrong
count can never switch the device off.

---

## How it works

![System architecture](assets/architecture.png)

1. **Sense.** The ESP32-S3 pings the router about 100 times per second. Every reply carries
   **Channel State Information (CSI)**: how the Wi-Fi signal changed on 52 frequency
   sub-channels.
2. **Clean.** The board removes spikes, puts the signal on an even time grid, filters out
   fast noise and cuts it into 5-second windows (a new window every 2.5 s).
3. **Decide.** 13 simple features per window go into two small tree models:
   a **LightGBM** presence model and a **random forest** count model.
4. **Act.** A decision layer smooths the presence result and switches the device:
   fast ON, slow OFF, and a fail-safe that keeps the device ON if the signal is lost.
5. **Show.** Results are sent over **MQTT** to a web dashboard.

Everything in steps 1–4 runs **on the board**. The PC is needed only for the dashboard.

### Processing pipeline

![Processing pipeline](assets/pipeline.png)

### Decision layer (device ON/OFF)

![Decision layer](assets/decision_layer.png)

| Rule | Value |
|---|---|
| Smoothing | average of the last 8 windows (20 s) |
| Switch ON | 3 occupied windows in a row |
| Switch OFF | room empty for 90 s |
| Fail-safe | no signal for 15 s → FAULT, device stays ON |

---

## Dashboard

![Dashboard](assets/dashboard.png)

The dashboard shows the live presence probability, the device state, the people count,
a timeline and the board's health. It also has a **guided calibration**: the user records a
few short clips (empty room, people sitting, people walking) and the models are retrained to
fit that room.

---

## Results

All results are on data the model never saw: **leave-one-day-out** on Room A (train on 3 days,
test on the 4th) and a **separate room** (Room B).

| Result | Value |
|---|---|
| Presence, unseen days (balanced accuracy) | **0.73** |
| Presence, unseen room | 0.675 |
| Presence with calibration (Room A / Room B) | 0.81 / 0.72 |
| People count, unseen days (macro F1) | 0.48 |
| Device switches per hour: without → with decision layer | 234 → **5** |
| Wrong OFF while people present, per hour: without → with | 112 → **2.6** |
| Time per window on the ESP32-S3 | **258 ms** (one window every 2.5 s) |
| C code on the board vs Python | same decisions on **all 3,143** test windows |
| **Live tests on the board** (32 min, base model) | ON 16–21 s after someone walks in, OFF ~80 s after the room empties, **0 false OFF, 0 false ON** |

![Model results](assets/model_results.png)

![Decision timelines](assets/decision_timelines.png)

**In short:** walking people are detected almost perfectly. People who sit very still are the
hard case, because they change the signal very little. The decision layer turns the noisy
per-window output into stable, safe switching.

---

## Repository structure

```
SmartRoomSense/
├── firmware/
│   ├── csi_recv_router/   # recorder firmware (data collection)
│   ├── smartroom_node/    # final firmware: CSI → pipeline → models → LED + MQTT
│   ├── components/        # C pipeline and exported tree models
│   └── mosquitto/         # MQTT broker config
├── src/
│   ├── collect/           # record and check CSI data
│   ├── realtime/          # streaming pipeline, features, models, decision layer
│   ├── deploy/            # export models to C, self-test, parity test
│   ├── dashboard/         # dashboard server
│   └── evaluation/        # live-test markers and scoring
├── dashboard/             # dashboard web front end
├── notebooks/             # data inspection, signal processing, models, calibration
├── models/                # trained models and settings
└── tests/                 # automated tests (pytest)
```

---

## Quick start

All commands run from the `SmartRoomSense/` folder.

**1. Install**

```bash
uv sync                 # Python 3.13 + locked packages
```

For the firmware, install **ESP-IDF 5.5.6**.

**2. Set your Wi-Fi details** (never committed)

```bash
cp firmware/smartroom_node/main/wifi_creds.example.h firmware/smartroom_node/main/wifi_creds.h
```

Fill in your 2.4 GHz network in `wifi_creds.h`, and set your MQTT broker address in
`firmware/smartroom_node/main/node_config.h`.

**3. Build and flash the board**

```bash
cd firmware/smartroom_node
idf.py build flash monitor
```

**4. Start the broker and the dashboard**

```bash
mosquitto -c firmware/mosquitto/smartroom.conf
uv run python -m src.dashboard --mqtt 127.0.0.1
```

Open the address it prints. Other modes:

```bash
uv run python -m src.dashboard --serial COM4          # PC runs the models on live CSI
uv run python -m src.dashboard --replay FILE.csv      # play back a recording
```

**5. Run the tests**

```bash
uv run pytest
```

---

## Hardware

- ESP32-S3 development board (N16R8: 16 MB flash, 8 MB PSRAM)
- Any 2.4 GHz home Wi-Fi router (used as it is, no changes)
- A PC for the MQTT broker and the dashboard

---

## Limitations

- Trained on one room over four days with two people, so the dataset is small.
- People who sit very still are often missed (only the signal amplitude is used, not the phase).
- Counting is limited to 0–2 people and is not reliable enough to control anything.
- A new room needs calibration, and even then it works less well than the training room.

## Future work

- Collect more data in more rooms, with an external antenna.
- Train a neural network model on the larger dataset, so it can learn better features
  directly from the CSI for presence detection and people counting.
- Use the CSI phase to detect still people (breathing).
- Better generalisation to new rooms, starting with data augmentation.
- Drive real lights or fans through a relay and measure the energy saved.

---

## Acknowledgements

Built on Espressif's [ESP-CSI](https://github.com/espressif/esp-csi) examples. The
[WiCount](https://huggingface.co/datasets/RS2002/WiCount) dataset was used to test the
pipeline at the start of the project.
