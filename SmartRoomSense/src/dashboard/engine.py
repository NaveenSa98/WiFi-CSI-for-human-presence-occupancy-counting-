"""Live engine: packets from a source -> 5 s windows -> model -> one message per window.

Runs in its own thread. Each prediction is handed to ``publish`` (the dashboard's broadcaster) as a
JSON-ready dict:

    {"type": "window", "ts": <ms since epoch>, "p_occupied": float, "occupied": bool,
     "count": 0|1|2, "count_proba": [p0, p1, p2]}

A new stream (with the 5 s warm-up, like the start of a recording) is started when the source says
so (STREAM_BREAK) and when the firmware time stamp jumps by more than RESTART_GAP_S: that happens
when the ESP32 resets (its counter restarts from 0) or after a long outage.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from typing import Any

from src.collect.common import TIMESTAMP_WRAP
from src.dashboard.sources import PacketSource
from src.realtime.predict import OccupancyModel
from src.realtime.stream import CsiStream, Window

log = logging.getLogger(__name__)

RESTART_GAP_S = 2.0              # a larger time-stamp jump restarts the stream (recordings have gaps < 0.5 s)
EXPECTED_COUNT_CLASSES = [0, 1, 2]
STOP_TIMEOUT_S = 5.0

Message = dict[str, Any]


class Engine:
    """Turns one packet source into window messages, using one model.

    model:   should count-follow-presence (the dashboard loads it with follows_presence=True).
    publish: called from the engine thread with every message.
    clock:   wall clock in seconds (time.time), used for the message time stamp.
    """

    def __init__(self, model: OccupancyModel, source: PacketSource,
                 publish: Callable[[Message], None], clock: Callable[[], float] = time.time) -> None:
        if model.count_classes != EXPECTED_COUNT_CLASSES:
            raise ValueError(f"count model classes must be {EXPECTED_COUNT_CLASSES}, got {model.count_classes}")
        self.model = model
        self.source = source
        self._publish = publish
        self._clock = clock
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.last_message: Message | None = None     # latest window message (for /api/state)

    # ---- thread control ----

    def start(self) -> None:
        """Run in a background thread (once)."""
        if self._thread is not None:
            raise RuntimeError("engine already started")
        self._thread = threading.Thread(target=self._run_logged, name="csi-engine", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Ask the thread to stop and wait for it (a replay sleep or serial poll ends within ~0.2 s)."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=STOP_TIMEOUT_S)
            if self._thread.is_alive():
                log.warning("engine thread did not stop within %.0f s", STOP_TIMEOUT_S)

    def _run_logged(self) -> None:
        try:
            self.run()
        except Exception:                                    # keep the server up; the page shows no new windows
            log.exception("engine stopped by an error")

    # ---- processing ----

    def run(self) -> None:
        """Process the source until it ends or stop() is called (blocking; tests call it directly)."""
        stream = CsiStream()
        last_ts: int | None = None
        for packet in self.source.packets(self._stop):
            if packet is None:                               # STREAM_BREAK
                self._handle(stream.flush())
                last_ts = None
                continue
            if last_ts is not None:
                gap_s = ((packet.timestamp_us - last_ts) % TIMESTAMP_WRAP) / 1e6
                if gap_s > RESTART_GAP_S:
                    log.info("time stamp jumped %.1f s (ESP32 reset or outage): new stream", gap_s)
                    self._handle(stream.flush())
            last_ts = packet.timestamp_us
            self._handle(stream.push(packet))
        self._handle(stream.flush())

    def _handle(self, windows: list[Window]) -> None:
        for window in windows:
            try:
                prediction = self.model.predict(self.model.features_of(window.samples))
            except ValueError as exc:                        # e.g. NaN features: skip this window only
                log.warning("window skipped: %s", exc)
                continue
            message: Message = {
                "type": "window",
                "ts": int(round(self._clock() * 1000)),
                "p_occupied": prediction.p_occupied,
                "occupied": prediction.occupied,
                "count": prediction.count,
                "count_proba": list(prediction.count_proba),
            }
            self.last_message = message
            self._publish(message)
