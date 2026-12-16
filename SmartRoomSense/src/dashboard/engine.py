"""Live engine: packets from a source -> 5 s windows -> model -> one message per window.

Runs in its own thread. Each prediction is handed to ``publish`` (the dashboard's broadcaster) as a
JSON-ready dict:

    {"type": "window", "ts": <ms since epoch>, "p_occupied": float, "occupied": bool,
     "count": 0|1|2, "count_proba": [p0, p1, p2] (raw random forest),
     "count_probs": [P0, P1, P2] (under count-follows-presence, see history.count_probabilities),
     "stats": {"same_count_s", "changes", "peak", "span_s"} (see history.py)}

A new stream (with the 5 s warm-up, like the start of a recording) is started when the source says
so (STREAM_BREAK) and when the firmware time stamp jumps by more than RESTART_GAP_S: that happens
when the ESP32 resets (its counter restarts from 0) or after a long outage. In the jump case a
window finished by closing the old stream is dropped, because it describes the room before the gap.

Each new stream gets a new ``stream_generation`` number. Window times (start_s / end_s) count from
the start of their stream, so a time is only meaningful together with its generation; calibration
uses this to notice a restart in the middle of a step.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from typing import Any

from src.collect.common import TIMESTAMP_WRAP
from src.dashboard.history import CountHistory, count_probabilities
from src.dashboard.sources import PacketSource
from src.realtime.predict import OccupancyModel
from src.realtime.stream import CsiStream, Window

log = logging.getLogger(__name__)

RESTART_GAP_S = 2.0              # a larger time-stamp jump restarts the stream (recordings have gaps < 0.5 s)
EXPECTED_COUNT_CLASSES = [0, 1, 2]
STOP_TIMEOUT_S = 5.0

Message = dict[str, Any]
WindowObserver = Callable[[Window, int], None]      # (window, stream generation), called in the engine thread


class Engine:
    """Turns one packet source into window messages, using one model.

    model:     should count-follow-presence (the dashboard loads it with follows_presence=True).
    publish:   called from the engine thread with every message.
    clock:     wall clock in seconds (time.time), used for the message time stamp.
    monotonic: clock for the activity counters below (time.monotonic).
    on_window: optional observer that gets every window with its stream generation, before the
               prediction (calibration records clips with it). Its errors are logged, not raised.

    Activity, read by the health tracker from another thread (each is written by the engine
    thread only; single reads/writes of these attributes are atomic in CPython):
        packets_received, last_packet_at, last_window_at (monotonic s, None until the first one),
        ended (the source finished, e.g. a replay without --loop), error (text if run() failed),
        stream_position ((generation, stream time of the latest packet), None between streams;
        one tuple, so both parts are always read together).
    """

    def __init__(self, model: OccupancyModel, source: PacketSource,
                 publish: Callable[[Message], None], clock: Callable[[], float] = time.time,
                 monotonic: Callable[[], float] = time.monotonic,
                 on_window: WindowObserver | None = None) -> None:
        self.check_model(model)
        self.model = model
        self.source = source
        self._publish = publish
        self._clock = clock
        self._monotonic = monotonic
        self._on_window = on_window
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.last_message: Message | None = None     # latest window message (for /api/state)
        self.history = CountHistory()                # last 10 minutes of results (count statistics)
        self.packets_received = 0
        self.last_packet_at: float | None = None
        self.last_window_at: float | None = None
        self.ended = False
        self.error: str | None = None
        self.stream_generation = 0
        self.stream_position: tuple[int, float] | None = None

    @staticmethod
    def check_model(model: OccupancyModel) -> None:
        """Raise ValueError unless the engine can run ``model`` (messages assume count classes 0, 1, 2)."""
        if model.count_classes != EXPECTED_COUNT_CLASSES:
            raise ValueError(f"count model classes must be {EXPECTED_COUNT_CLASSES}, got {model.count_classes}")

    def set_model(self, model: OccupancyModel) -> None:
        """Use ``model`` from the next window on (callable from any thread: one attribute write, and
        each window reads the attribute once, so a window never mixes two models)."""
        self.check_model(model)
        self.model = model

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
        except Exception as exc:                             # keep the server up; the health card shows the failure
            log.exception("engine stopped by an error")
            self.error = f"{type(exc).__name__}: {exc}"

    # ---- processing ----

    def run(self) -> None:
        """Process the source until it ends or stop() is called (blocking; tests call it directly)."""
        stream = CsiStream()
        last_ts: int | None = None
        for packet in self.source.packets(self._stop):
            if packet is None:                               # STREAM_BREAK
                self._handle(stream.flush())                 # still part of the old stream
                self._new_stream()
                last_ts = None
                continue
            if last_ts is not None:
                gap_s = ((packet.timestamp_us - last_ts) % TIMESTAMP_WRAP) / 1e6
                if gap_s > RESTART_GAP_S:
                    # A window completed by this flush holds data from before the gap; publishing it
                    # now would show an old result as the current one, so it is dropped.
                    stale = stream.flush()
                    self._new_stream()
                    log.info("time stamp jumped %.1f s (ESP32 reset or outage): new stream%s", gap_s,
                             f", {len(stale)} old window(s) dropped" if stale else "")
            last_ts = packet.timestamp_us
            self.packets_received += 1
            self.last_packet_at = self._monotonic()
            windows = stream.push(packet)
            self.stream_position = (self.stream_generation, stream.time_s)
            self._handle(windows)
        self._handle(stream.flush())
        self._new_stream()
        if not self._stop.is_set():                          # the source ran out (not a shutdown)
            self.ended = True

    def _new_stream(self) -> None:
        """The stream was flushed: later window times count from a new start, under a new generation."""
        self.stream_position = None
        self.stream_generation += 1

    def _handle(self, windows: list[Window]) -> None:
        """Give each window to the observer, then predict and publish it."""
        for window in windows:
            if self._on_window is not None:
                try:
                    self._on_window(window, self.stream_generation)
                except Exception:                            # recording must never stop the live view
                    log.exception("window observer failed")
            model = self.model                               # one read: a swap mid-window cannot mix models
            try:
                prediction = model.predict(model.features_of(window.samples))
            except ValueError as exc:                        # e.g. NaN features: skip this window only
                log.warning("window skipped: %s", exc)
                continue
            ts_ms = int(round(self._clock() * 1000))
            message: Message = {
                "type": "window",
                "ts": ts_ms,
                "p_occupied": prediction.p_occupied,
                "occupied": prediction.occupied,
                "count": prediction.count,
                "count_proba": list(prediction.count_proba),
                "count_probs": count_probabilities(prediction.p_occupied, prediction.count_proba),
                "stats": self.history.add(ts_ms, prediction.count, prediction.p_occupied),
            }
            self.last_message = message
            self.last_window_at = self._monotonic()
            self._publish(message)
