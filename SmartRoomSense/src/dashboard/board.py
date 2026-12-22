"""Board mode: the ESP32-S3 makes the decisions; its MQTT messages feed the dashboard.

The board (firmware/smartroom_node, node_mqtt.c) publishes under one topic prefix
(default ``smartroom/roomA``):

    state   one per window (~2.5 s): {"seq", "presence", "p_occupied", "p_smooth", "count",
            "count_raw", "count_proba": [p0, p1, p2], "state": "OFF"|"ON"|"FAULT",
            "device": "ON"|"OFF", "sensor": "ok"|"no_stream"|"model_failed", "model_id",
            "uptime_s", "off_in_s", "off_hold_s"}. In FAULT the six model values are null.
            off_in_s: seconds left on the board's empty (OFF) timer while ON, else null;
            off_hold_s: the board's hold. Firmware before the countdown sends neither (both None here).
    status  "online" / "offline" (retained; "offline" is the board's last will, published by the
            broker ~15 s after the board falls silent).
    health  every 30 s: board resources and running totals (uptime_s, csi_router, rssi, heap, ...).

The bridge turns these into dashboard messages (handed to ``publish``):

    window  the same shape as engine.py, for each new state message that has model values, so the
            presence, count and timeline cards work unchanged. "count" is the board's per-window
            count (count_raw); "occupied" is count_raw > 0, exact because the board's count follows
            presence. "ts" is the PC's receive time. Board mode adds "count_vote" (the board's
            majority-vote count, the one the count card shows) and "vote_stats" (the "stats" of the
            voted counts); "stats" and the timeline stay per window.
    device  {"type": "device", "ts", "broker_connected", "online", "state", "device_on",
             "presence", "p_smooth", "count" (majority vote), "off_in_s", "off_hold_s", "sensor", "model_id",
             "expected_model_id", "model_match", "seq", "uptime_s", "state_ts", "lost_messages",
             "duplicates", "reboots", "bad_messages", "pps", "health"} after every board message
             and connection change.

BoardHealthTracker gives the health card one message per tick, in the shape of
health.HealthTracker plus "detail" (why the state is not "ok") and "source": "board".

Message bookkeeping, from seq and uptime_s (both reset when the board restarts):
    same seq and uptime as before  a re-send after a reconnect: no new window
    seq and uptime both higher     normal; skipped seq numbers count as lost messages
    anything else                  the board restarted (seq or its clock went back)

Threads: paho's network thread calls the handlers; the server reads last_message, history,
device_snapshot() and the tracker from its own thread. Shared fields are guarded by one lock.
"""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import paho.mqtt.client as mqtt

from src.dashboard.history import HISTORY_S, CountHistory, count_probabilities

log = logging.getLogger(__name__)

DEFAULT_PREFIX = "smartroom/roomA"
DEFAULT_PORT = 1883
WINDOW_PERIOD_S = 2.5            # the board's window hop
LOST_AFTER_S = 3 * WINDOW_PERIOD_S   # no state for 3 windows: the board is not reaching us
EXPECTED_PPS = 100.0             # the board pings its router at 100 Hz (NODE_PING_RATE_HZ)
LOW_RATE_FRACTION = 0.8          # as health.py
HISTORY_LEN = 40                 # as health.py: sparkline of the last 40 ticks
MIN_RATE_SPAN_S = 1.0            # board health messages closer than this give no rate
KEEPALIVE_S = 30                 # dashboard <-> broker keep-alive
RECONNECT_MAX_S = 5              # retry the broker at least this often
PROBA_SUM_TOL = 1e-3             # count_proba is sent with 4 decimals; its sum may miss 1 by ~1.5e-4

STATES = ("OFF", "ON", "FAULT")
SENSORS = ("ok", "no_stream", "model_failed")
COUNT_CLASSES = (0, 1, 2)
VALUE_KEYS = ("presence", "p_occupied", "p_smooth", "count", "count_raw", "count_proba")

Message = dict[str, Any]
RecordObserver = Callable[[str, float, str, str | None], None]
"""(kind "state"|"status"|"health", PC receive time in s, payload text, problem or None if valid)."""


class PayloadError(ValueError):
    """A board message that does not follow the firmware's format; it is skipped."""


# ----------------------------------------------------------------------------- payload checks

def _reject_constant(name: str) -> None:
    """json.loads hook: NaN / Infinity are not JSON and the board never sends them."""
    raise PayloadError(f"{name} is not allowed")


def _load_object(payload: bytes) -> dict[str, Any]:
    """Payload bytes -> JSON object, or PayloadError."""
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise PayloadError("not UTF-8 text") from exc
    try:
        obj = json.loads(text, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise PayloadError(f"not JSON ({exc.msg})") from exc
    if not isinstance(obj, dict):
        raise PayloadError("not a JSON object")
    return obj


def _field(obj: dict[str, Any], key: str) -> Any:
    """The value of a required key."""
    if key not in obj:
        raise PayloadError(f"missing {key!r}")
    return obj[key]


def _int(obj: dict[str, Any], key: str, lo: int, hi: int | None = None) -> int:
    """A required integer in [lo, hi] (JSON true/false are not integers here)."""
    value = _field(obj, key)
    if type(value) is not int:
        raise PayloadError(f"{key!r} must be an integer, got {value!r}")
    if value < lo or (hi is not None and value > hi):
        raise PayloadError(f"{key!r} out of range: {value}")
    return value


def _number(value: Any, name: str, lo: float, hi: float | None = None) -> float:
    """A finite number in [lo, hi] (int or float, not bool)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise PayloadError(f"{name!r} must be a finite number, got {value!r}")
    if value < lo or (hi is not None and value > hi):
        raise PayloadError(f"{name!r} out of range: {value}")
    return float(value)


def _choice(obj: dict[str, Any], key: str, allowed: tuple[str, ...]) -> str:
    """A required string out of ``allowed``."""
    value = _field(obj, key)
    if value not in allowed:
        raise PayloadError(f"{key!r} must be one of {list(allowed)}, got {value!r}")
    return value


@dataclass(frozen=True)
class BoardState:
    """One checked state message. The model values are None in FAULT."""

    seq: int
    state: str
    device_on: bool
    sensor: str
    model_id: str
    uptime_s: float
    presence: bool | None = None
    p_occupied: float | None = None
    p_smooth: float | None = None
    count: int | None = None              # majority vote (display)
    count_raw: int | None = None          # this window's count
    count_proba: tuple[float, float, float] | None = None
    off_in_s: float | None = None         # seconds left before OFF while the empty timer runs (ON only)
    off_hold_s: float | None = None       # the board's hold; None = firmware without the countdown

    @property
    def has_values(self) -> bool:
        """True unless FAULT (then the board sends no model values)."""
        return self.p_occupied is not None


def _off_timer(obj: dict[str, Any], state: str) -> tuple[float | None, float | None]:
    """(off_in_s, off_hold_s) of a state message; (None, None) from firmware without the countdown.

    The two keys come together. off_in_s is null unless the state is ON with the empty timer
    running, and then lies in [0, off_hold_s].
    """
    has_left, has_hold = "off_in_s" in obj, "off_hold_s" in obj
    if not has_left and not has_hold:
        return None, None
    if has_left != has_hold:
        raise PayloadError("'off_in_s' and 'off_hold_s' must be sent together")
    hold = _number(obj["off_hold_s"], "off_hold_s", 0.0)
    left = obj["off_in_s"]
    if left is None:
        return None, hold
    if state != "ON":
        raise PayloadError(f"'off_in_s' must be null in {state}")
    return _number(left, "off_in_s", 0.0, hold), hold


def parse_state(payload: bytes) -> BoardState:
    """Check a state message against the firmware format; raises PayloadError if it does not fit."""
    obj = _load_object(payload)
    seq = _int(obj, "seq", 0)
    state = _choice(obj, "state", STATES)
    device_on = _choice(obj, "device", ("ON", "OFF")) == "ON"
    sensor = _choice(obj, "sensor", SENSORS)
    model_id = _field(obj, "model_id")
    if not isinstance(model_id, str) or not model_id:
        raise PayloadError(f"'model_id' must be a non-empty string, got {model_id!r}")
    uptime_s = _number(_field(obj, "uptime_s"), "uptime_s", 0.0)
    off_in_s, off_hold_s = _off_timer(obj, state)
    common = dict(seq=seq, state=state, device_on=device_on, sensor=sensor, model_id=model_id,
                  uptime_s=uptime_s, off_in_s=off_in_s, off_hold_s=off_hold_s)

    if state == "FAULT":
        for key in VALUE_KEYS:
            if _field(obj, key) is not None:
                raise PayloadError(f"{key!r} must be null in FAULT")
        return BoardState(**common)

    presence = _field(obj, "presence")
    if not isinstance(presence, bool):
        raise PayloadError(f"'presence' must be true/false, got {presence!r}")
    if presence != (state == "ON"):
        raise PayloadError(f"'presence' {presence} disagrees with state {state}")
    p_occupied = _number(_field(obj, "p_occupied"), "p_occupied", 0.0, 1.0)
    p_smooth = _number(_field(obj, "p_smooth"), "p_smooth", 0.0, 1.0)
    count = _int(obj, "count", COUNT_CLASSES[0], COUNT_CLASSES[-1])
    count_raw = _int(obj, "count_raw", COUNT_CLASSES[0], COUNT_CLASSES[-1])
    proba = _field(obj, "count_proba")
    if not isinstance(proba, list) or len(proba) != len(COUNT_CLASSES):
        raise PayloadError(f"'count_proba' must be a list of {len(COUNT_CLASSES)} numbers, got {proba!r}")
    values = tuple(_number(p, "count_proba", 0.0, 1.0) for p in proba)
    if abs(sum(values) - 1.0) > PROBA_SUM_TOL:
        raise PayloadError(f"'count_proba' must sum to 1, got {sum(values):.4f}")
    return BoardState(**common, presence=presence, p_occupied=p_occupied, p_smooth=p_smooth,
                      count=count, count_raw=count_raw,
                      count_proba=(values[0], values[1], values[2]))


def parse_status(payload: bytes) -> bool:
    """"online" -> True, "offline" -> False; anything else raises PayloadError."""
    try:
        text = payload.decode("utf-8").strip()
    except UnicodeDecodeError as exc:
        raise PayloadError("not UTF-8 text") from exc
    if text not in ("online", "offline"):
        raise PayloadError(f"status must be 'online' or 'offline', got {text!r}")
    return text == "online"


def parse_health(payload: bytes) -> dict[str, Any]:
    """Check the fields the dashboard uses (uptime_s, csi_router, rssi); the rest is kept as sent."""
    obj = _load_object(payload)
    _number(_field(obj, "uptime_s"), "uptime_s", 0.0)
    _int(obj, "csi_router", 0)
    _int(obj, "rssi", -128, 0)
    return obj


# ----------------------------------------------------------------------------- bridge

def _age(now: float, at: float | None) -> float | None:
    """Seconds since ``at`` (rounded), or None if it never happened."""
    return None if at is None else round(max(0.0, now - at), 2)


class BoardBridge:
    """Subscribes to one board's topics and publishes dashboard messages.

    Offers what the server reads from the live engine: ``last_message`` (latest window message),
    ``history`` (CountHistory), ``start()`` / ``stop()``, ``error`` and ``describe()``.

    host, port:        the MQTT broker (Mosquitto on this PC: 127.0.0.1).
    publish:           gets every window and device message (from paho's thread).
    expected_model_id: id of the model the board should run (export_model's id of the PC model
                       folder); None skips the check.
    on_record:         optional observer of every board message, valid or not (the session log);
                       its errors are logged, not raised.
    """

    def __init__(self, host: str, port: int = DEFAULT_PORT, *, publish: Callable[[Message], None],
                 topic_prefix: str = DEFAULT_PREFIX, expected_model_id: str | None = None,
                 on_record: RecordObserver | None = None, clock: Callable[[], float] = time.time,
                 monotonic: Callable[[], float] = time.monotonic) -> None:
        if not host:
            raise ValueError("MQTT host must not be empty")
        if not 1 <= port <= 65535:
            raise ValueError(f"MQTT port must be 1..65535, got {port}")
        if not topic_prefix or topic_prefix.endswith("/") or any(c in topic_prefix for c in "#+"):
            raise ValueError(f"topic prefix must be a plain topic without wildcards or a trailing '/', "
                             f"got {topic_prefix!r}")
        self.host = host
        self.port = port
        self.topic_prefix = topic_prefix
        self.expected_model_id = expected_model_id
        self._publish = publish
        self._on_record = on_record
        self._clock = clock
        self._monotonic = monotonic
        self._client: mqtt.Client | None = None

        self.history = CountHistory()                  # per-window counts (timeline, /api/history)
        self._vote_history = CountHistory()            # the board's voted counts (count card statistics)
        self.last_message: Message | None = None      # latest window message (for /api/state)
        self.error: str | None = None                 # set if the bridge itself fails
        self.ended = False                            # a live board never "ends"

        self._lock = threading.Lock()
        self._broker_connected = False
        self._online: bool | None = None              # None until a status message arrives
        self._last_state: BoardState | None = None
        self._last_state_at: float | None = None      # monotonic s
        self._last_state_ts: int | None = None        # wall ms (for the page)
        self._last_values_at: float | None = None
        self._last_message_at: float | None = None
        self._health: dict[str, Any] | None = None
        self._pps: float | None = None
        self._device_log: deque[dict[str, Any]] = deque()   # {"ts", "state", "device_on"}, last HISTORY_S
        self._lost = 0
        self._duplicates = 0
        self._reboots = 0
        self._bad = 0

    # ---- connection ----

    def describe(self) -> str:
        """Source text for the page header."""
        return f"ESP32-S3 board via MQTT {self.host}:{self.port} ({self.topic_prefix}/#)"

    def start(self) -> None:
        """Connect in the background and keep reconnecting; never blocks on a broker that is down."""
        if self._client is not None:
            raise RuntimeError("board bridge already started")
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2,
                             client_id=f"smartroom-dashboard-{id(self):x}")
        client.on_connect = self._on_connect
        client.on_disconnect = self._on_disconnect
        client.on_message = self._on_message
        client.reconnect_delay_set(min_delay=1, max_delay=RECONNECT_MAX_S)
        client.connect_async(self.host, self.port, keepalive=KEEPALIVE_S)
        client.loop_start()
        self._client = client
        log.info("board bridge: connecting to %s:%d", self.host, self.port)

    def stop(self) -> None:
        """Disconnect and stop paho's thread."""
        client, self._client = self._client, None
        if client is not None:
            client.disconnect()
            client.loop_stop()

    def _on_connect(self, client: mqtt.Client, userdata: Any, flags: Any, reason_code: Any,
                    properties: Any) -> None:
        """Subscribe on every (re)connect: a new session has no subscriptions."""
        if reason_code.is_failure:
            log.warning("board bridge: broker refused the connection: %s", reason_code)
            return
        client.subscribe(f"{self.topic_prefix}/#", qos=1)
        with self._lock:
            self._broker_connected = True
        log.info("board bridge: connected to %s:%d, subscribed to %s/#", self.host, self.port,
                 self.topic_prefix)
        self._publish_device()

    def _on_disconnect(self, client: mqtt.Client, userdata: Any, flags: Any, reason_code: Any,
                       properties: Any) -> None:
        """paho retries by itself; just record it."""
        with self._lock:
            was = self._broker_connected
            self._broker_connected = False
        if was:
            log.warning("board bridge: lost the broker (%s); retrying", reason_code)
        self._publish_device()

    def _on_message(self, client: mqtt.Client, userdata: Any, msg: mqtt.MQTTMessage) -> None:
        """paho callback: never let an error stop paho's thread."""
        try:
            self.handle(msg.topic, msg.payload)
        except Exception:
            log.exception("board bridge: message on %s not handled", msg.topic)

    # ---- messages ----

    def handle(self, topic: str, payload: bytes) -> None:
        """Process one board message (called by paho; tests call it directly)."""
        prefix = self.topic_prefix + "/"
        kind = topic[len(prefix):] if topic.startswith(prefix) else ""
        parsers: dict[str, Callable[[bytes], Any]] = {
            "state": parse_state, "status": parse_status, "health": parse_health}
        if kind not in parsers:
            log.debug("board bridge: ignored topic %s", topic)
            return
        now_wall, now_mono = self._clock(), self._monotonic()
        try:
            parsed = parsers[kind](payload)
        except PayloadError as exc:
            with self._lock:
                self._bad += 1
            log.warning("board bridge: bad %s message skipped: %s", kind, exc)
            self._record(kind, now_wall, payload, str(exc))
            return
        self._record(kind, now_wall, payload, None)
        if kind == "state":
            self._handle_state(parsed, now_wall, now_mono)
        elif kind == "status":
            self._handle_status(parsed, now_mono)
        else:
            self._handle_health(parsed, now_mono)

    def _record(self, kind: str, now_wall: float, payload: bytes, problem: str | None) -> None:
        """Pass the raw message to the observer (the session log)."""
        if self._on_record is None:
            return
        try:
            self._on_record(kind, now_wall, payload.decode("utf-8", errors="replace"), problem)
        except Exception:
            log.exception("board bridge: record observer failed")

    def _handle_state(self, s: BoardState, now_wall: float, now_mono: float) -> None:
        """Bookkeeping (lost / re-sent / restart), then a window message if new and not FAULT."""
        with self._lock:
            prev = self._last_state
            new = True
            if prev is None:
                pass
            elif s.seq == prev.seq and s.uptime_s == prev.uptime_s:
                self._duplicates += 1                  # the board re-sends its latest state on reconnect
                new = False
            elif s.seq > prev.seq and s.uptime_s >= prev.uptime_s:
                self._lost += s.seq - prev.seq - 1
            else:
                self._reboots += 1
                log.warning("board bridge: board restarted (seq %d -> %d, uptime %.1f -> %.1f s)",
                            prev.seq, s.seq, prev.uptime_s, s.uptime_s)
            if prev is not None and prev.state != s.state:
                log.info("board bridge: state %s -> %s", prev.state, s.state)
            ts_ms = int(round(now_wall * 1000))
            self._last_state = s
            self._last_state_at = now_mono
            self._last_state_ts = ts_ms
            self._last_message_at = now_mono
            if new and s.has_values:
                self._last_values_at = now_mono
            if new:                                    # FAULT too: the device is ON then
                self._device_log.append({"ts": ts_ms, "state": s.state, "device_on": s.device_on})
                while self._device_log and self._device_log[0]["ts"] < ts_ms - HISTORY_S * 1000:
                    self._device_log.popleft()

        if new and s.has_values:
            assert (s.p_occupied is not None and s.count_raw is not None and s.count_proba is not None
                    and s.count is not None)
            window: Message = {
                "type": "window",
                "ts": ts_ms,
                "p_occupied": s.p_occupied,
                "occupied": s.count_raw > 0,
                "count": s.count_raw,
                "count_proba": list(s.count_proba),
                "count_probs": count_probabilities(s.p_occupied, s.count_proba),
                "stats": self.history.add(ts_ms, s.count_raw, s.p_occupied),
                "count_vote": s.count,
                "vote_stats": self._vote_history.add(ts_ms, s.count, s.p_occupied),
            }
            self.last_message = window
            self._publish(window)
        self._publish_device()

    def _handle_status(self, online: bool, now_mono: float) -> None:
        """online / offline (the last will)."""
        with self._lock:
            changed = self._online != online
            self._online = online
            self._last_message_at = now_mono
        if changed:
            if online:
                log.info("board bridge: board online")
            else:
                log.warning("board bridge: board offline (last will: no power or no Wi-Fi)")
        self._publish_device()

    def _handle_health(self, health: dict[str, Any], now_mono: float) -> None:
        """Keep the latest health; CSI packets/s from the change of csi_router over board uptime."""
        with self._lock:
            prev = self._health
            if prev is not None:
                span = float(health["uptime_s"]) - float(prev["uptime_s"])
                packets = health["csi_router"] - prev["csi_router"]
                if span < 0 or packets < 0:
                    self._pps = None                   # board restarted: no rate until the next one
                elif span >= MIN_RATE_SPAN_S:
                    self._pps = packets / span
            self._health = health
            self._last_message_at = now_mono
        self._publish_device()

    # ---- views ----

    def device_entries(self) -> list[dict[str, Any]]:
        """Device state of each new state message of the last HISTORY_S s (PC time), oldest first:
        [{"ts", "state", "device_on"}] (the timeline's ON strip; FAULT included)."""
        with self._lock:
            return [dict(e) for e in self._device_log]

    def device_snapshot(self) -> Message:
        """The device message for the current state (also served by /api/state)."""
        with self._lock:
            s = self._last_state
            model_id = s.model_id if s is not None else None
            match = (None if self.expected_model_id is None or model_id is None
                     else model_id == self.expected_model_id)
            return {
                "type": "device",
                "ts": int(round(self._clock() * 1000)),
                "broker_connected": self._broker_connected,
                "online": self._online,
                "state": s.state if s else None,
                "device_on": s.device_on if s else None,
                "presence": s.presence if s else None,
                "p_smooth": s.p_smooth if s else None,
                "count": s.count if s else None,
                "off_in_s": s.off_in_s if s else None,
                "off_hold_s": s.off_hold_s if s else None,
                "sensor": s.sensor if s else None,
                "model_id": model_id,
                "expected_model_id": self.expected_model_id,
                "model_match": match,
                "seq": s.seq if s else None,
                "uptime_s": s.uptime_s if s else None,
                "state_ts": self._last_state_ts,
                "lost_messages": self._lost,
                "duplicates": self._duplicates,
                "reboots": self._reboots,
                "bad_messages": self._bad,
                "pps": None if self._pps is None else round(self._pps, 1),
                "health": dict(self._health) if self._health is not None else None,
            }

    def _publish_device(self) -> None:
        self._publish(self.device_snapshot())

    def health_view(self, now: float) -> tuple[str, str | None, float | None, float | None, float | None]:
        """(state, detail, pps or None, age of the latest board message, age of the latest window).

        state: "failed" (bridge error), "lost" (broker down, board offline, silent, or in FAULT),
        "waiting" (no state yet) or "ok". detail says why when it is not "ok".
        """
        with self._lock:
            s = self._last_state
            state_age = _age(now, self._last_state_at)
            if self.error is not None:
                state, detail = "failed", self.error
            elif not self._broker_connected:
                state, detail = "lost", f"MQTT broker {self.host}:{self.port} not reachable"
            elif self._online is False:
                state, detail = "lost", "board offline (last will): no power or no Wi-Fi"
            elif s is None or state_age is None:
                state, detail = "waiting", "waiting for the board's first state message"
            elif state_age > LOST_AFTER_S:
                state, detail = "lost", f"no state message from the board for {state_age:.0f} s"
            elif s.state == "FAULT":
                state = "lost"
                detail = ("board model self-test failed: FAULT, device kept ON" if s.sensor == "model_failed"
                          else "board has no CSI stream: FAULT, device kept ON")
            else:
                state, detail = "ok", None
            return (state, detail, self._pps, _age(now, self._last_message_at),
                    _age(now, self._last_values_at))


class BoardHealthTracker:
    """Health card messages for board mode, with the interface of health.HealthTracker.

    pps is the board's CSI packet rate from its 30 s health counters (0 until known or when not
    "ok"); packet_age_s is the age of the latest board message of any kind.
    """

    def __init__(self, bridge: BoardBridge, monotonic: Callable[[], float] = time.monotonic) -> None:
        self._bridge = bridge
        self._now = monotonic
        self.history: deque[float] = deque(maxlen=HISTORY_LEN)
        self.latest: Message | None = None

    def tick(self) -> Message:
        """The health message for now."""
        state, detail, pps, message_age, window_age = self._bridge.health_view(self._now())
        shown = round(pps, 1) if (state == "ok" and pps is not None) else 0.0
        low_rate = state == "ok" and pps is not None and pps < LOW_RATE_FRACTION * EXPECTED_PPS
        self.history.append(shown)
        self.latest = {
            "type": "health",
            "source": "board",
            "state": state,
            "detail": detail,
            "pps": shown,
            "pps_known": pps is not None,
            "expected_pps": EXPECTED_PPS,
            "low_rate": low_rate,
            "packet_age_s": message_age,
            "window_age_s": window_age,
            "error": self._bridge.error,
        }
        return self.latest

    def snapshot(self) -> Message | None:
        """Latest message plus the rate history; None before the first tick."""
        if self.latest is None:
            return None
        return {**self.latest, "pps_history": list(self.history)}
