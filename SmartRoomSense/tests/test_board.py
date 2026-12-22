"""Tests for src/dashboard/board.py: payload checks, bridge bookkeeping, health, and a live broker run."""

from __future__ import annotations

import json
import socket
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest

from src.dashboard.board import (
    LOST_AFTER_S,
    BoardBridge,
    BoardHealthTracker,
    PayloadError,
    parse_health,
    parse_state,
    parse_status,
)
from src.dashboard.history import count_probabilities

PREFIX = "smartroom/roomA"
MODEL_ID = "roomA-0056b626"

# A real message from the board (Stage 5 step 1).
REAL_STATE = (b'{"seq":5,"presence":false,"p_occupied":0.2929,"p_smooth":0.2414,"count":0,"count_raw":0,'
              b'"count_proba":[0.5256,0.2487,0.2257],"state":"OFF","device":"OFF","sensor":"ok",'
              b'"model_id":"roomA-0056b626","uptime_s":32.5}')


def state(seq: int = 1, uptime: float = 10.0, *, st: str = "OFF", p: float = 0.3, count_raw: int = 0,
          count: int = 0, proba: tuple[float, float, float] = (0.6, 0.25, 0.15), device: str | None = None,
          sensor: str = "ok", model_id: str = MODEL_ID, **override: Any) -> bytes:
    """A state payload as the firmware writes it (FAULT: model values null)."""
    msg: dict[str, Any] = {"seq": seq, "state": st, "device": device or ("OFF" if st == "OFF" else "ON"),
                           "sensor": sensor, "model_id": model_id, "uptime_s": uptime}
    if st == "FAULT":
        msg.update(presence=None, p_occupied=None, p_smooth=None, count=None, count_raw=None,
                   count_proba=None)
    else:
        msg.update(presence=st == "ON", p_occupied=p, p_smooth=p, count=count, count_raw=count_raw,
                   count_proba=list(proba))
    msg.update(override)
    return json.dumps(msg).encode()


def health(uptime: float, packets: int, rssi: int = -60) -> bytes:
    """A health payload with the fields the bridge checks plus one extra."""
    return json.dumps({"uptime_s": uptime, "csi_router": packets, "rssi": rssi, "heap_free": 150000}).encode()


class Clock:
    """Settable clock for both the wall and monotonic time."""

    def __init__(self, t: float = 1000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


class FakeClient:
    """Stands in for paho's client in _on_connect."""

    def __init__(self) -> None:
        self.subscribed: list[tuple[str, int]] = []

    def subscribe(self, topic: str, qos: int = 0) -> None:
        self.subscribed.append((topic, qos))


OK = SimpleNamespace(is_failure=False)


def make_bridge(expected: str | None = MODEL_ID, connect: bool = True, **kw: Any
                ) -> tuple[BoardBridge, list[dict[str, Any]], Clock]:
    """Bridge with a message list and a shared fake clock, optionally 'connected' to the broker."""
    sent: list[dict[str, Any]] = []
    clock = Clock()
    bridge = BoardBridge("127.0.0.1", publish=sent.append, expected_model_id=expected, clock=clock,
                         monotonic=clock, **kw)
    if connect:
        bridge._on_connect(FakeClient(), None, None, OK, None)
    return bridge, sent, clock


def windows(sent: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [m for m in sent if m["type"] == "window"]


# ----------------------------------------------------------------------------- payload checks

def test_parse_real_state_message() -> None:
    s = parse_state(REAL_STATE)
    assert (s.seq, s.state, s.device_on, s.sensor, s.model_id, s.uptime_s) == (5, "OFF", False, "ok", MODEL_ID, 32.5)
    assert (s.presence, s.p_occupied, s.p_smooth, s.count, s.count_raw) == (False, 0.2929, 0.2414, 0, 0)
    assert s.count_proba == (0.5256, 0.2487, 0.2257) and s.has_values


def test_parse_fault_state_has_no_values() -> None:
    s = parse_state(state(st="FAULT", sensor="no_stream"))
    assert s.state == "FAULT" and s.device_on and not s.has_values
    assert s.count_proba is None and s.presence is None


@pytest.mark.parametrize("payload, problem", [
    (b"\xff\xfe", "UTF-8"),
    (b"{not json", "not JSON"),
    (b"[1, 2]", "not a JSON object"),
    (state(p=0.3).replace(b"0.3,", b"NaN,", 1), "NaN"),
    (state(seq=1).replace(b'"seq": 1, ', b""), "missing 'seq'"),
    (state(seq=True), "'seq' must be an integer"),        # type: ignore[arg-type]
    (state(seq=-1), "out of range"),
    (state(st="IDLE"), "'state' must be one of"),
    (state(device="MAYBE"), "'device' must be one of"),
    (state(sensor="broken"), "'sensor' must be one of"),
    (state(model_id=""), "'model_id'"),
    (state(uptime=-1.0), "out of range"),
    (state(p=1.5), "out of range"),
    (state(presence=True), "disagrees with state"),
    (state(count_raw=3), "out of range"),
    (state(count=-1), "out of range"),
    (state(count_proba=[0.5, 0.5]), "list of 3"),
    (state(count_proba=[0.5, "x", 0.5]), "finite number"),
    (state(proba=(0.5, 0.3, 0.3)), "sum to 1"),
    (state(st="FAULT", p_smooth=0.2), "must be null in FAULT"),
])
def test_parse_state_rejects(payload: bytes, problem: str) -> None:
    with pytest.raises(PayloadError, match=problem):
        parse_state(payload)


def test_parse_state_accepts_rounding_in_proba_sum() -> None:
    assert parse_state(state(proba=(0.3334, 0.3334, 0.3334))).count_proba == (0.3334, 0.3334, 0.3334)


def test_parse_off_timer() -> None:
    """Countdown fields of newer firmware; older messages (REAL_STATE) have neither."""
    old = parse_state(REAL_STATE)
    assert (old.off_in_s, old.off_hold_s) == (None, None)
    running = parse_state(state(st="ON", p=0.2, off_in_s=47.5, off_hold_s=90.0))
    assert (running.off_in_s, running.off_hold_s) == (47.5, 90.0)
    idle = parse_state(state(st="ON", p=0.9, off_in_s=None, off_hold_s=90.0))
    assert (idle.off_in_s, idle.off_hold_s) == (None, 90.0)
    fault = parse_state(state(st="FAULT", sensor="no_stream", off_in_s=None, off_hold_s=90.0))
    assert (fault.off_in_s, fault.off_hold_s) == (None, 90.0)


@pytest.mark.parametrize("payload, problem", [
    (state(st="ON", off_in_s=10.0), "sent together"),
    (state(st="ON", off_hold_s=90.0), "sent together"),
    (state(st="OFF", off_in_s=10.0, off_hold_s=90.0), "must be null in OFF"),
    (state(st="FAULT", off_in_s=10.0, off_hold_s=90.0), "must be null in FAULT"),
    (state(st="ON", off_in_s=95.0, off_hold_s=90.0), "out of range"),
    (state(st="ON", off_in_s=-1.0, off_hold_s=90.0), "out of range"),
    (state(st="ON", off_in_s=None, off_hold_s="90"), "finite number"),
])
def test_parse_off_timer_rejects(payload: bytes, problem: str) -> None:
    with pytest.raises(PayloadError, match=problem):
        parse_state(payload)


def test_off_timer_reaches_device_message() -> None:
    bridge, sent, _ = make_bridge()
    bridge.handle(f"{PREFIX}/state", state(seq=1, st="ON", p=0.2, off_in_s=60.0, off_hold_s=90.0))
    assert (sent[-1]["off_in_s"], sent[-1]["off_hold_s"]) == (60.0, 90.0)
    bridge.handle(f"{PREFIX}/state", REAL_STATE)                   # older firmware: no countdown
    assert (sent[-1]["off_in_s"], sent[-1]["off_hold_s"]) == (None, None)


def test_window_carries_voted_count_and_its_stats() -> None:
    """The count card's vote (count_vote + vote_stats) runs beside the per-window count (count + stats)."""
    bridge, sent, clock = make_bridge()
    plan = [(0, 0), (1, 0), (1, 0), (1, 1)]                         # (count_raw, count) per window
    for i, (raw, vote) in enumerate(plan, start=1):
        clock.t += 2.5
        bridge.handle(f"{PREFIX}/state", state(seq=i, uptime=10.0 + 2.5 * i, p=0.7 if raw else 0.2,
                                               count_raw=raw, count=vote))
    last = windows(sent)[-1]
    assert (last["count"], last["count_vote"]) == (1, 1)
    # per window: 0,1,1,1 -> one change, run of 1 since the 2nd window (5 s); vote: 0,0,0,1 -> run 0 s
    assert (last["stats"]["changes"], last["stats"]["same_count_s"]) == (1, 5.0)
    assert (last["vote_stats"]["changes"], last["vote_stats"]["same_count_s"], last["vote_stats"]["peak"]) == (1, 0.0, 1)
    assert [e.count for e in bridge.history.entries()] == [0, 1, 1, 1]   # timeline stays per window


def test_parse_status_and_health() -> None:
    assert parse_status(b"online") is True and parse_status(b"offline") is False
    with pytest.raises(PayloadError):
        parse_status(b"maybe")
    assert parse_health(health(30.0, 3000))["heap_free"] == 150000
    for bad in (b'{"uptime_s": 1, "rssi": -60}', b'{"uptime_s": 1, "csi_router": 5, "rssi": true}',
                b'{"uptime_s": -1, "csi_router": 5, "rssi": -60}'):
        with pytest.raises(PayloadError):
            parse_health(bad)


# ----------------------------------------------------------------------------- bridge

def test_constructor_checks_arguments() -> None:
    for kwargs in ({"host": ""}, {"host": "h", "port": 0}, {"host": "h", "topic_prefix": "a/#"},
                   {"host": "h", "topic_prefix": "a/"}):
        with pytest.raises(ValueError):
            BoardBridge(publish=lambda m: None, **kwargs)                 # type: ignore[arg-type]


def test_connect_subscribes_to_prefix() -> None:
    bridge, sent, _ = make_bridge(connect=False)
    client = FakeClient()
    bridge._on_connect(client, None, None, OK, None)
    assert client.subscribed == [(f"{PREFIX}/#", 1)]
    assert sent[-1]["type"] == "device" and sent[-1]["broker_connected"] is True


def test_refused_connection_is_not_connected() -> None:
    bridge, _, _ = make_bridge(connect=False)
    client = FakeClient()
    bridge._on_connect(client, None, None, SimpleNamespace(is_failure=True), None)
    assert client.subscribed == [] and bridge.device_snapshot()["broker_connected"] is False


def test_state_becomes_window_and_device_messages() -> None:
    bridge, sent, clock = make_bridge()
    sent.clear()
    bridge.handle(f"{PREFIX}/state", state(seq=1, st="ON", p=0.9, count_raw=2, count=1, proba=(0.1, 0.3, 0.6)))
    window, device = sent
    assert window["type"] == "window" and window["ts"] == int(clock.t * 1000)
    assert (window["p_occupied"], window["occupied"], window["count"]) == (0.9, True, 2)
    assert window["count_proba"] == [0.1, 0.3, 0.6]
    assert window["count_probs"] == count_probabilities(0.9, (0.1, 0.3, 0.6))
    assert window["stats"]["peak"] == 2 and bridge.last_message is window
    assert device["type"] == "device"
    assert (device["state"], device["device_on"], device["presence"], device["count"]) == ("ON", True, True, 1)
    assert device["model_match"] is True and device["seq"] == 1 and device["state_ts"] == window["ts"]


def test_empty_window_is_not_occupied() -> None:
    bridge, sent, _ = make_bridge()
    bridge.handle(f"{PREFIX}/state", REAL_STATE)
    (window,) = windows(sent)
    assert window["occupied"] is False and window["count"] == 0


def test_seq_gap_counts_lost_messages() -> None:
    bridge, sent, _ = make_bridge()
    bridge.handle(f"{PREFIX}/state", state(seq=1, uptime=10.0))
    bridge.handle(f"{PREFIX}/state", state(seq=4, uptime=17.5))
    assert len(windows(sent)) == 2
    snap = bridge.device_snapshot()
    assert (snap["lost_messages"], snap["duplicates"], snap["reboots"]) == (2, 0, 0)


def test_resent_state_after_reconnect_is_not_a_new_window() -> None:
    bridge, sent, _ = make_bridge()
    bridge.handle(f"{PREFIX}/state", state(seq=7, uptime=20.0))
    bridge.handle(f"{PREFIX}/state", state(seq=7, uptime=20.0))
    assert len(windows(sent)) == 1 and len(bridge.history.entries()) == 1
    assert bridge.device_snapshot()["duplicates"] == 1


@pytest.mark.parametrize("second", [
    state(seq=1, uptime=8.0),        # seq and clock restarted
    state(seq=2, uptime=12.0),       # short first run: only the seq went back
])
def test_board_restart_is_detected(second: bytes) -> None:
    bridge, sent, _ = make_bridge()
    bridge.handle(f"{PREFIX}/state", state(seq=3, uptime=10.0))
    bridge.handle(f"{PREFIX}/state", second)
    snap = bridge.device_snapshot()
    assert (snap["reboots"], snap["lost_messages"]) == (1, 0)
    assert len(windows(sent)) == 2


def test_fault_gives_device_message_but_no_window() -> None:
    bridge, sent, _ = make_bridge()
    bridge.handle(f"{PREFIX}/state", state(seq=1, st="FAULT", sensor="no_stream"))
    assert windows(sent) == [] and bridge.last_message is None
    device = sent[-1]
    assert (device["state"], device["device_on"], device["sensor"], device["presence"]) == ("FAULT", True, "no_stream", None)


def test_bad_message_is_skipped_and_recorded() -> None:
    records: list[tuple[str, float, str, str | None]] = []
    bridge, sent, clock = make_bridge(on_record=lambda *r: records.append(r))
    sent.clear()
    bridge.handle(f"{PREFIX}/state", state(p=2.0))
    bridge.handle(f"{PREFIX}/status", b"online")
    assert bridge.device_snapshot()["bad_messages"] == 1
    assert [m["type"] for m in sent] == ["device"]                 # only from the status message
    assert records[0][0] == "state" and records[0][1] == clock.t and "out of range" in str(records[0][3])
    assert records[1] == ("status", clock.t, "online", None)


def test_record_observer_errors_do_not_stop_the_bridge() -> None:
    def boom(*_: Any) -> None:
        raise RuntimeError("disk full")
    bridge, sent, _ = make_bridge(on_record=boom)
    bridge.handle(f"{PREFIX}/state", REAL_STATE)
    assert len(windows(sent)) == 1


def test_other_topics_are_ignored() -> None:
    records: list[Any] = []
    bridge, sent, _ = make_bridge(on_record=lambda *r: records.append(r))
    sent.clear()
    for topic in ("smartroom/roomB/state", f"{PREFIX}/state/extra", f"{PREFIX}/debug", PREFIX):
        bridge.handle(topic, REAL_STATE)
    assert sent == [] and records == []


@pytest.mark.parametrize("expected, match", [(MODEL_ID, True), ("roomA-00000000", False), (None, None)])
def test_model_match(expected: str | None, match: bool | None) -> None:
    bridge, _, _ = make_bridge(expected=expected)
    assert bridge.device_snapshot()["model_match"] is None           # nothing from the board yet
    bridge.handle(f"{PREFIX}/state", REAL_STATE)
    assert bridge.device_snapshot()["model_match"] is match


def test_packet_rate_from_health_counters() -> None:
    bridge, _, _ = make_bridge()
    bridge.handle(f"{PREFIX}/health", health(30.0, 3000))
    assert bridge.device_snapshot()["pps"] is None                   # one message gives no rate
    bridge.handle(f"{PREFIX}/health", health(60.0, 5970))
    assert bridge.device_snapshot()["pps"] == 99.0
    bridge.handle(f"{PREFIX}/health", health(60.5, 6020))            # too close: rate kept
    assert bridge.device_snapshot()["pps"] == 99.0
    bridge.handle(f"{PREFIX}/health", health(5.0, 400))              # board restarted
    assert bridge.device_snapshot()["pps"] is None
    assert bridge.device_snapshot()["health"]["uptime_s"] == 5.0


def test_device_history_for_the_relay_strip() -> None:
    bridge, _, clock = make_bridge()
    bridge.handle(f"{PREFIX}/state", state(seq=1, uptime=10.0, st="OFF"))
    clock.t += 2.5
    bridge.handle(f"{PREFIX}/state", state(seq=2, uptime=12.5, st="ON", p=0.9, count_raw=1, count=1))
    bridge.handle(f"{PREFIX}/state", state(seq=2, uptime=12.5, st="ON", p=0.9, count_raw=1, count=1))  # re-send
    clock.t += 15.0
    bridge.handle(f"{PREFIX}/state", state(seq=3, uptime=27.5, st="FAULT", sensor="no_stream"))
    entries = bridge.device_entries()
    assert [(e["state"], e["device_on"]) for e in entries] == [("OFF", False), ("ON", True), ("FAULT", True)]
    assert [e["ts"] for e in entries] == [1_000_000, 1_002_500, 1_017_500]
    entries[0]["state"] = "changed"                                  # a copy: the bridge is not affected
    assert bridge.device_entries()[0]["state"] == "OFF"

    clock.t += 600.0                                                  # older than 10 minutes: dropped
    bridge.handle(f"{PREFIX}/state", state(seq=4, uptime=627.5, st="ON", p=0.9, count_raw=1, count=1))
    assert [e["state"] for e in bridge.device_entries()] == ["FAULT", "ON"]


# ----------------------------------------------------------------------------- health card

def test_health_states() -> None:
    bridge, _, clock = make_bridge(connect=False)
    tracker = BoardHealthTracker(bridge, monotonic=clock)
    assert tracker.snapshot() is None
    msg = tracker.tick()
    assert (msg["state"], msg["source"]) == ("lost", "board") and "not reachable" in msg["detail"]

    bridge._on_connect(FakeClient(), None, None, OK, None)
    assert tracker.tick()["state"] == "waiting"

    bridge.handle(f"{PREFIX}/state", state(seq=1))
    msg = tracker.tick()
    assert (msg["state"], msg["detail"], msg["window_age_s"], msg["packet_age_s"]) == ("ok", None, 0.0, 0.0)

    clock.t += LOST_AFTER_S + 0.5
    msg = tracker.tick()
    assert msg["state"] == "lost" and "no state message" in msg["detail"] and msg["window_age_s"] == 8.0

    bridge.handle(f"{PREFIX}/state", state(seq=2, uptime=18.0, st="FAULT", sensor="no_stream"))
    msg = tracker.tick()
    assert msg["state"] == "lost" and "no CSI stream" in msg["detail"] and msg["window_age_s"] == 8.0
    bridge.handle(f"{PREFIX}/state", state(seq=3, uptime=20.0, st="FAULT", sensor="model_failed"))
    assert "self-test failed" in tracker.tick()["detail"]

    bridge.handle(f"{PREFIX}/status", b"offline")
    assert "offline" in tracker.tick()["detail"]

    bridge.error = "RuntimeError: x"
    msg = tracker.tick()
    assert (msg["state"], msg["error"]) == ("failed", "RuntimeError: x")
    assert len(tracker.snapshot()["pps_history"]) == 8                # one entry per tick


def test_health_rate_and_low_rate() -> None:
    bridge, _, clock = make_bridge()
    tracker = BoardHealthTracker(bridge, monotonic=clock)
    bridge.handle(f"{PREFIX}/state", state(seq=1))
    msg = tracker.tick()
    assert (msg["pps"], msg["pps_known"], msg["low_rate"]) == (0.0, False, False)
    bridge.handle(f"{PREFIX}/health", health(30.0, 3000))
    bridge.handle(f"{PREFIX}/health", health(60.0, 5000))            # 66.7 pkt/s < 80 % of 100
    msg = tracker.tick()
    assert (msg["pps"], msg["pps_known"], msg["low_rate"]) == (66.7, True, True)
    bridge.handle(f"{PREFIX}/health", health(90.0, 8000))
    msg = tracker.tick()
    assert (msg["pps"], msg["low_rate"]) == (100.0, False)


# ----------------------------------------------------------------------------- live broker

def _broker_running(host: str = "127.0.0.1", port: int = 1883) -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.5):
            return True
    except OSError:
        return False


@pytest.mark.skipif(not _broker_running(), reason="no MQTT broker on 127.0.0.1:1883")
def test_live_broker_round_trip() -> None:
    """Publish like the board on a test prefix; the bridge must deliver a window and a device message."""
    import paho.mqtt.client as mqtt

    prefix = f"smartroom/test-{time.time_ns()}"
    got_window = threading.Event()
    sent: list[dict[str, Any]] = []

    def collect(message: dict[str, Any]) -> None:
        sent.append(message)
        if message["type"] == "window":
            got_window.set()

    bridge = BoardBridge("127.0.0.1", publish=collect, topic_prefix=prefix, expected_model_id=MODEL_ID)
    bridge.start()
    board = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"test-board-{time.time_ns()}")
    try:
        deadline = time.monotonic() + 5
        while not bridge.device_snapshot()["broker_connected"] and time.monotonic() < deadline:
            time.sleep(0.05)
        assert bridge.device_snapshot()["broker_connected"], "bridge did not connect"
        time.sleep(0.2)                                               # let the subscription settle
        board.connect("127.0.0.1", 1883)
        board.loop_start()
        board.publish(f"{prefix}/status", "online", qos=1).wait_for_publish(timeout=5)
        board.publish(f"{prefix}/state", REAL_STATE, qos=0).wait_for_publish(timeout=5)
        assert got_window.wait(timeout=5), "no window message"
        snap = bridge.device_snapshot()
        assert (snap["online"], snap["seq"], snap["model_match"]) == (True, 5, True)
    finally:
        board.loop_stop()
        board.disconnect()
        bridge.stop()
