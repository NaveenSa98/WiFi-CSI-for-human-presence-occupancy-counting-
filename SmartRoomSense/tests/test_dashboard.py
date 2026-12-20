"""Tests for the dashboard server (src/dashboard), one block per dashboard feature."""
import asyncio
import csv
import itertools
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.collect.common import FIRMWARE_COLUMNS, TIMESTAMP_WRAP
from src.dashboard import sources
from src.dashboard.app import (DEFAULT_MODEL_DIR, PROJECT_ROOT, PUBLIC_DIR, RECIPE_DIR, create_app,
                               describe_model)
from src.dashboard.calibration import CalibrationManager, Refused, expected_windows, place_name_error
from src.dashboard.compare import Contender, compare_models
from src.dashboard.engine import RESTART_GAP_S, Engine
from src.dashboard.health import HISTORY_LEN, LOST_AFTER_S, HealthTracker
from src.dashboard.history import CountHistory, count_probabilities
from src.dashboard.hub import QUEUE_SIZE, Broadcaster
from src.dashboard.sources import NOMINAL_PPS, STREAM_BREAK, ReplaySource, SerialSource
from src.realtime.parse import read_recording
from src.realtime.calibration import ClipStep
from src.realtime.predict import OccupancyModel, Prediction
from src.realtime.replay import replay_recording
from src.realtime.stream import CsiStream, Window

needs_build = pytest.mark.skipif(not (PUBLIC_DIR / "css" / "app.css").is_file(),
                                 reason="dashboard not built (npm run build in dashboard/)")
RECORDING = PROJECT_ROOT / "data" / "raw" / "roomA_d2_s1" / "roomA_d2_s1_S1.csv"     # 1 person sitting
RECORDING_2 = PROJECT_ROOT / "data" / "raw" / "roomA_d2_s1" / "roomA_d2_s1_E1.csv"   # empty room
needs_data = pytest.mark.skipif(not (RECORDING.is_file() and RECORDING_2.is_file()),
                                reason="raw recordings not available")


@pytest.fixture(scope="module")
def client():
    return TestClient(create_app(DEFAULT_MODEL_DIR))


# ---- feature 1: page shell, header, model in use -------------------------------------------

@needs_build
def test_page_and_assets_are_served(client):
    page = client.get("/")
    assert page.status_code == 200 and 'id="header"' in page.text
    for asset in ["/css/app.css", "/js/main.js", "/js/components/header.js",
                  "/vendor/phosphor/regular/style.css", "/vendor/inter/inter-latin-400-normal.woff2"]:
        assert client.get(asset).status_code == 200, asset


@needs_build
def test_page_files_are_revalidated_not_cached(client):
    """A browser must not mix a new main.js with an old cached module (e.g. a missing export)."""
    for asset in ["/", "/js/main.js", "/js/api.js", "/css/app.css"]:
        reply = client.get(asset)
        assert reply.headers["cache-control"] == "no-cache", asset
        again = client.get(asset, headers={"If-None-Match": reply.headers["etag"]})
        assert again.status_code == 304, asset                 # unchanged: cheap revalidation


@needs_build
def test_only_public_files_are_served(client):
    for private in ["/package.json", "/node_modules/tailwindcss/package.json", "/src/input.css"]:
        assert client.get(private).status_code == 404, private


@needs_build
def test_state_reports_the_base_model(client):
    model = client.get("/api/state").json()["model"]
    assert model["label"] == "Room A (base)"
    assert model["path"] == "models/roomA"
    assert model["sub"].startswith("Trained ")


def test_adapted_model_label():
    info = describe_model(Path("models/places/kitchen"), {"place": "kitchen", "created": "2026-12-14"})
    assert info.label == "Adapted: kitchen"
    assert info.sub.startswith("Calibrated 2026-12-14 · ")


# ---- feature 4: model card ------------------------------------------------------------------

@needs_build
def test_state_reports_base_model_details(client):
    details = dict(client.get("/api/state").json()["model"]["details"])
    assert details == {"Presence": "LightGBM", "Count": "Random forest"}


def test_adapted_model_details_have_no_accuracy_claim():
    config = {   # the shape written by calibration.save_adapted_model
        "created": "2026-12-15", "place": "kitchen",
        "presence": {"features": ["a", "b", "f_calc_decorr"], "threshold": 0.5},
        "count": {"features": ["a"], "follows_presence": True},
        "calibration": {"feature": "f_calc_decorr", "baseline_windows": 47},
        "training": {"room_a_windows": 2346, "clip_windows": 139},
    }
    details = dict(describe_model(Path("models/places/kitchen"), config).details)
    assert details == {
        "Presence": "LightGBM",
        "Count": "Random forest",
        "Trained on": "2346 Room A + 139 clip windows",
        "Baseline": "47 empty-room windows",
    }


def test_unbuilt_page_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError, match="npm run build"):
        create_app(DEFAULT_MODEL_DIR, public_dir=tmp_path)


# ---- feature 2: live engine + presence card ------------------------------------------------

@pytest.fixture(scope="module")
def follows_model():
    """Base Room A models with count-follows-presence, as the dashboard loads them."""
    return OccupancyModel(DEFAULT_MODEL_DIR, follows_presence=True)


class ListSource:
    """Fake source: yields the given packets / STREAM_BREAKs."""

    def __init__(self, items):
        self.items = list(items)

    expected_pps = 100.0

    def describe(self):
        return "list"

    def packets(self, stop):
        yield from self.items


def run_engine(model, source):
    """Run an engine to the end of its source; return its messages (ts from a fixed clock)."""
    messages = []
    Engine(model, source, messages.append, clock=lambda: 1_700_000_000.0).run()
    return messages


def first_packets(path, n):
    return list(itertools.islice(read_recording(path), n))


def without_stats(message):
    return {k: v for k, v in message.items() if k != "stats"}


@needs_data
def test_follows_presence_override(follows_model):
    base = OccupancyModel(DEFAULT_MODEL_DIR)
    assert not base.follows_presence and follows_model.follows_presence
    result = replay_recording(RECORDING, follows_model)
    assert result.windows
    for w in result.windows:
        p = w.prediction
        assert (p.count == 0) == (not p.occupied)
        if p.occupied:                                   # count = the more likely of 1 and 2
            assert p.count == (2 if p.count_proba[2] > p.count_proba[1] else 1)


@needs_data
def test_engine_matches_replay(follows_model):
    expected = [w.prediction for w in replay_recording(RECORDING, follows_model).windows]
    messages = run_engine(follows_model, ReplaySource([RECORDING], speed=None))
    assert len(messages) == len(expected) > 0
    for m, p in zip(messages, expected):
        assert without_stats(m) == {
            "type": "window", "ts": 1_700_000_000_000, "p_occupied": p.p_occupied,
            "occupied": p.occupied, "count": p.count, "count_proba": list(p.count_proba),
            "count_probs": count_probabilities(p.p_occupied, p.count_proba)}


@needs_data
def test_engine_restarts_after_esp32_reset(follows_model):
    a = first_packets(RECORDING, 4257)                   # 4257: closing this stream completes one more window
    b = first_packets(RECORDING_2, 3000)
    b0 = b[0].timestamp_us
    b = [replace(p, timestamp_us=p.timestamp_us - b0 + 1_000) for p in b]   # counter restarted near 0
    gap_s = ((b[0].timestamp_us - a[-1].timestamp_us) % TIMESTAMP_WRAP) / 1e6
    assert gap_s > RESTART_GAP_S

    stream = CsiStream()
    pushed_a = sum(len(stream.push(p)) for p in a)       # windows of `a` while it was live
    assert len(stream.flush()) == 1                      # ... plus one that only closing the stream completes

    after_reset = run_engine(follows_model, ListSource(a + b))
    only_a = run_engine(follows_model, ListSource(a + [STREAM_BREAK]))
    only_b = run_engine(follows_model, ListSource(b))
    assert len(only_b) > 0
    # b restarts with its own warm-up, and the old window finished by the restart is not published
    # (stats are left out: they cover the whole history, which differs between these runs)
    assert [without_stats(m) for m in after_reset] == [without_stats(m) for m in only_a[:pushed_a] + only_b]


def test_engine_rejects_unexpected_count_classes(follows_model, monkeypatch):
    monkeypatch.setattr(follows_model, "count_classes", [0, 1])
    with pytest.raises(ValueError, match="classes"):
        Engine(follows_model, ListSource([]), lambda m: None)
    monkeypatch.undo()


def test_broadcaster_delivers_in_order_and_drops_when_full():
    async def scenario():
        hub = Broadcaster()
        hub.bind(asyncio.get_running_loop())
        q = hub.subscribe()
        sender = threading.Thread(target=lambda: [hub.publish({"i": i}) for i in range(QUEUE_SIZE + 5)])
        sender.start()
        sender.join()
        await asyncio.sleep(0.1)                         # let the scheduled deliveries run
        got = [q.get_nowait() for _ in range(q.qsize())]
        hub.unsubscribe(q)
        hub.unbind()
        hub.publish({"late": True})                      # after unbind: ignored, no error
        return got, hub.n_clients

    got, n_clients = asyncio.run(scenario())
    assert got == [{"i": i} for i in range(QUEUE_SIZE)]  # the overflow is dropped, the order kept
    assert n_clients == 0


def test_replay_source_checks_its_arguments(tmp_path):
    with pytest.raises(ValueError):
        ReplaySource([])
    with pytest.raises(FileNotFoundError):
        ReplaySource([tmp_path / "missing.csv"])
    not_csi = tmp_path / "windows.csv"
    not_csi.write_text("presence,count\n1,1\n")
    with pytest.raises(ValueError, match="not a CSI recording"):
        ReplaySource([not_csi])
    header_only = tmp_path / "empty.csv"
    header_only.write_text("pc_time," + ",".join(FIRMWARE_COLUMNS) + "\n")
    with pytest.raises(ValueError, match="no packets"):
        ReplaySource([header_only])
    if RECORDING.is_file():
        with pytest.raises(ValueError):
            ReplaySource([RECORDING], speed=0)
        assert ReplaySource([RECORDING, RECORDING_2], speed=2, loop=True).describe() == \
            "replay roomA_d2_s1_S1.csv (+1 files), 2x, looping"


@needs_data
def test_replay_source_loops_with_breaks_and_stops_quickly():
    n = sum(1 for _ in read_recording(RECORDING))
    items = list(itertools.islice(ReplaySource([RECORDING], speed=None, loop=True).packets(threading.Event()),
                                  n + 2))
    assert items[n] is STREAM_BREAK and items[n + 1] is not None      # a break after the file, then again

    stop = threading.Event()
    slow = ReplaySource([RECORDING], speed=0.001).packets(stop)        # ~10 s between packets
    next(slow)
    threading.Timer(0.2, stop.set).start()
    t0 = time.monotonic()
    assert list(slow) == []                                            # the wait is cut short by stop
    assert time.monotonic() - t0 < 2.0


class FakeSerial:
    """Serves the given lines in odd-sized chunks, then fails like an unplugged cable."""

    def __init__(self, lines):
        self.data = "".join(line + "\r\n" for line in lines).encode()
        self.pos = 0
        self.closed = False

    @property
    def in_waiting(self):
        return min(777, len(self.data) - self.pos)

    def read(self, n):
        if self.pos >= len(self.data):
            raise sources.serial.SerialException("device unplugged")
        chunk = self.data[self.pos:self.pos + max(n, 1)]
        self.pos += len(chunk)
        return chunk

    def close(self):
        self.closed = True


def serial_lines(path, n):
    """The first n rows of a recording, as the firmware printed them on the serial port."""
    with path.open(newline="") as f:
        rows = itertools.islice(csv.DictReader(f), n)
        return [",".join(r[c] for c in FIRMWARE_COLUMNS[:-1]) + f',"{r["data"]}"' for r in rows]


@needs_data
def test_serial_source_reads_packets_and_reconnects(monkeypatch):
    lines = serial_lines(RECORDING, 300)
    lines.insert(0, "I (312) wifi: connected")                          # boot log: ignored
    lines.insert(50, lines[50][:-40])                                    # damaged line: ignored
    ports = [FakeSerial(lines)]
    opened = []

    def fake_open(port, baud):
        opened.append((port, baud))
        if ports:
            return ports.pop()
        raise OSError("no such port")

    monkeypatch.setattr(sources, "open_port", fake_open)
    monkeypatch.setattr(sources, "RECONNECT_S", 0.05)
    stop = threading.Event()
    got = []
    for item in SerialSource("COM9").packets(stop):
        if item is STREAM_BREAK:                                         # the cable was "pulled"
            break
        got.append(item)

    expected = first_packets(RECORDING, 300)
    assert [p.timestamp_us for p in got] == [p.timestamp_us for p in expected]
    assert all(np.array_equal(g.amplitude, e.amplitude) for g, e in zip(got, expected))
    assert opened == [("COM9", sources.DEFAULT_BAUD)]


@needs_build
def test_state_without_a_source(client):
    state = client.get("/api/state").json()
    assert state["source"] is None and state["last"] is None and state["health"] is None


# ---- feature 3: stream health ---------------------------------------------------------------

class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def fake_engine(**activity):
    base = dict(packets_received=0, last_packet_at=None, last_window_at=None, ended=False, error=None)
    return SimpleNamespace(**{**base, **activity})


def test_health_states_rate_and_ages():
    clock, engine = FakeClock(), fake_engine()
    tracker = HealthTracker(engine, expected_pps=100.0, monotonic=clock)

    clock.t = 1.0
    m = tracker.tick()
    assert (m["state"], m["pps"], m["packet_age_s"], m["window_age_s"]) == ("waiting", 0.0, None, None)

    clock.t, engine.packets_received, engine.last_packet_at = 2.0, 60, 1.99
    m = tracker.tick()
    assert m["state"] == "ok" and m["pps"] == 60.0
    assert not m["low_rate"]                             # first tick of streaming is partial: not judged

    clock.t, engine.packets_received, engine.last_packet_at, engine.last_window_at = 3.0, 130, 2.99, 1.5
    m = tracker.tick()
    assert m["pps"] == 70.0 and m["low_rate"]            # 70 < 80 % of 100
    assert m["packet_age_s"] == 0.01 and m["window_age_s"] == 1.5

    clock.t, engine.packets_received, engine.last_packet_at = 4.0, 230, 3.99
    assert not tracker.tick()["low_rate"]                # 100 packets/s

    clock.t = 4.0 + LOST_AFTER_S                         # no packets for > LOST_AFTER_S since 3.99
    m = tracker.tick()
    assert m["state"] == "lost" and m["pps"] == 0.0 and not m["low_rate"]

    engine.ended = True
    assert tracker.tick()["state"] == "ended"
    engine.error = "PacketError: bad row"
    m = tracker.tick()
    assert m["state"] == "failed" and m["error"] == "PacketError: bad row"


def test_health_history_and_snapshot():
    clock, engine = FakeClock(), fake_engine()
    tracker = HealthTracker(engine, expected_pps=None, monotonic=clock)
    assert tracker.snapshot() is None
    for i in range(1, HISTORY_LEN + 6):
        clock.t, engine.packets_received, engine.last_packet_at = float(i), i * 30, float(i)
        m = tracker.tick()
        assert not m["low_rate"]                         # no expected rate: never "low"
    snap = tracker.snapshot()
    assert len(snap["pps_history"]) == HISTORY_LEN and snap["pps_history"][-1] == 30.0
    assert snap["state"] == "ok" and snap["expected_pps"] is None


@needs_data
def test_engine_activity_counters(follows_model):
    packets = first_packets(RECORDING, 2500)
    clock = itertools.count()
    engine = Engine(follows_model, ListSource(packets), lambda m: None, monotonic=lambda: float(next(clock)))
    engine.run()
    assert engine.packets_received == len(packets)
    assert engine.last_packet_at is not None and engine.last_window_at is not None
    assert engine.ended and engine.error is None


def test_engine_failure_is_reported(follows_model):
    class Broken:
        expected_pps = 100.0

        def describe(self):
            return "broken"

        def packets(self, stop):
            raise OSError("disk gone")
            yield                                        # makes this a generator

    engine = Engine(follows_model, Broken(), lambda m: None)
    engine.start()
    engine.stop()
    assert engine.error == "OSError: disk gone" and not engine.ended


def test_sources_expected_rate():
    assert SerialSource("COM4").expected_pps == NOMINAL_PPS == 100.0
    if RECORDING.is_file():
        assert ReplaySource([RECORDING], speed=4).expected_pps == 400.0
        assert ReplaySource([RECORDING], speed=None).expected_pps is None


@needs_build
@needs_data
def test_websocket_streams_windows():
    app = create_app(DEFAULT_MODEL_DIR, source=ReplaySource([RECORDING], speed=40, loop=True))
    with TestClient(app) as live_client:
        seen = {}
        with live_client.websocket_connect("/ws") as ws:
            while len(seen) < 2:                         # first window after ~10 s of data = ~0.25 s here;
                message = ws.receive_json()              # first health message after 1 s
                seen.setdefault(message["type"], message)
        window, health = seen["window"], seen["health"]
        assert set(window) == {"type", "ts", "p_occupied", "occupied", "count", "count_proba",
                               "count_probs", "stats"}
        assert (window["count"] == 0) == (not window["occupied"])
        assert health["state"] == "ok" and health["expected_pps"] == 4000 and health["pps"] > 0
        state = live_client.get("/api/state").json()
        assert state["source"].startswith("replay roomA_d2_s1_S1.csv")
        assert state["last"] is not None
        assert state["health"]["state"] == "ok" and len(state["health"]["pps_history"]) >= 1
        history = live_client.get("/api/history").json()
        assert history["threshold"] == 0.5 and history["entries"]
        assert history["entries"][-1]["ts"] >= window["ts"]
    assert not app.state.engine._thread.is_alive()       # stopped with the server


# ---- feature 5: people count ----------------------------------------------------------------

def test_count_probabilities_follow_the_decision_rule():
    probs = count_probabilities(0.8, (0.1, 0.6, 0.3))
    assert probs == pytest.approx([0.2, 0.8 * 2 / 3, 0.8 / 3])
    assert sum(probs) == pytest.approx(1.0)
    assert count_probabilities(0.3, (0.9, 0.0, 0.0)) == pytest.approx([0.7, 0.15, 0.15])   # forest: 1 and 2 both 0


@needs_data
def test_count_probabilities_match_engine_decisions(follows_model):
    for m in run_engine(follows_model, ReplaySource([RECORDING_2, RECORDING], speed=None)):
        p0, p1, p2 = m["count_probs"]
        assert sum(m["count_probs"]) == pytest.approx(1.0)
        assert (m["count"] == 0) == (p0 > 0.5)            # threshold 0.5: empty exactly when P(0) > 0.5
        if m["count"] > 0:
            assert (m["count"] == 2) == (p2 > p1)


def test_count_history_statistics():
    h = CountHistory(history_s=60, run_break_s=7.5)
    s = h.add(0, 0, 0.1)
    assert s == {"same_count_s": 0.0, "changes": 0, "peak": 0, "span_s": 0.0}
    s = h.add(2_500, 0, 0.2)
    assert s["same_count_s"] == 2.5 and s["changes"] == 0
    s = h.add(5_000, 1, 0.9)                             # change: run restarts
    assert s == {"same_count_s": 0.0, "changes": 1, "peak": 1, "span_s": 5.0}
    s = h.add(7_500, 2, 0.95)
    s = h.add(10_000, 2, 0.95)
    assert s == {"same_count_s": 2.5, "changes": 2, "peak": 2, "span_s": 10.0}
    s = h.add(30_000, 2, 0.95)                           # 20 s gap (stream lost): same count, new run
    assert s["same_count_s"] == 0.0 and s["changes"] == 2
    s = h.add(66_000, 1, 0.9)                            # entries older than 60 s are dropped
    assert [e.ts_ms for e in h.entries()] == [7_500, 10_000, 30_000, 66_000]
    assert s == {"same_count_s": 0.0, "changes": 1, "peak": 2, "span_s": 58.5}


@needs_build
def test_history_endpoint_without_a_source(client):
    assert client.get("/api/history").json() == {"threshold": 0.5, "entries": [], "device": []}
    for bad in ["0", "-5", "601", "abc"]:                # 0 < seconds <= 600
        assert client.get(f"/api/history?seconds={bad}").status_code == 422, bad


@needs_build
def test_history_endpoint_returns_recent_windows_only():
    app = create_app(DEFAULT_MODEL_DIR, source=ListSource([]))      # engine not started: fill by hand
    now_ms = int(time.time() * 1000)
    app.state.engine.history.add(now_ms - 590_000, 0, 0.1)
    app.state.engine.history.add(now_ms - 100_000, 1, 0.8)
    app.state.engine.history.add(now_ms - 2_500, 2, 0.9)
    plain = TestClient(app)                              # no `with`: the lifespan (engine) is not run
    assert [e["count"] for e in plain.get("/api/history").json()["entries"]] == [0, 1, 2]
    entries = plain.get("/api/history?seconds=60").json()["entries"]
    assert entries == [{"ts": now_ms - 2_500, "count": 2, "p_occupied": 0.9}]


@needs_data
def test_engine_attaches_stats(follows_model):
    times = itertools.count(1_700_000_000, 2.5)          # one window every 2.5 s of wall time
    messages = []
    Engine(follows_model, ReplaySource([RECORDING], speed=None), messages.append,
           clock=lambda: next(times)).run()
    last = messages[-1]["stats"]
    counts = [m["count"] for m in messages]
    assert last["peak"] == max(counts)
    assert last["changes"] == sum(a != b for a, b in zip(counts, counts[1:]))
    assert last["span_s"] == pytest.approx(2.5 * (len(messages) - 1))


# ---- feature 7a: calibration setup (recipe, place name, overwrite safeguard) ----------------

def test_place_name_rule():
    for good in ["kitchen", "room_b", "lab-2", "0", "a" * 40]:
        assert place_name_error(good) is None, good
    for bad in ["", "Kitchen", "_lab", "-lab", "my room", "../x", "a/b", "café", "a" * 41, "lab\n"]:
        assert place_name_error(bad) is not None, repr(bad)


def refused_code(call):
    """Run ``call``; return the Refused code it raised."""
    with pytest.raises(Refused) as info:
        call()
    return info.value.code


def test_calibration_manager_start_cancel_and_overwrite(tmp_path):
    manager = CalibrationManager(RECIPE_DIR, tmp_path, clock=lambda: 1_700_000_000.0)
    recipe = manager.recipe_json()
    assert recipe["error"] is None
    assert [s["count"] for s in recipe["steps"]] == [0, 1, 1, 2, 2]
    assert [s["baseline"] for s in recipe["steps"]] == [True, False, False, False, False]
    assert recipe["record_s"] == 360.0

    assert refused_code(lambda: manager.start("Kitchen", room_empty=True)) == "name"
    assert refused_code(lambda: manager.start("kitchen", room_empty=False)) == "empty"
    assert manager.session is None                       # refusals leave no session behind

    session = manager.start("kitchen", room_empty=True)
    assert {k: session[k] for k in ("place", "overwrite", "started_at")} == {
        "place": "kitchen", "overwrite": False, "started_at": 1_700_000_000_000}
    assert [s["name"] for s in session["steps"]] == [s["name"] for s in recipe["steps"]]
    assert {s["status"] for s in session["steps"]} == {"pending"}
    assert refused_code(lambda: manager.start("lab", room_empty=True)) == "active"
    assert manager.cancel() is True
    assert manager.cancel() is False
    assert not (tmp_path / "kitchen").exists()           # setup writes nothing to disk

    (tmp_path / "kitchen").mkdir()                       # a folder without a model is not a saved place
    assert manager.start("kitchen", room_empty=True)["overwrite"] is False
    manager.cancel()
    (tmp_path / "kitchen" / "model_config.json").write_text("{}")
    assert refused_code(lambda: manager.start("kitchen", room_empty=True)) == "exists"
    assert manager.start("kitchen", room_empty=True, overwrite=True)["overwrite"] is True
    assert (tmp_path / "kitchen" / "model_config.json").read_text() == "{}"   # replaced only after training


def test_broken_recipe_refuses_calibration(tmp_path):
    manager = CalibrationManager(tmp_path / "no_recipe", tmp_path)
    assert manager.recipe is None and "cannot read the calibration recipe" in manager.recipe_error
    assert manager.recipe_json() == {"error": manager.recipe_error, "steps": [], "record_s": 0.0}
    assert refused_code(lambda: manager.start("kitchen", room_empty=True)) == "recipe"


@needs_build
def test_calibration_endpoints(tmp_path):
    plain = TestClient(create_app(DEFAULT_MODEL_DIR, source=ListSource([]), places_dir=tmp_path))
    state = plain.get("/api/calibration").json()
    assert state["session"] is None and len(state["recipe"]["steps"]) == 5

    def start(**body):
        return plain.post("/api/calibration/start", json={"room_empty": True, **body})

    reply = start(place="Bad Name")
    assert reply.status_code == 422 and reply.json()["detail"]["code"] == "name"
    reply = start(place="kitchen", room_empty=False)
    assert reply.status_code == 422 and reply.json()["detail"]["code"] == "empty"
    assert plain.post("/api/calibration/start", json={"place": "kitchen"}).status_code == 422   # field missing

    (tmp_path / "lab").mkdir()
    (tmp_path / "lab" / "model_config.json").write_text("{}")
    reply = start(place="lab")
    assert reply.status_code == 409 and reply.json()["detail"]["code"] == "exists"

    reply = start(place="kitchen")
    assert reply.status_code == 200 and reply.json()["session"]["place"] == "kitchen"
    assert plain.get("/api/calibration").json()["session"]["place"] == "kitchen"
    reply = start(place="lab", overwrite=True)
    assert reply.status_code == 409 and reply.json()["detail"]["code"] == "active"

    assert plain.post("/api/calibration/cancel").json() == {"session": None, "cancelled": True}
    assert plain.get("/api/calibration").json()["session"] is None
    assert start(place="lab", overwrite=True).json()["session"]["overwrite"] is True


@needs_build
def test_calibration_needs_a_source(client):
    reply = client.post("/api/calibration/start", json={"place": "kitchen", "room_empty": True})
    assert reply.status_code == 503 and reply.json()["detail"]["code"] == "source"
    assert client.get("/api/calibration").json()["session"] is None


# ---- feature 7b: recording the guided steps --------------------------------------------------

def cal_window(start_s, seed=0):
    """A 5 s window of positive random amplitudes starting at ``start_s`` (as in test_realtime)."""
    samples = np.random.default_rng(seed).uniform(1.0, 2.0, (100, 52)).astype(np.float32)
    return Window(segment=0, start_s=start_s, end_s=start_s + 4.95, samples=samples)


def step_of(session, name):
    return next(s for s in session["steps"] if s["name"] == name)


@pytest.fixture
def recording(tmp_path):
    """A manager with an open session for "kitchen"; its published messages are collected."""
    messages = []
    manager = CalibrationManager(RECIPE_DIR, tmp_path, publish=messages.append)
    manager.start("kitchen", room_empty=True)
    return manager, messages


def test_expected_windows():
    assert expected_windows(60.0) == 22 and expected_windows(120.0) == 46 and expected_windows(3.0) == 0


def test_step_records_windows_inside_it_and_completes(recording):
    manager, messages = recording
    walk = "1 person walking"
    session = manager.start_step(walk, (0, 100.0), stream_ok=True)
    assert step_of(session, walk)["status"] == "recording"
    manager.on_window(cal_window(97.5), 0)                       # began before the step: not kept
    for k in range(23):                                          # starts 100 .. 155, ends <= 159.95
        manager.on_window(cal_window(100.0 + 2.5 * k, seed=k), 0)
    assert step_of(messages[-1]["session"], walk)["windows"] == 23
    manager.on_window(cal_window(157.5), 0)                      # reaches the end of the 60 s step
    done = step_of(manager.session_json(), walk)
    assert (done["status"], done["windows"], done["elapsed_s"], done["error"]) == ("done", 23, 60.0, None)
    assert messages[-1] == {"type": "calibration", "session": manager.session_json()}
    manager.on_window(cal_window(160.0), 0)                      # nothing records any more
    assert step_of(manager.session_json(), walk)["windows"] == 23

    redo = manager.start_step(walk, (0, 300.0), stream_ok=True)  # a redo starts from nothing
    assert step_of(redo, walk)["windows"] == 0
    assert manager.session.recorder.windows_recorded()[walk] == 0


def test_step_start_is_refused_when_it_cannot_record(tmp_path, recording):
    idle = CalibrationManager(RECIPE_DIR, tmp_path)
    assert refused_code(lambda: idle.start_step("empty room", (0, 0.0), True)) == "session"
    manager, _ = recording
    assert refused_code(lambda: manager.start_step("dancing", (0, 0.0), True)) == "step"
    assert refused_code(lambda: manager.start_step("empty room", (0, 0.0), False)) == "stream"
    assert refused_code(lambda: manager.start_step("empty room", None, True)) == "stream"
    manager.start_step("empty room", (0, 5.0), True)
    assert refused_code(lambda: manager.start_step("1 person walking", (0, 6.0), True)) == "busy"


def test_failed_steps_discard_their_windows(recording):
    manager, messages = recording
    sit = "2 people sitting still"
    manager.start_step(sit, (0, 200.0), True)
    manager.on_window(cal_window(200.0), 0)
    manager.on_window(cal_window(202.5), 1)                      # the stream restarted (new generation)
    failed = step_of(manager.session_json(), sit)
    assert failed["status"] == "failed" and "restarted" in failed["error"] and failed["windows"] == 0
    assert sit not in manager.session.recorder.windows_recorded()

    manager.start_step(sit, (1, 0.0), True)                      # too few windows: gaps in the stream
    for k in range(3):
        manager.on_window(cal_window(2.5 * k), 1)
    manager.on_window(cal_window(57.5), 1)
    assert step_of(manager.session_json(), sit)["error"].startswith("Only 3 windows")

    manager.start_step(sit, (1, 100.0), True)                    # the stream is lost
    n_messages = len(messages)
    manager.check_stream(True)
    assert len(messages) == n_messages                           # healthy: nothing to report
    manager.check_stream(False)
    assert "lost" in step_of(manager.session_json(), sit)["error"]
    manager.check_stream(False)                                  # nothing recording: no new message
    assert len(messages) == n_messages + 1


def test_baseline_step_needs_enough_windows_for_the_baseline(recording):
    manager, _ = recording
    manager.start_step("empty room", (0, 5.0), True)
    for k in range(15):                                          # 15 >= 10 per step, but < 20 for a baseline
        manager.on_window(cal_window(5.0 + 2.5 * k, seed=k), 0)
    manager.on_window(cal_window(5.0 + 117.5), 0)
    step = step_of(manager.session_json(), "empty room")
    assert step["status"] == "failed" and "need 20" in step["error"] and step["min_windows"] == 20


def test_stop_and_skip_steps(recording):
    manager, _ = recording
    walk = "1 person walking"
    assert refused_code(manager.stop_step) == "idle"
    manager.start_step(walk, (0, 100.0), True)
    manager.on_window(cal_window(100.0), 0)
    assert refused_code(lambda: manager.skip_step(walk)) == "busy"
    stopped = step_of(manager.stop_step(), walk)
    assert (stopped["status"], stopped["windows"]) == ("pending", 0)
    assert walk not in manager.session.recorder.windows_recorded()

    assert refused_code(lambda: manager.skip_step("empty room")) == "baseline"
    assert step_of(manager.skip_step(walk), walk)["status"] == "skipped"
    assert step_of(manager.start_step(walk, (0, 200.0), True), walk)["status"] == "recording"   # un-skip


@needs_data
def test_engine_tags_windows_with_their_stream_generation(follows_model):
    seen = []

    def observer(window, generation):
        seen.append((generation, window.start_s))
        raise RuntimeError("observer bug")                       # must not stop the engine

    packets = first_packets(RECORDING, 1500)
    messages = []
    engine = Engine(follows_model, ListSource(packets + [STREAM_BREAK] + packets), messages.append,
                    on_window=observer)
    engine.run()
    first = [t for g, t in seen if g == 0]
    second = [t for g, t in seen if g == 1]
    assert first and first == second                             # same packets, times restart at 0
    assert len(messages) == len(seen)                            # every window still predicted
    assert engine.stream_generation == 2 and engine.stream_position is None   # +1 at the break, +1 at the end


@needs_build
def test_step_endpoints(tmp_path):
    plain = TestClient(create_app(DEFAULT_MODEL_DIR, source=ListSource([]), places_dir=tmp_path))
    reply = plain.post("/api/calibration/step/start", json={"name": "empty room"})
    assert reply.status_code == 409 and reply.json()["detail"]["code"] == "session"
    plain.post("/api/calibration/start", json={"place": "kitchen", "room_empty": True})
    reply = plain.post("/api/calibration/step/start", json={"name": "empty room"})
    assert reply.status_code == 409 and reply.json()["detail"]["code"] == "stream"   # engine not running
    reply = plain.post("/api/calibration/step/skip", json={"name": "dancing"})
    assert reply.status_code == 404 and reply.json()["detail"]["code"] == "step"
    reply = plain.post("/api/calibration/step/skip", json={"name": "empty room"})
    assert reply.status_code == 422 and reply.json()["detail"]["code"] == "baseline"
    reply = plain.post("/api/calibration/step/skip", json={"name": "2 people sitting still"})
    assert step_of(reply.json()["session"], "2 people sitting still")["status"] == "skipped"
    assert plain.post("/api/calibration/step/stop").json()["detail"]["code"] == "idle"


@needs_build
@needs_data
def test_step_recorded_end_to_end_from_a_live_replay(tmp_path):
    # 120 s recording at 20x: the step starts about 20-30 s in and its 60 s end before the file does.
    app = create_app(DEFAULT_MODEL_DIR, source=ReplaySource([RECORDING], speed=20), places_dir=tmp_path)
    sit = "1 person sitting still"
    with TestClient(app) as live:
        live.post("/api/calibration/start", json={"place": "kitchen", "room_empty": True})
        deadline = time.monotonic() + 10
        while (reply := live.post("/api/calibration/step/start", json={"name": sit})).status_code != 200:
            assert reply.json()["detail"]["code"] == "stream" and time.monotonic() < deadline
            time.sleep(0.2)                                  # wait for the first "ok" health tick
        deadline = time.monotonic() + 15
        while (step := step_of(live.get("/api/calibration").json()["session"], sit))["status"] == "recording":
            assert time.monotonic() < deadline
            time.sleep(0.2)
    assert step["status"] == "done", step["error"]
    assert step["windows"] in (22, 23) and step["elapsed_s"] == 60.0
    rows = app.state.calibration.session.recorder._rows[sit]
    assert all(r["count"] == 1 and r["presence"] == 1 for r in rows)
    assert rows[-1]["end_s"] - rows[0]["start_s"] < 60.0




# ---- features 7c + 8a + 8c: train into staging, optional scripted test, use or keep -----------

def record_step(manager, name, n_windows, seed=0):
    """Record training step ``name`` with ``n_windows`` fake windows, then the window that ends it."""
    seconds = manager.session.recorder.steps[name].seconds
    start = 1000.0 * (seed + 1)
    manager.start_step(name, (0, start), True)
    for k in range(n_windows):
        manager.on_window(cal_window(start + 2.5 * k, seed=seed + k), 0)
    manager.on_window(cal_window(start + seconds - 2.5), 0)
    assert step_of(manager.session_json(), name)["status"] == "done"


def run_test(manager, pressed_s=5000.0, until_s=None, generation=0):
    """Start the scripted test at stream time ``pressed_s`` and feed a window every 2.5 s, up to the window
    that ends the script (or the last window starting at or before ``until_s``)."""
    manager.start_test((generation, pressed_s), True)
    stop_s = pressed_s + manager.session_json()["test"]["total_s"] if until_s is None else until_s
    for k in range(int((stop_s - pressed_s) / 2.5) + 1):
        manager.on_window(cal_window(pressed_s + 2.5 * k, seed=k), generation)
    return manager.session_json()


def part_of(session, name):
    return next(p for p in session["tests"] if p["name"] == name)


def record_all(manager):
    for i, name in enumerate(manager.session.recorder.steps):
        record_step(manager, name, 25 if name == "empty room" else 12, seed=100 * i)


def load_from(staging, final):
    """load_candidate as the app does it, without the page description."""
    return OccupancyModel(staging, follows_presence=True), {"label": "Adapted: kitchen", "path": str(final)}


def no_load(staging, final):
    return None, {}


def trained(manager):
    """Record every clip step, train, and wait for the "trained" stage."""
    record_all(manager)
    manager.finish(load_from)
    manager.wait_for_training(120)
    session = manager.session_json()
    assert session["stage"] == "trained", session["train_error"]
    return session


def test_finish_says_what_is_missing(recording):
    manager, _ = recording
    problem = manager.session_json()["finish"]
    assert not problem["ok"] and problem["problem"].startswith("Record or skip: empty room, ")
    assert refused_code(lambda: manager.finish(no_load)) == "finish"
    record_step(manager, "empty room", 25)
    for name in ("1 person sitting still", "1 person walking", "2 people sitting still", "2 people walking"):
        manager.skip_step(name)
    assert manager.session_json()["finish"]["problem"] == "Record at least one step with people."
    record_step(manager, "1 person walking", 12, seed=50)                   # 2 people may be left out
    assert manager.session_json()["finish"] == {"ok": True, "problem": None}


def test_training_saves_to_staging_and_does_not_use_the_model(recording, tmp_path):
    manager, messages = recording
    assert manager.session_json()["decide"]["ok"] is False
    record_all(manager)
    calls = []
    snapshot = manager.finish(lambda staging, final: calls.append((staging, final)) or load_from(staging, final))
    assert snapshot["stage"] == "training"
    assert refused_code(lambda: manager.start_step("empty room", (0, 0.0), True)) == "training"
    manager.wait_for_training(120)
    session = manager.session_json()
    assert session["stage"] == "trained" and session["outcome"] is None and session["result"] is None
    assert session["candidate"] == {"label": "Adapted: kitchen", "path": str(tmp_path / "kitchen")}
    assert session["decide"] == {"ok": True, "problem": None}
    assert messages[-1] == {"type": "calibration", "session": session}
    assert calls == [(tmp_path / ".kitchen.new", tmp_path / "kitchen")]
    assert sorted(p.name for p in tmp_path.iterdir()) == [".kitchen.new"]       # nothing in models/places yet
    assert refused_code(lambda: manager.finish(no_load)) == "finish"

    used = []
    done = manager.use_candidate(lambda model, folder: used.append((model, folder)) or {"label": "live"})
    assert (done["stage"], done["outcome"], done["result"]) == ("done", "used", {"label": "live"})
    assert used[0][1] == tmp_path / "kitchen" and used[0][0].needs_baseline
    assert sorted(p.name for p in tmp_path.iterdir()) == ["kitchen"]            # moved, nothing left over
    model = OccupancyModel(tmp_path / "kitchen", follows_presence=True)
    assert model.config["place"] == "kitchen" and model.config["training"]["clip_windows"] == 25 + 4 * 12
    assert refused_code(manager.keep_current) == "stage"
    assert refused_code(lambda: manager.start_step("empty room", (0, 0.0), True)) == "training"
    assert manager.cancel() is True                                             # closing a finished session


def test_scripted_test_runs_the_situations_back_to_back(recording):
    manager, messages = recording
    session = trained(manager)
    names = [s["name"] for s in session["steps"]]
    assert session["test"] == {"status": "idle", "elapsed_s": 0.0, "total_s": 310.0, "lead_in_s": 10.0,
                               "settle_s": 10.0, "error": None}
    assert [(p["name"], p["at_s"], p["scored_from_s"], p["seconds"]) for p in session["tests"]] == [
        (name, 10.0 + 60.0 * i, 20.0 + 60.0 * i, 60.0) for i, name in enumerate(names)]
    assert refused_code(lambda: manager.start_step("empty room", (0, 0.0), True)) == "training"
    assert refused_code(lambda: manager.start_test((0, 0.0), False)) == "stream"
    assert refused_code(manager.stop_test) == "idle"
    clips_before = manager.session.recorder.windows_recorded()

    # Stream time 5000 = Run test; parts start at 5010, 5070, ...; scored from 5020, 5080, ...
    mid = run_test(manager, until_s=5100.0)                       # into the 2nd part ("1 person sitting still")
    assert mid["test"]["status"] == "running" and mid["test"]["elapsed_s"] == pytest.approx(104.95)
    assert [p["status"] for p in mid["tests"]] == ["done", "recording", "pending", "pending", "pending"]
    assert part_of(mid, "empty room")["windows"] == 19                       # starts 5020 .. 5065
    assert mid["decide"]["problem"] == "The test is running; wait for it to end or stop it."
    assert refused_code(lambda: manager.use_candidate(lambda m, f: {})) == "busy"
    assert refused_code(manager.keep_current) == "busy"
    assert refused_code(lambda: manager.start_test((0, 5100.0), True)) == "busy"
    assert messages[-1] == {"type": "calibration", "session": mid}

    manager.on_window(cal_window(5102.5), 1)                                 # the stream restarted
    stopped = manager.session_json()
    assert stopped["test"]["status"] == "stopped" and "restarted" in stopped["test"]["error"]
    assert [p["status"] for p in stopped["tests"]] == ["done", "failed", "pending", "pending", "pending"]
    assert part_of(stopped, "1 person sitting still")["error"].startswith("Not finished: The stream restarted")
    assert stopped["decide"]["ok"] is True
    [(step, windows)] = manager.test_material()[2]                           # the done part still counts
    assert step.name == "empty room" and len(windows) == 19

    done = run_test(manager, pressed_s=9000.0)                               # a rerun starts from nothing
    assert done["test"]["status"] == "finished" and done["test"]["elapsed_s"] == 310.0
    assert [(p["status"], p["windows"], p["elapsed_s"]) for p in done["tests"]] == [("done", 19, 60.0)] * 5
    recorded = manager.test_material()[2]
    assert [(s.name, s.count) for s, _ in recorded] == [(n, c) for n, c in zip(names, [0, 1, 1, 2, 2])]
    assert all(w.start_s >= 9000.0 for _, ws in recorded for w in ws)
    assert manager.session.recorder.windows_recorded() == clips_before      # training clips untouched

    run_test(manager, pressed_s=12000.0, until_s=12050.0)
    manager.check_stream(False)                                              # the stream was lost
    lost = manager.session_json()
    assert lost["test"]["status"] == "stopped" and "lost" in lost["test"]["error"]
    assert [p["status"] for p in lost["tests"]] == ["failed"] + ["pending"] * 4
    run_test(manager, pressed_s=13000.0, until_s=13002.5)                    # still in the countdown
    assert manager.stop_test()["test"]["error"] == "You stopped the test."
    assert all(p["status"] == "pending" for p in manager.session_json()["tests"])


def test_skipped_situations_still_train_and_are_left_out_of_the_test(recording):
    manager, _ = recording
    record_step(manager, "empty room", 25)
    record_step(manager, "1 person walking", 12, seed=50)
    for name in ("1 person sitting still", "2 people sitting still", "2 people walking"):
        manager.skip_step(name)
    manager.finish(load_from)
    manager.wait_for_training(120)
    session = manager.session_json()
    assert session["stage"] == "trained", session["train_error"]
    assert manager.session.candidate_model.count_classes == [0, 1, 2]     # 2 people from the Room A windows
    assert [p["name"] for p in session["tests"]] == ["empty room", "1 person walking"]
    assert session["test"]["total_s"] == 130.0
    assert run_test(manager)["test"]["status"] == "finished"


def test_keep_or_cancel_deletes_the_trained_model(tmp_path):
    for leave in ("keep", "cancel"):
        places = tmp_path / leave
        manager = CalibrationManager(RECIPE_DIR, places)
        manager.start("kitchen", room_empty=True)
        trained(manager)
        assert (places / ".kitchen.new").is_dir()
        if leave == "keep":
            session = manager.keep_current()
            assert (session["stage"], session["outcome"], session["result"]) == ("done", "kept", None)
            assert refused_code(lambda: manager.use_candidate(lambda m, f: {})) == "stage"
        else:
            assert manager.cancel() is True and manager.session is None
        assert list(places.iterdir()) == []


def test_overwrite_happens_only_when_the_new_model_is_used(tmp_path, monkeypatch):
    place = tmp_path / "kitchen"
    place.mkdir()
    (place / "model_config.json").write_text("{}")
    (place / "old_file.txt").write_text("old")
    manager = CalibrationManager(RECIPE_DIR, tmp_path)

    def broken_save(*args, **kwargs):
        raise OSError("disk full")

    manager.start("kitchen", room_empty=True, overwrite=True)
    record_all(manager)
    monkeypatch.setattr("src.dashboard.calibration.save_adapted_model", broken_save)
    manager.finish(load_from)
    manager.wait_for_training(120)
    session = manager.session_json()
    assert session["stage"] == "recording" and session["train_error"] == "OSError: disk full"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["kitchen"]           # no staging folder left

    monkeypatch.undo()                                                         # retry with the clips kept
    manager.finish(load_from)
    manager.wait_for_training(120)
    assert manager.session_json()["stage"] == "trained"
    assert (place / "old_file.txt").exists()                                   # not replaced before "use"
    manager.use_candidate(lambda model, folder: {})
    assert not (place / "old_file.txt").exists() and OccupancyModel(place).config["place"] == "kitchen"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["kitchen"]


def test_a_place_that_appears_meanwhile_is_not_overwritten(recording, tmp_path):
    manager, _ = recording                                                     # a new place: no overwrite
    trained(manager)
    (tmp_path / "kitchen").mkdir()
    (tmp_path / "kitchen" / "model_config.json").write_text("{}")
    assert refused_code(lambda: manager.use_candidate(lambda m, f: {})) == "exists"
    assert manager.session_json()["stage"] == "trained" and (tmp_path / ".kitchen.new").is_dir()


def test_failed_load_and_failed_switch_can_be_retried(recording, tmp_path):
    manager, _ = recording
    record_all(manager)

    def failing_load(staging, final):
        raise ValueError("cannot load")

    manager.finish(failing_load)
    manager.wait_for_training(120)
    session = manager.session_json()
    assert session["stage"] == "recording" and session["train_error"] == "ValueError: cannot load"
    assert list(tmp_path.iterdir()) == []                                      # staging removed
    manager.finish(load_from)
    manager.wait_for_training(120)

    def failing_switch(model, folder):
        raise RuntimeError("engine gone")

    assert refused_code(lambda: manager.use_candidate(failing_switch)) == "use"
    assert manager.session_json()["stage"] == "trained"
    assert (tmp_path / "kitchen" / "model_config.json").is_file()              # already moved into place
    assert manager.use_candidate(lambda model, folder: {"label": "ok"})["outcome"] == "used"


def test_nothing_changes_while_training(recording):
    manager, _ = recording
    record_all(manager)
    release = threading.Event()

    def slow_load(staging, final):
        release.wait(60)
        return load_from(staging, final)

    manager.finish(slow_load)
    try:
        assert refused_code(manager.cancel) == "training"
        assert refused_code(lambda: manager.skip_step("2 people walking")) == "training"
        assert refused_code(lambda: manager.finish(no_load)) == "finish"
        assert refused_code(manager.keep_current) == "stage"
    finally:
        release.set()
    manager.wait_for_training(120)
    assert manager.session_json()["stage"] == "trained"


def test_engine_model_swap_is_checked(follows_model):
    engine = Engine(follows_model, ListSource([]), [].append)
    with pytest.raises(ValueError, match="count model classes"):
        engine.set_model(SimpleNamespace(count_classes=[0, 1]))
    assert engine.model is follows_model


@needs_build
def test_use_endpoint_puts_the_adapted_model_in_use(tmp_path):
    app = create_app(DEFAULT_MODEL_DIR, source=ListSource([]), places_dir=tmp_path)
    plain = TestClient(app)
    base = plain.get("/api/state").json()["model"]
    plain.post("/api/calibration/start", json={"place": "kitchen", "room_empty": True})
    reply = plain.post("/api/calibration/finish")
    assert reply.status_code == 409 and reply.json()["detail"]["code"] == "finish"
    assert plain.post("/api/calibration/use").json()["detail"]["code"] == "stage"
    record_all(app.state.calibration)
    assert plain.post("/api/calibration/finish").json()["session"]["stage"] == "training"
    app.state.calibration.wait_for_training(120)

    session = plain.get("/api/calibration").json()["session"]
    assert session["stage"] == "trained" and session["candidate"]["label"] == "Adapted: kitchen"
    assert session["candidate"]["path"].endswith("kitchen") and ".new" not in session["candidate"]["path"]
    assert plain.get("/api/state").json()["model"] == base                     # not in use yet
    session = plain.post("/api/calibration/use").json()["session"]
    assert session["stage"] == "done" and session["result"] == session["candidate"]
    state = plain.get("/api/state").json()
    assert state["model"] == session["result"]
    assert app.state.engine.model is app.state.model and app.state.model.needs_baseline
    assert plain.get("/api/history").json()["threshold"] == app.state.model.threshold
    reply = plain.post("/api/calibration/keep")
    assert reply.status_code == 409 and reply.json()["detail"]["code"] == "stage"
    assert plain.post("/api/calibration/cancel").json()["cancelled"] is True


# ---- feature 8b: current vs new model on the held-out test windows ----------------------------

class AnswerModel:
    """Fake model: a window is identified by its constant sample value, and answers[value] = (occupied, count)."""

    def __init__(self, answers, broken=()):
        self.answers, self.broken = answers, set(broken)

    def features_of(self, samples):
        value = float(samples[0, 0])
        if value in self.broken:
            raise ValueError("window profile is flat")
        return {"v": value}

    def predict_many(self, rows):
        return [Prediction(0.9 if o else 0.1, bool(o), c, (0.0, 0.0, 0.0))
                for o, c in (self.answers[r["v"]] for r in rows)]


def valued_window(value):
    return Window(segment=0, start_s=0.0, end_s=4.95, samples=np.full((100, 52), value, dtype=np.float32))


def test_comparison_metrics_by_hand():
    empty, one, two = ClipStep("empty room", 0, 60.0), ClipStep("1 person walking", 1, 60.0), \
        ClipStep("2 people walking", 2, 60.0)
    recorded = [(empty, [valued_window(v) for v in (1, 2, 3, 4, 11)]),
                (one, [valued_window(v) for v in (5, 6, 7, 8)]),
                (two, [valued_window(v) for v in (9, 10)])]
    # Current model: (occupied, count) per window; window 11 is left out because the new model cannot score it.
    current = AnswerModel({1: (0, 0), 2: (0, 0), 3: (1, 1), 4: (0, 0), 11: (0, 0),
                           5: (1, 1), 6: (1, 2), 7: (0, 0), 8: (1, 1), 9: (1, 2), 10: (1, 1)})
    perfect = AnswerModel({v: (int(c > 0), c) for c, vs in ((0, (1, 2, 3, 4)), (1, (5, 6, 7, 8)), (2, (9, 10)))
                           for v in vs}, broken={11})
    result = compare_models([Contender("current", "Room A (base)", current), Contender("new", "Adapted", perfect)],
                            recorded)
    assert (result["windows"], result["skipped"], result["counts_tested"]) == (10, 1, [0, 1, 2])
    cur, new = result["models"]
    # Presence: 1 of 6 occupied windows missed, 1 of 4 empty windows called occupied.
    assert cur["presence"]["missed"] == {"n": 1, "of": 6} and cur["presence"]["false_occupied"] == {"n": 1, "of": 4}
    assert cur["presence"]["balanced_accuracy"] == pytest.approx((5 / 6 + 3 / 4) / 2)
    # Count: rows true 0/1/2, columns predicted 0/1/2; F1 per class 0.75, 0.5, 0.5.
    assert cur["count"]["confusion"] == [[3, 1, 0], [1, 2, 1], [0, 1, 1]]
    assert cur["count"]["macro_f1"] == pytest.approx((0.75 + 0.5 + 0.5) / 3)
    assert new["presence"]["balanced_accuracy"] == 1.0 and new["count"]["macro_f1"] == 1.0
    assert [(s["name"], s["windows"], s["results"][0]) for s in result["steps"]] == [
        ("empty room", 4, {"presence_ok": 3, "count_ok": 3}),
        ("1 person walking", 4, {"presence_ok": 3, "count_ok": 2}),
        ("2 people walking", 2, {"presence_ok": 2, "count_ok": 1})]
    assert all(s["results"][1] == {"presence_ok": s["windows"], "count_ok": s["windows"]} for s in result["steps"])


def test_comparison_says_what_it_cannot_measure():
    model = AnswerModel({1: (0, 0), 2: (1, 1)})
    only_empty = compare_models([Contender("current", "A", model)],
                                [(ClipStep("empty room", 0, 60.0), [valued_window(1), valued_window(2)])])
    presence, count = only_empty["models"][0]["presence"], only_empty["models"][0]["count"]
    assert presence["balanced_accuracy"] is None and presence["missed"] == {"n": 0, "of": 0}
    assert presence["false_occupied"] == {"n": 1, "of": 2} and count["macro_f1"] is None
    nothing = compare_models([Contender("current", "A", model)], [])
    assert nothing["windows"] == 0 and nothing["models"][0]["presence"] is None and nothing["steps"] == []


@needs_build
def test_comparison_endpoint_scores_both_models_on_the_test_windows(tmp_path):
    app = create_app(DEFAULT_MODEL_DIR, source=ListSource([]), places_dir=tmp_path)
    plain = TestClient(app)
    reply = plain.get("/api/calibration/comparison")
    assert reply.status_code == 409 and reply.json()["detail"]["code"] == "session"
    plain.post("/api/calibration/start", json={"place": "kitchen", "room_empty": True})
    assert plain.get("/api/calibration/comparison").json()["detail"]["code"] == "stage"
    manager = app.state.calibration
    record_all(manager)
    plain.post("/api/calibration/finish")
    manager.wait_for_training(120)

    empty = plain.get("/api/calibration/comparison").json()["comparison"]
    assert empty["windows"] == 0 and [m["role"] for m in empty["models"]] == ["current", "new"]
    reply = plain.post("/api/calibration/test/start")
    assert reply.status_code == 409 and reply.json()["detail"]["code"] == "stream"   # engine not running
    assert plain.post("/api/calibration/test/stop").json()["detail"]["code"] == "idle"
    run_test(manager, until_s=5100.0)                                       # 2nd part still recording: left out
    result = plain.get("/api/calibration/comparison").json()["comparison"]
    assert (result["windows"], result["counts_tested"]) == (19, [0])
    assert [m["label"] for m in result["models"]] == ["Room A (base)", "Adapted: kitchen"]
    for m in result["models"]:
        assert m["presence"]["balanced_accuracy"] is None and m["presence"]["false_occupied"]["of"] == 19
        assert sum(map(sum, m["count"]["confusion"])) == 19
    stopped = plain.post("/api/calibration/test/stop").json()["session"]
    assert stopped["test"]["status"] == "stopped"
    assert app.state.model.needs_baseline is False                            # comparing changes nothing
