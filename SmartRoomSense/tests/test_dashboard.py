"""Tests for the dashboard server (src/dashboard), one block per dashboard feature."""
import asyncio
import csv
import itertools
import threading
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.collect.common import FIRMWARE_COLUMNS, TIMESTAMP_WRAP
from src.dashboard import sources
from src.dashboard.app import DEFAULT_MODEL_DIR, PROJECT_ROOT, PUBLIC_DIR, create_app, describe_model
from src.dashboard.engine import RESTART_GAP_S, Engine
from src.dashboard.hub import QUEUE_SIZE, Broadcaster
from src.dashboard.sources import STREAM_BREAK, ReplaySource, SerialSource
from src.realtime.parse import read_recording
from src.realtime.predict import OccupancyModel
from src.realtime.replay import replay_recording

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
        assert m == {"type": "window", "ts": 1_700_000_000_000, "p_occupied": p.p_occupied,
                     "occupied": p.occupied, "count": p.count, "count_proba": list(p.count_proba)}


@needs_data
def test_engine_restarts_after_esp32_reset(follows_model):
    a = first_packets(RECORDING, 3000)
    b = first_packets(RECORDING_2, 3000)
    b0 = b[0].timestamp_us
    b = [replace(p, timestamp_us=p.timestamp_us - b0 + 1_000) for p in b]   # counter restarted near 0
    gap_s = ((b[0].timestamp_us - a[-1].timestamp_us) % TIMESTAMP_WRAP) / 1e6
    assert gap_s > RESTART_GAP_S

    after_reset = run_engine(follows_model, ListSource(a + b))
    separate = run_engine(follows_model, ListSource(a + [STREAM_BREAK] + b))
    only_b = run_engine(follows_model, ListSource(b))
    assert after_reset == separate                       # same as two separate streams, each with warm-up
    assert len(only_b) > 0 and after_reset[-len(only_b):] == only_b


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
    assert state["source"] is None and state["last"] is None


@needs_build
@needs_data
def test_websocket_streams_windows():
    app = create_app(DEFAULT_MODEL_DIR, source=ReplaySource([RECORDING], speed=40, loop=True))
    with TestClient(app) as live_client:
        with live_client.websocket_connect("/ws") as ws:
            message = ws.receive_json()                  # first window after ~10 s of data = ~0.25 s here
        assert message["type"] == "window"
        assert set(message) == {"type", "ts", "p_occupied", "occupied", "count", "count_proba"}
        assert (message["count"] == 0) == (not message["occupied"])
        state = live_client.get("/api/state").json()
        assert state["source"].startswith("replay roomA_d2_s1_S1.csv")
        assert state["last"] is not None
    assert not app.state.engine._thread.is_alive()       # stopped with the server
