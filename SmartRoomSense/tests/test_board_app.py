"""Board mode of the dashboard server (app.py) and its session log (board_log.py)."""

from __future__ import annotations

import csv
import time
from datetime import datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.dashboard.app import DEFAULT_MODEL_DIR, BoardSettings, board_model_id, create_app
from src.dashboard.board_log import COLUMNS, BoardLog
from src.dashboard.sources import ReplaySource
from src.deploy.export_selftest import model_id_from_header
from tests.test_board import PREFIX, REAL_STATE, state

NO_BROKER_PORT = 1          # nothing listens there: the bridge keeps retrying in the background


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ----------------------------------------------------------------------------- session log

def test_board_log_rows(tmp_path: Path) -> None:
    log = BoardLog(tmp_path / "logs", now=datetime(2026, 12, 21, 10, 30, 0))
    assert log.path.name == "board_20261221_103000.csv"
    t = datetime(2026, 12, 21, 10, 30, 5, 250000).timestamp()
    log.record("state", t, REAL_STATE.decode(), None)
    log.record("state", t + 2.5, state(seq=6, uptime=35.0, st="FAULT", sensor="no_stream").decode(), None)
    log.record("state", t + 3.0, "{broken", "not JSON (Expecting property name)")
    log.record("status", t + 4.0, "offline", None)
    log.close()
    log.record("status", t + 5.0, "online", None)                     # after close: ignored

    with log.path.open(encoding="utf-8") as f:
        assert f.readline().strip() == ",".join(COLUMNS)
    rows = read_rows(log.path)
    assert len(rows) == 4 and log.rows == 4
    ok, fault, bad, status = rows
    assert ok["received_at"] == "2026-12-21T10:30:05.250" and ok["received_s"] == f"{t:.3f}"
    assert (ok["kind"], ok["problem"], ok["seq"], ok["state"], ok["device"]) == ("state", "", "5", "OFF", "OFF")
    assert (ok["p_occupied"], ok["p_smooth"], ok["count"], ok["count_raw"], ok["uptime_s"]) == (
        "0.2929", "0.2414", "0", "0", "32.5")
    assert ok["payload"] == REAL_STATE.decode()
    assert (fault["state"], fault["device"], fault["p_occupied"], fault["count"]) == ("FAULT", "ON", "", "")
    assert bad["problem"].startswith("not JSON") and bad["seq"] == "" and bad["payload"] == "{broken"
    assert (status["kind"], status["payload"], status["state"]) == ("status", "offline", "")


def test_board_log_never_overwrites(tmp_path: Path) -> None:
    now = datetime(2026, 12, 21, 10, 30, 0)
    first, second = BoardLog(tmp_path, now=now), BoardLog(tmp_path, now=now)
    assert first.path != second.path and second.path.name == "board_20261221_103000_1.csv"
    first.close()
    second.close()


# ----------------------------------------------------------------------------- server

def board_app(tmp_path: Path, **kw):
    """Board-mode app without a broker; the model check is skipped unless asked for (it takes seconds)."""
    settings = BoardSettings(host="127.0.0.1", port=NO_BROKER_PORT, log_dir=tmp_path / "logs",
                             check_model=kw.pop("check_model", False), **kw)
    return create_app(DEFAULT_MODEL_DIR, board=settings)


def test_state_in_board_mode(tmp_path: Path) -> None:
    app = board_app(tmp_path)
    client = TestClient(app)                                          # no lifespan: the bridge is not started
    body = client.get("/api/state").json()
    assert body["mode"] == "board" and "MQTT 127.0.0.1:1" in body["source"]
    assert body["last"] is None and body["health"] is None
    assert body["device"]["type"] == "device" and body["device"]["state"] is None

    app.state.board.handle(f"{PREFIX}/state", state(seq=1, st="ON", p=0.9, count_raw=2, count=2,
                                                    proba=(0.1, 0.3, 0.6)))
    body = client.get("/api/state").json()
    assert body["last"]["count"] == 2 and body["device"]["state"] == "ON"
    history = client.get("/api/history").json()
    assert [(e["count"], e["p_occupied"]) for e in history["entries"]] == [(2, 0.9)]
    assert [(e["state"], e["device_on"]) for e in history["device"]] == [("ON", True)]
    app.state.board_log.close()
    rows = read_rows(app.state.board_log.path)
    assert [(r["kind"], r["seq"]) for r in rows] == [("state", "1")]


def test_pc_mode_reports_its_mode() -> None:
    app = create_app(DEFAULT_MODEL_DIR, source=ReplaySource([Path("data/raw/roomA_d1_s1/roomA_d1_s1_E1.csv")]))
    client = TestClient(app)                                          # not started: no windows yet
    body = client.get("/api/state").json()
    assert body["mode"] == "pc" and body["device"] is None
    assert client.get("/api/history").json()["device"] == []


def test_calibration_is_refused_in_board_mode(tmp_path: Path) -> None:
    client = TestClient(board_app(tmp_path))
    reply = client.post("/api/calibration/start", json={"place": "lab", "room_empty": True})
    assert reply.status_code == 503
    assert reply.json()["detail"]["code"] == "source" and "Board mode" in reply.json()["detail"]["message"]


def test_source_and_board_together_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not both"):
        create_app(DEFAULT_MODEL_DIR, source=ReplaySource([Path("data/raw/roomA_d1_s1/roomA_d1_s1_E1.csv")]),
                   board=BoardSettings(host="127.0.0.1", log_dir=None))


def test_bad_topic_prefix_leaves_no_open_log(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="topic prefix"):
        board_app(tmp_path, topic_prefix="smartroom/#")
    (path,) = (tmp_path / "logs").iterdir()
    path.rename(path.with_suffix(".old"))                             # Windows refuses this on an open file


def test_server_runs_and_stops_without_a_broker(tmp_path: Path) -> None:
    app = board_app(tmp_path)
    started = time.monotonic()
    with TestClient(app) as client:
        time.sleep(1.3)                                              # at least one health tick
        health = client.get("/api/state").json()["health"]
        assert health["state"] == "lost" and "not reachable" in health["detail"]
    assert time.monotonic() - started < 6, "shutdown waited on the broker"
    app.state.board_log.record("status", time.time(), "online", None)   # closed at shutdown: ignored
    assert app.state.board_log.rows == 0


def test_pc_model_folder_has_the_flashed_model_id() -> None:
    """The model check compares like with like: models/roomA's id is the one built into the firmware."""
    assert board_model_id(DEFAULT_MODEL_DIR) == model_id_from_header()


def test_unexportable_model_folder_skips_the_check(tmp_path: Path) -> None:
    assert board_model_id(tmp_path) is None
