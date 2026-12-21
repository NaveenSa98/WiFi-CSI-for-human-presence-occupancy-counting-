"""Tests for src/dashboard/board_summary.py on session logs written by the real BoardLog."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest

from src.dashboard.board_log import BoardLog
from src.dashboard.board_summary import SummaryError, main, newest_log, report, summarize
from tests.test_board import state

ON = dict(st="ON", p=0.9, count_raw=1, count=1)


def write_log(tmp_path: Path) -> Path:
    """A session with every case. Times (PC, s) and the expected spans:

        1000-1007.5   OFF x3                        -> OFF 7.5
        1007.5, 1010  ON; then silent until 1030     -> ON 2.5 + 2.5 (one hop after 1010)
        1030          ON (seq 8: 2 lost)             -> ON 2.5
        1032.5        FAULT, board offline at 1050   -> FAULT 17.5
        1060          ON after a restart (seq 1)     -> ON 2.5 (log ends at 1070)
        1062          the same state re-sent         -> skipped
        1065          a rejected row; 1070 health    -> span 70 s, no data 35 s
    """
    log = BoardLog(tmp_path, now=datetime(2026, 12, 21, 12, 0, 0))
    rows = [
        (1000.0, "status", "online", None),
        (1000.0, "state", state(seq=1, uptime=100.0), None),
        (1002.5, "state", state(seq=2, uptime=102.5), None),
        (1005.0, "state", state(seq=3, uptime=105.0), None),
        (1007.5, "state", state(seq=4, uptime=107.5, **ON), None),
        (1010.0, "state", state(seq=5, uptime=110.0, **ON), None),
        (1030.0, "state", state(seq=8, uptime=130.0, **ON), None),
        (1032.5, "state", state(seq=9, uptime=132.5, st="FAULT", sensor="no_stream"), None),
        (1050.0, "status", "offline", None),
        (1060.0, "state", state(seq=1, uptime=3.0, **ON), None),
        (1062.0, "state", state(seq=1, uptime=3.0, **ON), None),
        (1065.0, "state", b"{bad", "not JSON"),
        (1070.0, "health", b'{"uptime_s": 13.0, "csi_router": 900, "rssi": -50}', None),
    ]
    for t, kind, payload, problem in rows:
        text = payload.decode() if isinstance(payload, bytes) else payload
        log.record(kind, t, text, problem)
    log.close()
    return log.path


def test_summary_totals(tmp_path: Path) -> None:
    s = summarize(write_log(tmp_path))
    assert s.span_s == pytest.approx(70.0)
    assert (s.off_s, s.on_s, s.fault_s) == pytest.approx((7.5, 10.0, 17.5))
    assert s.relay_on_s == pytest.approx(27.5) and s.no_data_s == pytest.approx(35.0)
    assert (s.switched_on, s.switched_off) == (1, 0)                 # ON -> FAULT -> ON keeps the relay ON
    assert (s.states, s.lost, s.resent, s.restarts, s.rejected, s.offline_events) == (8, 2, 1, 1, 1, 1)
    assert s.model_ids == ["roomA-0056b626"]


def test_report_and_command_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = write_log(tmp_path)
    text = report(summarize(path))
    assert "device (LED) ON" in text and "39.3 %" in text                 # 27.5 of 70 s
    assert newest_log(tmp_path) == path
    assert main([str(path)]) == 0
    assert "8 states, 2 lost" in capsys.readouterr().out


def test_bad_inputs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    other = tmp_path / "other.csv"
    other.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(SummaryError, match="not a board session log"):
        summarize(other)
    empty = BoardLog(tmp_path / "empty")
    empty.close()
    with pytest.raises(SummaryError, match="no messages"):
        summarize(empty.path)
    with pytest.raises(SummaryError, match="no board_"):
        newest_log(tmp_path / "nothing")
    assert main([str(tmp_path / "missing.csv")]) == 1
    assert "cannot read" in capsys.readouterr().err
