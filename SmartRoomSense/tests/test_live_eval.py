"""Tests for the Stage 7 tools: the marker recorder and the live evaluation (src/evaluation).

Board logs are written with the real BoardLog and marker files with the real MarkerFile, so the tests
read exactly what the live runs will produce. Expected numbers are worked out by hand in the comments.
"""

from __future__ import annotations

import csv
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from src.dashboard.board_log import BoardLog
from src.evaluation import live_eval as le
from src.evaluation import markers as mk
from src.realtime.decision import DecisionConfig
from tests.test_board import state

# Fixed settings for the hand-worked numbers (not the board's file, which may change):
# hold allowance = 120 s + 8 x 2.5 s + 5 s = 145 s; presence threshold 0.5.
CFG = DecisionConfig(smooth_windows=8, on_threshold=0.6, off_threshold=0.4, on_windows=3, off_hold_s=120.0)
THR = 0.5


# ---------------------------------------------------------------- helpers

def write_board(tmp_path: Path, plan: list[tuple[float, str, bool]], skip: tuple[float, float] = (0, 0),
                reboot_at: float | None = None) -> Path:
    """Board log with one state per (time, relay state, model says occupied).

    As in the firmware, "presence" is the relay decision (state ON) and the model's own output is
    p_occupied (0.9 or 0.2). seq counts every planned message, so the messages in [skip[0], skip[1])
    are 'lost' on the way. From reboot_at on, seq and uptime start again (the board restarted).
    """
    log = BoardLog(tmp_path / "board", now=datetime(2026, 12, 21, 15, 0, 0))
    for seq, (t, st, occupied) in enumerate(plan, start=1):
        if skip[0] <= t < skip[1]:
            continue
        uptime = t - 900.0
        if reboot_at is not None and t >= reboot_at:
            seq = sum(1 for x, _, _ in plan if reboot_at <= x <= t)
            uptime = t - reboot_at + 8.0
        people = int(occupied)
        payload = state(seq=seq, uptime=uptime, st=st, p=0.9 if occupied else 0.2,
                        count_raw=people, count=people).decode()
        log.record("state", t, payload, None)
    log.close()
    return log.path


def write_markers(tmp_path: Path, label: str, rows: list[tuple[float, str, int | None]]) -> Path:
    """Marker file with the real writer (start/change/stop rows)."""
    f = mk.MarkerFile(tmp_path / "markers", label, datetime(2026, 12, 21, 15, 0, 0))
    for t, event, people in rows:
        f.write(t, event, people)
    f.close()
    return f.path


def grid(t0: float, t1: float) -> np.ndarray:
    """Message times every 2.5 s in [t0, t1]."""
    return np.arange(t0, t1 + 1e-9, 2.5)


def segment_a(tmp_path: Path) -> tuple[Path, Path]:
    """Segment A [1000, 1500): empty, entry at 1100, exit at 1300.
    Relay ON for [1115, 1430): 15 s to switch ON, 130 s to switch OFF (inside the 145 s allowance).
    The model says 'occupied' for windows in [1105, 1310)."""
    plan = [(float(t), "ON" if 1115 <= t < 1430 else "OFF", bool(1105 <= t < 1310)) for t in grid(990, 1510)]
    board = write_board(tmp_path, plan)
    marks = write_markers(tmp_path, "A_walk", [(1000.0, "start", 0), (1100.0, "change", 1),
                                               (1300.0, "change", 0), (1500.0, "stop", None)])
    return board, marks


def segment_b_plan() -> list[tuple[float, str, bool]]:
    """Relay for segment B: ON to 2030, OFF [2030, 2040) (false OFF), ON [2040, 2380), OFF to 2450,
    ON [2450, 2475) (false ON), then OFF. Presence follows the relay."""
    def st(t: float) -> str:
        on = t < 2030 or 2040 <= t < 2380 or 2450 <= t < 2475
        return "ON" if on else "OFF"
    return [(float(t), st(t), st(t) == "ON") for t in grid(1990, 2610)]


# ---------------------------------------------------------------- marker tool

def test_marker_tool_records_changes_and_stop(tmp_path: Path) -> None:
    keys = iter(["1", "1", "x", "2", "0", "q", "1"])
    # the clock is read at the start, for each 0/1/2 key (also the repeated "1") and at the stop;
    # "x" is ignored before the clock is read, and nothing after "q" is read
    times = iter([100.0, 105.0, 107.0, 120.0, 130.0, 140.0])
    out: list[str] = []
    path = mk.run("S4_two", 0, tmp_path, read_key=lambda: next(keys), clock=lambda: next(times), echo=out.append)
    with path.open(newline="", encoding="utf-8") as f:
        rows = [(r["event"], r["people"], float(r["marked_s"])) for r in csv.DictReader(f)]
    # start 0, change 1 (the second "1" and "x" are not recorded), change 2, change 0, stop
    assert rows == [("start", "0", 100.0), ("change", "1", 105.0), ("change", "2", 120.0),
                    ("change", "0", 130.0), ("stop", "", 140.0)]
    assert any("not recorded" in line for line in out) and any("ignored" in line for line in out)
    seg = le.read_markers(path)
    assert seg.label == "S4_two" and seg.stopped and (seg.start, seg.stop) == (100.0, 140.0)
    assert seg.people_at(119.9) == 1 and seg.people_at(120.0) == 2
    assert seg.marker_times("entry") == [105.0] and seg.marker_times("exit") == [130.0]


def test_marker_tool_stops_at_end_of_input_and_ctrl_c(tmp_path: Path) -> None:
    def eof() -> str:
        raise EOFError
    path = mk.run("eof", 1, tmp_path, read_key=eof, clock=iter([1.0, 2.0]).__next__, echo=lambda s: None)
    assert path.read_text(encoding="utf-8").splitlines()[-1].split(",")[2] == "stop"

    def ctrl_c() -> str:
        raise KeyboardInterrupt
    path = mk.run("ctrl_c", 0, tmp_path, read_key=ctrl_c, clock=iter([1.0, 2.0]).__next__, echo=lambda s: None)
    assert le.read_markers(path).stopped


@pytest.mark.parametrize("label,people", [("bad label", 0), ("ok", 3)])
def test_marker_tool_refuses_bad_arguments(tmp_path: Path, label: str, people: int) -> None:
    with pytest.raises(mk.MarkerError):
        mk.run(label, people, tmp_path, read_key=lambda: "q", echo=lambda s: None)


def test_read_markers_rejects_bad_files(tmp_path: Path) -> None:
    bad = tmp_path / "markers_x_20261221_150000.csv"
    bad.write_text("marked_at,marked_s,event,people\nx,10,change,1\n", encoding="utf-8")
    with pytest.raises(le.EvalError, match="start"):
        le.read_markers(bad)
    back = write_markers(tmp_path, "back", [(10.0, "start", 0), (5.0, "change", 1)])
    with pytest.raises(le.EvalError, match="backwards"):
        le.read_markers(back)
    three = write_markers(tmp_path, "three", [(10.0, "start", 0), (12.0, "change", 3)])
    with pytest.raises(le.EvalError, match="0, 1 or 2"):
        le.read_markers(three)
    open_end = write_markers(tmp_path, "open", [(10.0, "start", 0), (30.0, "change", 1)])
    seg = le.read_markers(open_end)
    assert not seg.stopped and seg.stop == 30.0


# ---------------------------------------------------------------- evaluation

def test_hold_allowance_and_model_settings() -> None:
    # off_hold 120 s + 8 smoothing windows x 2.5 s + one 5 s window
    assert le.hold_allowance_s(CFG) == pytest.approx(145.0)
    board = le.load_decision()
    assert le.hold_allowance_s(board) == pytest.approx(board.off_hold_s + board.smooth_windows * 2.5 + 5.0)
    assert le.load_threshold() == pytest.approx(0.5)
    assert le.decision_file(le.MODEL_DIR) == le.DECISION_FILE


def test_settings_of_a_place_folder(tmp_path: Path) -> None:
    # a place folder has no decision file of its own: Room A's is used; a bad threshold is refused
    assert le.decision_file(tmp_path) == le.DECISION_FILE
    (tmp_path / "model_config.json").write_text('{"presence": {"threshold": 0.45}}', encoding="utf-8")
    assert le.load_threshold(tmp_path) == pytest.approx(0.45)
    (tmp_path / "model_config.json").write_text('{"presence": {"threshold": 1.5}}', encoding="utf-8")
    with pytest.raises(le.EvalError):
        le.load_threshold(tmp_path)
    with pytest.raises(le.EvalError):
        le.load_threshold(tmp_path / "missing")


def test_segment_a_normal_entry_and_exit(tmp_path: Path) -> None:
    board_path, marks = segment_a(tmp_path)
    summary, events, windows = le.evaluate([le.read_markers(marks)], le.read_board([board_path]), CFG, THR)
    m = summary.iloc[0]
    # empty [1000,1100) OFF 100 | occupied [1100,1300): OFF 15 then ON 185 | empty [1300,1500): ON 130, OFF 70
    assert m["known_min"] * 60 == pytest.approx(500) and m["no_data_min"] == 0
    assert m["occupied_min"] * 60 == pytest.approx(200) and m["empty_min"] * 60 == pytest.approx(300)
    assert m["relay_on_min"] * 60 == pytest.approx(315)
    assert m["on_time_saving_share"] == pytest.approx(185 / 500) and m["ideal_saving_share"] == pytest.approx(0.6)
    assert m["wasted_hold_min"] * 60 == pytest.approx(130) and m["wasted_late_off_min"] == 0
    assert m["wasted_false_on_min"] == 0 and m["wasted_on_share"] == pytest.approx(130 / 300)
    assert m["missed_on_delay_min"] * 60 == pytest.approx(15) and m["missed_on_share"] == pytest.approx(0.075)
    assert (m["entries"], m["median_time_to_on_s"], m["exits"], m["median_time_to_off_s"]) == (1, 15.0, 1, 130.0)
    assert (m["false_on"], m["false_off"], m["switches"], m["lost_messages"]) == (0, 0, 2, 0)
    # windows: received in [1007.5, 1497.5] = 197, minus 3 near each marker = 191; the one wrong is
    # 1307.5 (the model still says occupied 7.5 s after the exit)
    assert m["windows_scored"] == 191
    assert m["presence_accuracy"] == pytest.approx(190 / 191) and m["count_accuracy_raw"] == pytest.approx(190 / 191)
    # the relay decision is wrong while occupied but still OFF (1107.5, 1110, 1112.5: 3) and while
    # empty but held ON (1307.5 ... 1427.5: 49): 191 - 52 = 139 right
    assert m["decision_accuracy"] == pytest.approx(139 / 191)
    assert (m["board_restarts"], m["restart_offs"], m["exits_not_off_before_return"]) == (0, 0, 0)
    assert list(events["outcome"]) == ["detected", "switched_off"] and len(windows) == 191
    assert m["model_id"] == "roomA-0056b626"


def test_segment_b_false_events_hold_and_gaps(tmp_path: Path) -> None:
    # messages in [2500, 2520) never arrive: 8 lost, 20 s without data
    board_path = write_board(tmp_path, segment_b_plan(), skip=(2500.0, 2520.0))
    marks = write_markers(tmp_path, "B_hard", [(2000.0, "start", 1), (2050.0, "change", 0),
                                               (2100.0, "change", 1), (2150.0, "change", 0),
                                               (2600.0, "stop", None)])
    summary, events, _ = le.evaluate([le.read_markers(marks)], le.read_board([board_path]), CFG, THR)
    m = summary.iloc[0]
    # occupied [2000,2050): ON 30, false OFF 10, ON 10 | empty [2050,2100): ON 50 (hold; re-entered)
    # occupied [2100,2150): ON 50 (already ON) | empty [2150,2600): ON 230 = hold 145 + late 85,
    # OFF 70, false ON 25, OFF 25, no data 20, OFF 80
    assert m["no_data_min"] * 60 == pytest.approx(20) and m["known_min"] * 60 == pytest.approx(580)
    assert m["occupied_min"] * 60 == pytest.approx(100) and m["missed_false_off_min"] * 60 == pytest.approx(10)
    assert m["wasted_hold_min"] * 60 == pytest.approx(195) and m["wasted_late_off_min"] * 60 == pytest.approx(85)
    assert m["wasted_false_on_min"] * 60 == pytest.approx(25)
    assert m["empty_min"] * 60 == pytest.approx(480) and m["relay_on_min"] * 60 == pytest.approx(395)
    assert (m["false_on"], m["false_off"], m["switches"]) == (1, 1, 5)
    assert m["false_on_per_hour"] == pytest.approx(1 / (480 / 3600))
    assert m["false_off_per_hour"] == pytest.approx(1 / (100 / 3600))
    assert (m["entries"], m["median_time_to_on_s"]) == (1, 0.0)
    assert (m["exits"], m["exits_re_entered"], m["median_time_to_off_s"]) == (2, 1, 230.0)
    assert (m["lost_messages"], m["board_restarts"]) == (8, 0)
    assert list(events["outcome"]) == ["re_entered", "already_on", "switched_off"]


def test_pooled_row_and_cut_events(tmp_path: Path) -> None:
    board_a, marks_a = segment_a(tmp_path)
    board_b = write_board(tmp_path / "b", segment_b_plan())
    # B: exit at 2350 (relay OFF at 2380: 30 s), false ON [2450, 2475), then an entry at 2480 and the
    # segment stopped 5 s later, before the relay could react: that entry is cut off, not missed
    marks_b = write_markers(tmp_path, "B_cut", [(2000.0, "start", 1), (2350.0, "change", 0),
                                                (2480.0, "change", 1), (2485.0, "stop", None)])
    summary, events, _ = le.evaluate([le.read_markers(marks_a), le.read_markers(marks_b)],
                                     le.read_board([board_a, board_b]), CFG, THR)
    a, b, total = summary.iloc[0], summary.iloc[1], summary.iloc[2]
    assert (b["events_cut_by_segment_end"], b["entries"], b["entries_not_detected"]) == (1, 0, 0)
    assert (b["exits"], b["median_time_to_off_s"], b["false_on"]) == (1, 30.0, 1)
    assert b["wasted_hold_min"] * 60 == pytest.approx(30) and b["wasted_false_on_min"] * 60 == pytest.approx(25)
    assert events.iloc[-1]["outcome"] == "segment_end"
    assert total["segment"] == "all" and total["known_min"] == pytest.approx(a["known_min"] + b["known_min"])
    assert (total["entries"], total["exits"], total["false_on"]) == (1, 2, 1)
    assert total["median_time_to_off_s"] == pytest.approx(80.0)          # median of 130 and 30
    assert total["wasted_hold_min"] == pytest.approx(a["wasted_hold_min"] + b["wasted_hold_min"])


def test_no_board_data_gives_nan_shares(tmp_path: Path) -> None:
    board_path, _ = segment_a(tmp_path)
    marks = write_markers(tmp_path, "later", [(5000.0, "start", 0), (5100.0, "stop", None)])
    summary, _, _ = le.evaluate([le.read_markers(marks)], le.read_board([board_path]), CFG, THR)
    m = summary.iloc[0]
    assert m["no_data_min"] * 60 == pytest.approx(100) and math.isnan(m["on_time_saving_share"])


def test_main_writes_tables_and_figures(tmp_path: Path, capsys) -> None:
    board_path, marks = segment_a(tmp_path)
    tables, figures = tmp_path / "tables", tmp_path / "figures"
    code = le.main(["--name", "t", "--board", str(board_path), "--markers", str(marks), str(marks),
                    "--tables", str(tables), "--figures", str(figures)])
    assert code == 0
    for kind in ("summary", "events", "windows"):
        assert (tables / f"live_t_{kind}.csv").is_file()
    # the same file twice: labels made unique, two figures
    assert {p.name for p in figures.iterdir()} == {"live_t_A_walk.png", "live_t_A_walk_2.png"}
    allowance = le.hold_allowance_s(le.load_decision())
    assert f"hold allowance {allowance:.0f} s; presence threshold 0.5" in capsys.readouterr().out
    assert le.main(["--name", "t", "--board", str(tmp_path / "missing.csv"), "--markers", str(marks)]) == 1


def test_late_return_and_restart_off(tmp_path: Path) -> None:
    # Segment C [3000, 3400): 1 person, exit 3050, back 3250, exit 3300. The relay stays ON to the
    # end of 3317.5's span; messages in [3320, 3340) are missing because the board restarted (brownout)
    # and it comes back OFF at 3340 with seq 1.
    plan = [(float(t), "ON" if t < 3340 else "OFF", bool(t < 3060 or 3255 <= t < 3310)) for t in grid(2990, 3410)]
    board_path = write_board(tmp_path, plan, skip=(3320.0, 3340.0), reboot_at=3340.0)
    marks = write_markers(tmp_path, "C_restart", [(3000.0, "start", 1), (3050.0, "change", 0),
                                                  (3250.0, "change", 1), (3300.0, "change", 0),
                                                  (3400.0, "stop", None)])
    board = le.read_board([board_path])
    assert board.restart_times == [3340.0]
    summary, events, _ = le.evaluate([le.read_markers(marks)], board, CFG, THR)
    m = summary.iloc[0]
    # empty [3050,3250): ON 200 = hold 145 + late 55, never OFF -> not off before the return
    # empty [3300,3400): ON [3300,3320) 20 (hold; 3317.5's span lasts one 2.5 s step), no data 20,
    # OFF 60 (from the restart, not a decision)
    assert m["wasted_hold_min"] * 60 == pytest.approx(165) and m["wasted_late_off_min"] * 60 == pytest.approx(55)
    assert m["no_data_min"] * 60 == pytest.approx(20) and m["empty_min"] * 60 == pytest.approx(280)
    assert list(events["outcome"]) == ["not_off_before_return", "already_on", "restart_off"]
    assert events.iloc[-1]["delay_s"] == pytest.approx(40.0)
    assert (m["exits"], m["exits_re_entered"], m["exits_not_off_before_return"]) == (2, 1, 1)
    assert math.isnan(m["median_time_to_off_s"])                # no exit switched OFF by decision
    assert (m["board_restarts"], m["restart_offs"], m["switches"], m["false_off"]) == (1, 1, 1, 0)
    assert m["lost_messages"] == 0                               # a restart is not counted as loss


def test_gap_inside_the_hold_is_not_a_false_on(tmp_path: Path) -> None:
    # Segment A, but the board sent no window in [1350, 1365) while the relay held ON after the exit
    # (as in the second dry run). 1347.5's span lasts one 2.5 s step -> no data [1350, 1365); the relay
    # is ON on both sides, so all ON time after the exit is still the hold: 130 - 15 = 115 s
    plan = [(float(t), "ON" if 1115 <= t < 1430 else "OFF", bool(1105 <= t < 1310)) for t in grid(990, 1510)]
    board_path = write_board(tmp_path, plan, skip=(1350.0, 1365.0))
    marks = write_markers(tmp_path, "A_gap", [(1000.0, "start", 0), (1100.0, "change", 1),
                                              (1300.0, "change", 0), (1500.0, "stop", None)])
    summary, events, _ = le.evaluate([le.read_markers(marks)], le.read_board([board_path]), CFG, THR)
    m = summary.iloc[0]
    assert m["no_data_min"] * 60 == pytest.approx(15) and m["wasted_hold_min"] * 60 == pytest.approx(115)
    assert m["wasted_false_on_min"] == 0 and m["wasted_late_off_min"] == 0
    assert (m["false_on"], m["switches"], m["lost_messages"]) == (0, 2, 6)
    assert list(events["outcome"]) == ["detected", "switched_off"] and events.iloc[-1]["delay_s"] == 130.0
