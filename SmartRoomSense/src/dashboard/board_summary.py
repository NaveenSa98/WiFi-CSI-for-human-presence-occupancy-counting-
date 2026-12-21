"""Summary of one board-mode session log (board_log.py): how long the device was ON, OFF and in FAULT.

    python -m src.dashboard.board_summary                      the newest log in logs/board
    python -m src.dashboard.board_summary logs/board/FILE.csv  a given log

Time spans follow the relay strip of the dashboard timeline (timeline.js deviceSpans), on the PC
receive times:
  - ON / OFF hold until the next state message; if the board was silent for more than GAP_S, a
    state holds for one window hop only (the rest is "no data").
  - FAULT is sent once and holds until the next state message, the board going offline, or the
    end of the log.
  - Re-sent states (same seq and uptime) are skipped; rejected rows are counted, not used.
"No data" is the logged time not covered by any state (broker or board down, dashboard started
before the board, ...). Only the relay is reported: no energy is measured.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from src.dashboard.app import BOARD_LOG_DIR
from src.dashboard.board import LOST_AFTER_S, WINDOW_PERIOD_S

GAP_S = LOST_AFTER_S          # as timeline.js GAP_MS
HOP_S = WINDOW_PERIOD_S


class SummaryError(ValueError):
    """The file is not a board session log or has nothing to summarise."""


@dataclass
class Summary:
    """Totals of one log (seconds unless stated)."""

    path: Path
    span_s: float = 0.0                     # first to last logged row
    on_s: float = 0.0                       # relay ON because the room was judged occupied
    fault_s: float = 0.0                    # relay ON by the fail-safe
    off_s: float = 0.0
    switched_on: int = 0                    # OFF -> ON/FAULT changes of the relay
    switched_off: int = 0
    states: int = 0                         # state messages used
    resent: int = 0
    lost: int = 0                           # seq numbers missing between consecutive states
    restarts: int = 0
    rejected: int = 0                       # rows the dashboard rejected (problem column set)
    offline_events: int = 0
    model_ids: list[str] = field(default_factory=list)

    @property
    def no_data_s(self) -> float:
        """Logged time without any known device state."""
        return max(0.0, self.span_s - self.on_s - self.fault_s - self.off_s)

    @property
    def relay_on_s(self) -> float:
        """Total relay ON time (occupied + FAULT)."""
        return self.on_s + self.fault_s


def _read(path: Path) -> list[dict[str, str]]:
    """Rows of a session log; SummaryError if it is not one."""
    try:
        with path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            needed = {"received_s", "kind", "problem", "payload"}
            if reader.fieldnames is None or not needed <= set(reader.fieldnames):
                raise SummaryError(f"{path} is not a board session log (missing columns {sorted(needed)})")
            return list(reader)
    except OSError as exc:
        raise SummaryError(f"cannot read {path}: {exc}") from exc


@dataclass(frozen=True)
class StateSpan:
    """One state message and the time it covers on the PC clock: [start, stop)."""

    start: float
    stop: float
    message: dict                           # the state payload as the board sent it

    @property
    def state(self) -> str:
        """ON, OFF or FAULT."""
        return self.message["state"]

    @property
    def relay_on(self) -> bool:
        """The relay is ON in ON and in FAULT (fail-safe)."""
        return self.message["device"] == "ON"


@dataclass
class Session:
    """A parsed log: the state messages used (in order), when the board went offline, and the totals."""

    summary: Summary
    states: list[tuple[float, dict]]
    offline_at: list[float]
    start: float
    end: float


def state_spans(session: Session) -> list[StateSpan]:
    """The time each state message covers (rules in the module docstring); spans never overlap."""
    spans = []
    states = session.states
    for i, (t, s) in enumerate(states):
        nxt = states[i + 1][0] if i + 1 < len(states) else None
        if s["state"] == "FAULT":
            stop = nxt if nxt is not None else session.end
            stop = min([stop] + [o for o in session.offline_at if t < o < stop])
        elif nxt is not None and nxt - t <= GAP_S:
            stop = nxt
        else:
            stop = min(t + HOP_S, session.end)
        spans.append(StateSpan(start=t, stop=max(t, stop), message=s))
    return spans


def summarize(path: Path) -> Summary:
    """Totals of the log at ``path``; raises SummaryError if it is unreadable or has no rows."""
    return read_session(path).summary


def read_session(path: Path) -> Session:
    """Parse the log at ``path`` and add up its totals; raises SummaryError if it is unreadable or empty."""
    rows = _read(path)
    if not rows:
        raise SummaryError(f"{path} has no messages")
    out = Summary(path=path)
    times = [float(r["received_s"]) for r in rows]
    start, end = min(times), max(times)
    out.span_s = end - start

    states: list[tuple[float, dict]] = []
    offline_at: list[float] = []
    prev: dict | None = None
    for row, t in zip(rows, times):
        if row["problem"]:
            out.rejected += 1
            continue
        if row["kind"] == "status":
            if row["payload"].strip() == "offline":
                out.offline_events += 1
                offline_at.append(t)
            continue
        if row["kind"] != "state":
            continue
        s = json.loads(row["payload"])
        if prev is not None:
            if s["seq"] == prev["seq"] and s["uptime_s"] == prev["uptime_s"]:
                out.resent += 1
                continue
            if s["seq"] > prev["seq"] and s["uptime_s"] >= prev["uptime_s"]:
                out.lost += s["seq"] - prev["seq"] - 1
            else:
                out.restarts += 1
        if s["model_id"] not in out.model_ids:
            out.model_ids.append(s["model_id"])
        states.append((t, s))
        prev = s
    out.states = len(states)
    session = Session(summary=out, states=states, offline_at=offline_at, start=start, end=end)

    spans = state_spans(session)
    for i, span in enumerate(spans):
        length = span.stop - span.start
        if span.state == "ON":
            out.on_s += length
        elif span.state == "FAULT":
            out.fault_s += length
        else:
            out.off_s += length
        if i > 0:
            was_on, is_on = spans[i - 1].relay_on, span.relay_on
            out.switched_on += (not was_on) and is_on
            out.switched_off += was_on and not is_on
    return session


def _clock(seconds: float) -> str:
    """'1 h 02 min 05 s' / '3 min 20 s' / '12.5 s'."""
    s = round(seconds)
    if s >= 3600:
        return f"{s // 3600} h {s % 3600 // 60:02d} min {s % 60:02d} s"
    if s >= 60:
        return f"{s // 60} min {s % 60:02d} s"
    return f"{seconds:.1f} s"


def report(s: Summary) -> str:
    """Human-readable summary."""
    def share(x: float) -> str:
        return f"{100 * x / s.span_s:5.1f} %" if s.span_s > 0 else "    – "

    rows = [
        ("log", f"{s.path}"),
        ("logged", f"{_clock(s.span_s)}   model {', '.join(s.model_ids) or '–'}"),
        ("device (LED) ON", f"{_clock(s.relay_on_s):>16}  {share(s.relay_on_s)}   "
                            f"(occupied {_clock(s.on_s)}, FAULT {_clock(s.fault_s)})"),
        ("device (LED) OFF", f"{_clock(s.off_s):>16}  {share(s.off_s)}"),
        ("no data", f"{_clock(s.no_data_s):>16}  {share(s.no_data_s)}"),
        ("switches", f"{s.switched_on} x ON, {s.switched_off} x OFF"),
        ("messages", f"{s.states} states, {s.lost} lost, {s.resent} re-sent, {s.restarts} board restarts, "
                     f"{s.rejected} rejected, {s.offline_events} offline"),
    ]
    width = max(len(label) for label, _ in rows) + 2
    return "\n".join(f"{label:<{width}}{value}" for label, value in rows)


def newest_log(log_dir: Path = BOARD_LOG_DIR) -> Path:
    """The most recently modified board_*.csv in ``log_dir``."""
    logs = sorted(log_dir.glob("board_*.csv"), key=lambda p: p.stat().st_mtime)
    if not logs:
        raise SummaryError(f"no board_*.csv in {log_dir}")
    return logs[-1]


def main(argv: Sequence[str] | None = None) -> int:
    """Command line entry point; returns the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("log", nargs="?", type=Path, help="session log (default: newest in logs/board)")
    args = parser.parse_args(argv)
    try:
        print(report(summarize(args.log or newest_log())))
    except SummaryError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
