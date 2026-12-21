"""Evaluate live runs of the board: board session log(s) + ground-truth marker files.

    python -m src.evaluation.live_eval --name roomA_base \
        --board logs/board/board_20261221_150000.csv --markers logs/markers/markers_S*.csv \
        [--model-dir models/roomA]

Inputs (both on the PC wall clock, so they line up as they are):
  - board session logs written by the dashboard in --mqtt mode (src/dashboard/board_log.py). The relay
    timeline is built exactly as for the dashboard and board_summary (board_summary.state_spans).
  - marker files (src/evaluation/markers.py), one per segment: who was in the room, and when.

The time of each segment is cut at every marker and every relay change; each piece is either
  occupied (1 or 2 people)                       or   empty
  - relay ON                     (right)              - relay OFF                (avoided ON-time)
  - OFF before it first switched ON (on_delay)        - ON from the exit while it waits to switch OFF, up
  - OFF and never ON in this period (undetected)        to HOLD_ALLOWANCE_S (hold: the designed hold)
  - OFF after it had been ON (false_off)              - that same ON beyond the allowance (late_off)
                                                      - any other ON (false_on)
  - no state known (no_data, also counted on its own; it is in neither share)
An empty segment that starts with the relay ON (carried over from before) is treated like an exit
at the segment start. A gap without data inside that ON stretch (relay ON on both sides, no restart)
does not end it: the gap is no_data, and the ON after it is still the hold.
HOLD_ALLOWANCE_S = off_hold_s + smooth_windows x 2.5 s + one 5 s window (the Room A decision settings,
which every model on the board uses): the longest an exit should keep the relay ON by design.

Events and rates:
  - time to ON for each entry (a 0 -> 1/2 marker): relay ON at the entry = 0 s (still ON from the hold).
  - time to OFF for each exit (a 1/2 -> 0 marker). If people came back before it switched OFF, the exit is
    "re_entered" when the relay was still inside the hold allowance, else "not_off_before_return" (it
    stayed ON past the allowance). An OFF caused by a board restart (the board always boots OFF) is
    "restart_off": it is not a decision, so it is left out of the time to OFF and of the false OFFs, and
    counted on its own. A restart is a state message whose seq or uptime does not follow on.
  - false ON: relay switched ON while the room was empty (no entry marker within MARK_TOL_S after it);
    false OFF: relay switched OFF while people were in (no exit marker within MARK_TOL_S before it).
    Per empty hour and per occupied hour, as in src/realtime/decision_replay.py.
  - window accuracy: every state message whose 5 s window lies inside one marker interval (with
    GUARD_S on both sides for the key-press delay), against the truth:
      presence_accuracy: the model's own window decision, p_occupied >= the presence threshold of the
                         model folder (--model-dir);
      decision_accuracy: the relay decision the board publishes as "presence" (it includes the
                         designed hold after an exit, so it is lower by design);
      count_accuracy_raw / _vote: the model's count (it follows presence) / the board's majority vote.
The relay is ON in FAULT as well (fail-safe); FAULT time is also reported on its own.
No thresholds are tuned here: the runs are scored as they are.

Outputs: reports/tables/live_<name>_summary.csv (one row per segment + "all"), live_<name>_events.csv,
live_<name>_windows.csv, and one figure per segment in reports/figures/live_<name>_<label>.png.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
import re
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.collect.common import PROJECT_ROOT
from src.dashboard.board_summary import StateSpan, SummaryError, read_session, state_spans
from src.realtime.decision import DecisionConfig
from src.realtime.stream import FS_OUT, STEP_SAMPLES, WINDOW_SAMPLES

STEP_S = STEP_SAMPLES / FS_OUT                 # 2.5 s between windows
WINDOW_S = WINDOW_SAMPLES / FS_OUT             # 5 s of signal per window
MARK_TOL_S = 3.0                               # a key press may come this late after the door
GUARD_S = 2.0                                  # windows this close to a marker are not scored
MODEL_DIR = PROJECT_ROOT / "models" / "roomA"
DECISION_FILE = MODEL_DIR / "decision_config.json"
TABLES_DIR = PROJECT_ROOT / "reports" / "tables"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
MARKER_NAME_RE = re.compile(r"^markers_(.+)_\d{8}_\d{6}(?:_\d+)?$")     # markers.py file names


class EvalError(ValueError):
    """A marker file or board log cannot be used."""


def decision_file(model_dir: Path) -> Path:
    """The decision settings of a model folder: its own file, else Room A's (as src/deploy/export_model.py)."""
    own = Path(model_dir) / DECISION_FILE.name
    return own if own.exists() else DECISION_FILE


def load_decision(path: Path = DECISION_FILE) -> DecisionConfig:
    """The decision settings the board runs with."""
    try:
        return DecisionConfig(**json.loads(path.read_text(encoding="utf-8"))["config"])
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise EvalError(f"cannot read the decision settings {path}: {exc!r}") from exc


def load_threshold(model_dir: Path = MODEL_DIR) -> float:
    """The presence threshold of a model folder (model_config.json: presence.threshold)."""
    path = Path(model_dir) / "model_config.json"
    try:
        threshold = float(json.loads(path.read_text(encoding="utf-8"))["presence"]["threshold"])
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise EvalError(f"cannot read the presence threshold from {path}: {exc!r}") from exc
    if not 0.0 < threshold < 1.0:
        raise EvalError(f"{path}: presence threshold must be between 0 and 1, got {threshold}")
    return threshold


def hold_allowance_s(config: DecisionConfig) -> float:
    """Longest designed ON time after an exit: smoothing catches up, then the hold, plus one window."""
    return config.off_hold_s + config.smooth_windows * STEP_S + WINDOW_S


# ----------------------------------------------------------------------------- ground truth

@dataclass(frozen=True)
class Segment:
    """One marker file: people in the room over [start, stop)."""

    label: str
    path: Path
    start: float
    stop: float
    changes: tuple[tuple[float, int], ...]      # (time, people from then on), first = start
    stopped: bool                               # False: no stop row (tool killed); stop = last row

    def people_at(self, t: float) -> int:
        """People in the room at time t (start <= t < stop)."""
        times = [c[0] for c in self.changes]
        i = bisect.bisect_right(times, t) - 1
        return self.changes[max(i, 0)][1]

    def marker_times(self, kind: str) -> list[float]:
        """Times of entries ("entry": 0 -> people) or exits ("exit": people -> 0) inside the segment."""
        out = []
        for (_, before), (t, after) in zip(self.changes, self.changes[1:]):
            if kind == "entry" and before == 0 < after or kind == "exit" and before > 0 == after:
                out.append(t)
        return out


def read_markers(path: Path) -> Segment:
    """Parse and check one marker file; EvalError if it is not a usable one."""
    try:
        with path.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    except OSError as exc:
        raise EvalError(f"cannot read {path}: {exc}") from exc
    if not rows or rows[0].get("event") != "start":
        raise EvalError(f"{path}: not a marker file (first row must be the start)")
    named = MARKER_NAME_RE.match(path.stem)
    label = named.group(1) if named else path.stem
    try:
        changes: list[tuple[float, int]] = []
        stop, stopped = None, False
        for row in rows:
            t = float(row["marked_s"])
            if changes and t < changes[-1][0]:
                raise EvalError(f"{path}: times go backwards at {row['marked_at']}")
            if row["event"] == "stop":
                stop, stopped = t, True
                break
            people = int(row["people"])
            if people not in (0, 1, 2):
                raise EvalError(f"{path}: people must be 0, 1 or 2, got {people}")
            changes.append((t, people))
    except (KeyError, ValueError) as exc:
        if isinstance(exc, EvalError):
            raise
        raise EvalError(f"{path}: bad row: {exc!r}") from exc
    if stop is None:
        stop = changes[-1][0]
    if stop <= changes[0][0]:
        raise EvalError(f"{path}: the segment has no length")
    return Segment(label=label, path=path, start=changes[0][0], stop=stop, changes=tuple(changes),
                   stopped=stopped)


# ----------------------------------------------------------------------------- board timeline

@dataclass
class Board:
    """The relay timeline and the state messages of one or more session logs."""

    spans: list[StateSpan]                      # sorted, not overlapping
    offline_at: list[float]
    _starts: list[float] = field(init=False, repr=False)
    _restarts: frozenset[float] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Index the span starts and find the first message after each board restart."""
        self._starts = [s.start for s in self.spans]
        self._restarts = frozenset(cur.start for prev, cur in zip(self.spans, self.spans[1:])
                                   if not follows_on(prev.message, cur.message))

    @property
    def restart_times(self) -> list[float]:
        """Times of the first state message after each board restart, in order."""
        return sorted(self._restarts)

    def is_restart(self, t: float) -> bool:
        """True if a span starts at t with the first message after a board restart."""
        return t in self._restarts

    def span_at(self, t: float) -> StateSpan | None:
        """The span covering time t, or None (no data)."""
        i = bisect.bisect_right(self._starts, t) - 1
        if i >= 0 and self.spans[i].start <= t < self.spans[i].stop:
            return self.spans[i]
        return None


def follows_on(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """True if state message b comes from the same board run as the earlier message a."""
    return b["seq"] > a["seq"] and b["uptime_s"] >= a["uptime_s"]


def read_board(paths: Sequence[Path]) -> Board:
    """Spans of every log, merged in time order; a span is cut where the next one starts."""
    spans: list[StateSpan] = []
    offline: list[float] = []
    for path in paths:
        try:
            session = read_session(path)
        except SummaryError as exc:
            raise EvalError(str(exc)) from exc
        spans += state_spans(session)
        offline += session.offline_at
    spans.sort(key=lambda s: s.start)
    for i in range(len(spans) - 1):
        if spans[i].stop > spans[i + 1].start:
            spans[i] = replace(spans[i], stop=spans[i + 1].start)
    if not spans:
        raise EvalError("the board logs contain no state messages")
    return Board(spans=spans, offline_at=sorted(offline))


# ----------------------------------------------------------------------------- scoring

@dataclass
class Tally:
    """Sums for one or more segments (seconds unless stated); metrics() turns them into rates."""

    duration_s: float = 0.0
    no_data_s: float = 0.0
    occ_on_s: float = 0.0
    occ_on_delay_s: float = 0.0
    occ_undetected_s: float = 0.0
    occ_false_off_s: float = 0.0
    empty_off_s: float = 0.0
    empty_hold_s: float = 0.0
    empty_late_off_s: float = 0.0
    empty_false_on_s: float = 0.0
    fault_s: float = 0.0
    false_on: int = 0
    false_off: int = 0
    switches: int = 0
    lost: int = 0
    restarts: int = 0
    offline: int = 0
    windows: int = 0
    presence_right: int = 0
    decision_right: int = 0
    count_raw_right: int = 0
    count_vote_right: int = 0
    time_to_on: list[float] = field(default_factory=list)     # detected entries
    not_detected: int = 0                                     # entries never switched ON
    time_to_off: list[float] = field(default_factory=list)    # exits that switched OFF
    re_entered: int = 0                                       # exits followed by an entry before OFF
    not_off: int = 0                                          # ... of them ON past the hold allowance
    restart_offs: int = 0                                     # relay OFF because the board restarted
    restart_exits: int = 0                                    # exits whose first OFF was such a restart
    cut_by_end: int = 0                                       # entries/exits still waiting at the segment end
    model_ids: list[str] = field(default_factory=list)

    def add(self, other: Tally) -> Tally:
        """Pooled sum of two tallies."""
        out = Tally()
        for name in self.__dataclass_fields__:
            a, b = getattr(self, name), getattr(other, name)
            setattr(out, name, a + [x for x in b if x not in a] if name == "model_ids" else a + b)
        return out

    def metrics(self) -> dict[str, Any]:
        """Minutes, shares and rates; NaN where there is nothing to divide by."""
        def share(part: float, whole: float) -> float:
            return part / whole if whole > 0 else math.nan

        def med(xs: list[float]) -> float:
            return float(np.median(xs)) if xs else math.nan

        occupied = self.occ_on_s + self.occ_on_delay_s + self.occ_undetected_s + self.occ_false_off_s
        wasted = self.empty_hold_s + self.empty_late_off_s + self.empty_false_on_s
        empty = self.empty_off_s + wasted
        missed = self.occ_on_delay_s + self.occ_undetected_s + self.occ_false_off_s
        known = occupied + empty
        relay_on = self.occ_on_s + wasted
        return {
            "model_id": ",".join(self.model_ids),
            "duration_min": self.duration_s / 60,
            "known_min": known / 60,
            "no_data_min": self.no_data_s / 60,
            "occupied_min": occupied / 60,
            "empty_min": empty / 60,
            "relay_on_min": relay_on / 60,
            "on_time_saving_share": share(known - relay_on, known),     # vs a device that is always ON
            "ideal_saving_share": share(empty, known),                  # a perfect sensor
            "wasted_on_share": share(wasted, empty),
            "wasted_hold_min": self.empty_hold_s / 60,
            "wasted_late_off_min": self.empty_late_off_s / 60,
            "wasted_false_on_min": self.empty_false_on_s / 60,
            "missed_on_share": share(missed, occupied),
            "missed_on_delay_min": self.occ_on_delay_s / 60,
            "missed_undetected_min": self.occ_undetected_s / 60,
            "missed_false_off_min": self.occ_false_off_s / 60,
            "fault_min": self.fault_s / 60,
            "entries": len(self.time_to_on) + self.not_detected,
            "entries_not_detected": self.not_detected,
            "median_time_to_on_s": med(self.time_to_on),
            "max_time_to_on_s": max(self.time_to_on) if self.time_to_on else math.nan,
            "exits": len(self.time_to_off) + self.re_entered + self.restart_exits,
            "exits_re_entered": self.re_entered,
            "exits_not_off_before_return": self.not_off,
            "median_time_to_off_s": med(self.time_to_off),
            "max_time_to_off_s": max(self.time_to_off) if self.time_to_off else math.nan,
            "events_cut_by_segment_end": self.cut_by_end,
            "false_on": self.false_on,
            "false_on_per_hour": share(self.false_on, empty / 3600),
            "false_off": self.false_off,
            "false_off_per_hour": share(self.false_off, occupied / 3600),
            "switches": self.switches,
            "windows_scored": self.windows,
            "presence_accuracy": share(self.presence_right, self.windows),
            "decision_accuracy": share(self.decision_right, self.windows),
            "count_accuracy_raw": share(self.count_raw_right, self.windows),
            "count_accuracy_vote": share(self.count_vote_right, self.windows),
            "lost_messages": self.lost,
            "board_restarts": self.restarts,
            "restart_offs": self.restart_offs,
            "offline_events": self.offline,
        }


@dataclass(frozen=True)
class Piece:
    """A stretch of time with one truth and one board state."""

    start: float
    stop: float
    people: int
    span: StateSpan | None

    @property
    def length(self) -> float:
        return self.stop - self.start

    @property
    def relay(self) -> bool | None:
        """Relay ON / OFF, or None when no state is known."""
        return None if self.span is None else self.span.relay_on


def pieces(seg: Segment, board: Board) -> list[Piece]:
    """The segment cut at every marker and every span edge."""
    cuts = {seg.start, seg.stop}
    cuts.update(t for t, _ in seg.changes if seg.start < t < seg.stop)
    for s in board.spans:
        if s.stop <= seg.start or s.start >= seg.stop:
            continue
        cuts.update(x for x in (s.start, s.stop) if seg.start < x < seg.stop)
    edges = sorted(cuts)
    out = []
    for a, b in zip(edges, edges[1:]):
        mid = (a + b) / 2
        out.append(Piece(a, b, seg.people_at(mid), board.span_at(mid)))
    return out


def periods(seg: Segment, parts: list[Piece]) -> list[list[Piece]]:
    """Consecutive pieces grouped while the room stays occupied (1-2 people) or empty."""
    groups: list[list[Piece]] = []
    for p in parts:
        if groups and (groups[-1][-1].people > 0) == (p.people > 0):
            groups[-1].append(p)
        else:
            groups.append([p])
    return groups


@dataclass(frozen=True)
class Event:
    """An entry or exit and how the relay answered it."""

    label: str
    kind: str                   # entry | exit
    t: float
    delay_s: float | None       # time to ON / OFF; None = never in this period
    outcome: str                # detected / already_on / not_detected / switched_off / already_off /
                                # re_entered / not_off_before_return / restart_off / segment_end


def score_occupied(group: list[Piece], t: Tally) -> float | None:
    """Add an occupied period to the tally; returns the time the relay was first ON (None = never)."""
    first_on = next((p.start for p in group if p.relay), None)
    for p in group:
        if p.relay is None:
            t.no_data_s += p.length
        elif p.relay:
            t.occ_on_s += p.length
        elif first_on is None:
            t.occ_undetected_s += p.length
        elif p.start < first_on:
            t.occ_on_delay_s += p.length
        else:
            t.occ_false_off_s += p.length
    return first_on


def hold_stretch_end(group: list[Piece], board: Board) -> float:
    """End of the ON stretch that runs on from the start of an empty period.

    A gap without data inside it does not end it when the relay is still ON right after the gap and
    the board did not restart in between: the state never changed, only messages were missing.
    """
    stretch_end = group[0].start
    for i, p in enumerate(group):
        if p.relay:
            stretch_end = p.stop
            continue
        nxt = group[i + 1] if i + 1 < len(group) else None
        if (p.relay is None and stretch_end > group[0].start and nxt is not None and nxt.relay
                and nxt.span is not None and not board.is_restart(nxt.span.start)):
            continue                              # a gap with ON on both sides
        break
    return stretch_end


def score_empty(group: list[Piece], t: Tally, allowance: float, board: Board) -> float | None:
    """Add an empty period to the tally; returns the time the relay was first OFF (None = never)."""
    start = group[0].start
    stretch_end = hold_stretch_end(group, board)
    for p in group:
        if p.relay is None:
            t.no_data_s += p.length
        elif not p.relay:
            t.empty_off_s += p.length
        elif p.stop <= stretch_end:                                  # still the hold after the exit
            inside = max(0.0, min(p.stop, start + allowance) - p.start)
            t.empty_hold_s += inside
            t.empty_late_off_s += p.length - inside
        else:
            t.empty_false_on_s += p.length
    return next((p.start for p in group if p.relay is False), None)


def score_switches(seg: Segment, board: Board, t: Tally) -> None:
    """Count relay switches inside the segment and which of them were false."""
    entries, exits = seg.marker_times("entry"), seg.marker_times("exit")
    inside = [s for s in board.spans if seg.start <= s.start < seg.stop]
    for prev, cur in zip(inside, inside[1:]):
        if prev.relay_on == cur.relay_on:
            continue
        t.switches += 1
        when = cur.start
        if board.is_restart(when):                  # booted OFF: not a decision
            t.restart_offs += not cur.relay_on
            continue
        if cur.relay_on and seg.people_at(when) == 0 and not any(when <= e <= when + MARK_TOL_S for e in entries):
            t.false_on += 1
        if not cur.relay_on and seg.people_at(when) > 0 and not any(when - MARK_TOL_S <= x <= when for x in exits):
            t.false_off += 1


def score_messages(seg: Segment, board: Board, threshold: float, t: Tally) -> list[dict[str, Any]]:
    """Window accuracy and message bookkeeping inside the segment; returns the scored windows.

    threshold: the model's presence threshold on p_occupied.
    """
    msgs = [s for s in board.spans if seg.start <= s.start < seg.stop]
    marks = [c[0] for c in seg.changes[1:]]
    rows = []
    for prev, cur in zip(msgs, msgs[1:]):
        if follows_on(prev.message, cur.message):
            t.lost += cur.message["seq"] - prev.message["seq"] - 1
    t.restarts += sum(seg.start <= r < seg.stop for r in board.restart_times)
    t.offline += sum(seg.start <= o < seg.stop for o in board.offline_at)
    for s in msgs:
        m = s.message
        if m["model_id"] not in t.model_ids:
            t.model_ids.append(m["model_id"])
        if m["state"] == "FAULT" or m.get("presence") is None:
            continue
        lo, hi = s.start - WINDOW_S - GUARD_S, s.start + GUARD_S
        if lo < seg.start or hi > seg.stop or any(lo <= x <= hi for x in marks):
            continue
        truth = seg.people_at(s.start)
        model_says = m["p_occupied"] >= threshold
        t.windows += 1
        t.presence_right += model_says == (truth > 0)
        t.decision_right += bool(m["presence"]) == (truth > 0)
        t.count_raw_right += m["count_raw"] == truth
        t.count_vote_right += m["count"] == truth
        rows.append({"label": seg.label, "received_s": s.start, "truth_people": truth,
                     "p_occupied": m["p_occupied"], "presence_model": int(model_says),
                     "decision_on": int(bool(m["presence"])), "count_raw": m["count_raw"],
                     "count_vote": m["count"]})
    return rows


def evaluate_segment(seg: Segment, board: Board, allowance: float, threshold: float
                     ) -> tuple[Tally, list[Event], list[dict]]:
    """Everything for one segment (allowance: hold allowance in s; threshold: presence threshold)."""
    t = Tally(duration_s=seg.stop - seg.start)
    parts = pieces(seg, board)
    t.fault_s = sum(p.length for p in parts if p.span is not None and p.span.state == "FAULT")
    events: list[Event] = []
    groups = periods(seg, parts)
    for i, group in enumerate(groups):
        start = group[0].start
        is_marker = start > seg.start                 # the period begins at an entry or an exit
        ends = "segment_end" if i == len(groups) - 1 else "next_period"
        if group[0].people > 0:
            first_on = score_occupied(group, t)
            if not is_marker:
                continue
            if first_on is None:
                if ends == "next_period":
                    t.not_detected += 1
                else:
                    t.cut_by_end += 1
                events.append(Event(seg.label, "entry", start, None,
                                    "not_detected" if ends == "next_period" else "segment_end"))
            else:
                t.time_to_on.append(first_on - start)
                events.append(Event(seg.label, "entry", start, first_on - start,
                                    "already_on" if first_on == start else "detected"))
        else:
            late_before = t.empty_late_off_s
            first_off = score_empty(group, t, allowance, board)
            if not is_marker:
                continue
            if first_off is None:
                if ends == "next_period":
                    t.re_entered += 1
                    late = t.empty_late_off_s > late_before
                    t.not_off += late
                    outcome = "not_off_before_return" if late else "re_entered"
                else:
                    t.cut_by_end += 1
                    outcome = "segment_end"
                events.append(Event(seg.label, "exit", start, None, outcome))
            elif first_off > start and board.is_restart(first_off):
                t.restart_exits += 1
                events.append(Event(seg.label, "exit", start, first_off - start, "restart_off"))
            else:
                t.time_to_off.append(first_off - start)
                events.append(Event(seg.label, "exit", start, first_off - start,
                                    "already_off" if first_off == start else "switched_off"))
    score_switches(seg, board, t)
    windows = score_messages(seg, board, threshold, t)
    return t, events, windows


# ----------------------------------------------------------------------------- figure

def plot_segment(seg: Segment, board: Board, config: DecisionConfig, path: Path) -> None:
    """Truth vs board count, p_occupied / p_smooth, and the relay, for one segment."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    msgs = [s for s in board.spans if seg.start <= s.start < seg.stop]
    minutes = lambda x: (np.asarray(x, dtype=float) - seg.start) / 60    # noqa: E731
    change_t = [c[0] for c in seg.changes] + [seg.stop]
    change_p = [c[1] for c in seg.changes] + [seg.changes[-1][1]]

    fig, axes = plt.subplots(3, 1, figsize=(11, 6), sharex=True, height_ratios=[1.3, 1.6, 0.8])
    for ax in axes:
        for (a, p), b in zip(seg.changes, change_t[1:]):
            if p > 0:
                ax.axvspan(minutes(a), minutes(b), color="tab:green", alpha=0.10, lw=0)
    good = [s for s in msgs if s.message.get("count") is not None]
    axes[0].plot(minutes([s.start for s in good]), [s.message["count"] for s in good], ".", ms=3,
                 color="0.3", label="board count (vote)", zorder=2)
    axes[0].step(minutes(change_t), change_p, where="post", color="tab:green", lw=2, alpha=0.8,
                 label="truth (markers)", zorder=3)
    axes[0].set_ylim(-0.3, 2.3)
    axes[0].set_ylabel("people")
    axes[0].set_yticks([0, 1, 2])
    axes[0].legend(loc="upper right", fontsize=8)

    vals = [s for s in msgs if s.message.get("p_occupied") is not None]
    axes[1].plot(minutes([s.start for s in vals]), [s.message["p_occupied"] for s in vals], ".", ms=3,
                 color="0.55", label="p_occupied (window)")
    axes[1].plot(minutes([s.start for s in vals]), [s.message["p_smooth"] for s in vals], lw=1.2,
                 color="tab:blue", label="p_smooth")
    axes[1].axhline(config.on_threshold, color="tab:red", lw=0.8, ls="--", label="ON / OFF thresholds")
    axes[1].axhline(config.off_threshold, color="tab:red", lw=0.8, ls="--")
    axes[1].set_ylim(-0.02, 1.02)
    axes[1].set_ylabel("probability")
    axes[1].legend(loc="upper right", fontsize=8)

    colours = {"ON": "tab:orange", "FAULT": "tab:red"}
    for s in board.spans:
        a, b = max(s.start, seg.start), min(s.stop, seg.stop)
        if b > a and s.relay_on:
            axes[2].axvspan(minutes(a), minutes(b), ymin=0.15, ymax=0.85, color=colours[s.state], lw=0)
    for p in pieces(seg, board):
        if p.span is None:                         # no state known: hatched, not to be read as OFF
            axes[2].axvspan(minutes(p.start), minutes(p.stop), ymin=0.15, ymax=0.85, facecolor="none",
                            edgecolor="0.6", hatch="///", lw=0)
    axes[2].set_yticks([])
    axes[2].set_ylabel("device (LED) ON\n(red = FAULT,\nhatched = no data)")
    axes[2].set_xlabel("minutes from the segment start (green = people in the room)")
    axes[2].set_xlim(0, minutes(seg.stop))
    fig.suptitle(f"{seg.label}: live run on the board")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------- CLI

def evaluate(segments: Sequence[Segment], board: Board, config: DecisionConfig, threshold: float
             ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(summary: one row per segment + "all", events, scored windows); threshold: presence threshold."""
    allowance = hold_allowance_s(config)
    rows, events, windows = [], [], []
    total = Tally()
    for seg in segments:
        t, ev, win = evaluate_segment(seg, board, allowance, threshold)
        rows.append({"segment": seg.label, **t.metrics()})
        events += [asdict(e) for e in ev]
        windows += win
        total = total.add(t)
    rows.append({"segment": "all", **total.metrics()})
    return pd.DataFrame(rows), pd.DataFrame(events), pd.DataFrame(windows)


def unique_labels(segments: Sequence[Segment]) -> list[Segment]:
    """Segments in the given order; a label seen before gets _2, _3, ... (figure names stay apart)."""
    seen: dict[str, int] = {}
    out = []
    for seg in segments:
        seen[seg.label] = seen.get(seg.label, 0) + 1
        out.append(seg if seen[seg.label] == 1 else replace(seg, label=f"{seg.label}_{seen[seg.label]}"))
    return out


def _print_summary(summary: pd.DataFrame) -> None:
    """The main numbers, readable in a terminal."""
    show = ["segment", "model_id", "known_min", "occupied_min", "on_time_saving_share", "ideal_saving_share",
            "wasted_on_share", "missed_on_share", "median_time_to_on_s", "median_time_to_off_s",
            "entries_not_detected", "exits_not_off_before_return", "false_on", "false_off", "presence_accuracy",
            "decision_accuracy", "count_accuracy_raw", "count_accuracy_vote", "no_data_min", "fault_min",
            "board_restarts", "restart_offs"]
    with pd.option_context("display.width", 250, "display.max_columns", None):
        print(summary[show].round(3).to_string(index=False))


def main(argv: Sequence[str] | None = None) -> int:
    """Command line entry point; returns the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--name", required=True, help="name of this evaluation, e.g. roomA_base")
    parser.add_argument("--board", nargs="+", type=Path, required=True, help="board session log(s)")
    parser.add_argument("--markers", nargs="+", type=Path, required=True, help="marker file(s), one per segment")
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR,
                        help="model folder the board ran (presence threshold, decision settings)")
    parser.add_argument("--tables", type=Path, default=TABLES_DIR, help="output folder for the tables")
    parser.add_argument("--figures", type=Path, default=FIGURES_DIR, help="output folder for the figures")
    parser.add_argument("--no-figures", action="store_true", help="tables only")
    args = parser.parse_args(argv)
    try:
        config_path = decision_file(args.model_dir)
        config = load_decision(config_path)
        threshold = load_threshold(args.model_dir)
        board = read_board(args.board)
        segments = unique_labels(sorted((read_markers(p) for p in args.markers), key=lambda s: s.start))
        for seg in segments:
            if not seg.stopped:
                print(f"warning: {seg.path.name} has no stop row; it ends at its last marker", file=sys.stderr)
        summary, events, windows = evaluate(segments, board, config, threshold)
    except EvalError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    args.tables.mkdir(parents=True, exist_ok=True)
    outputs = {"summary": summary, "events": events, "windows": windows}
    for kind, table in outputs.items():
        table.to_csv(args.tables / f"live_{args.name}_{kind}.csv", index=False)
    if not args.no_figures:
        for seg in segments:
            plot_segment(seg, board, config, args.figures / f"live_{args.name}_{seg.label}.png")
    print(f"decision settings {config_path}: hold allowance {hold_allowance_s(config):.0f} s; "
          f"presence threshold {threshold:g}\n")
    _print_summary(summary)
    print(f"\nsaved live_{args.name}_{{summary,events,windows}}.csv in {args.tables}"
          + ("" if args.no_figures else f" and {len(segments)} figure(s) in {args.figures}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
