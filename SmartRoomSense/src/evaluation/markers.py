"""Ground truth for a live test: press a key whenever the number of people in the room changes.

    python -m src.evaluation.markers S2_still --people 0

Keys: 0 / 1 / 2 = people in the room now, q = stop (Ctrl+C also stops). Press the key at the moment
someone crosses the door. Every key is saved at once with the PC clock - the same clock the dashboard
uses for the board session log - so the two line up without any synchronisation.

One run = one segment (a scenario, or the long run): logs/markers/markers_<label>_<YYYYmmdd_HHMMSS>.csv
    marked_at   local ISO 8601 time with milliseconds (for reading)
    marked_s    seconds since the epoch (time.time(), as received_s in the board log)
    event       start (with --people) | change | stop
    people      people in the room from this moment on (empty for stop)
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
import time
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import TextIO

from src.collect.common import PROJECT_ROOT

MARKER_DIR = PROJECT_ROOT / "logs" / "markers"
COLUMNS = ["marked_at", "marked_s", "event", "people"]
PEOPLE_KEYS = {"0": 0, "1": 1, "2": 2}
STOP_KEYS = {"q", "Q"}
LABEL_RE = re.compile(r"^[A-Za-z0-9_-]{1,40}$")


class MarkerError(ValueError):
    """Bad label or starting count."""


class MarkerFile:
    """A new marker CSV; every row is flushed at once, so a crash loses nothing already pressed."""

    def __init__(self, out_dir: Path, label: str, now: datetime) -> None:
        if not LABEL_RE.match(label):
            raise MarkerError(f"label {label!r}: use 1-40 letters, digits, _ or -")
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = now.strftime("%Y%m%d_%H%M%S")
        path = out_dir / f"markers_{label}_{stamp}.csv"
        n = 1
        while path.exists():
            path = out_dir / f"markers_{label}_{stamp}_{n}.csv"
            n += 1
        self.path = path
        self._file: TextIO = path.open("x", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(COLUMNS)
        self._file.flush()

    def write(self, t: float, event: str, people: int | None) -> None:
        """Append one row (t = time.time())."""
        marked_at = datetime.fromtimestamp(t).isoformat(timespec="milliseconds")
        self._writer.writerow([marked_at, f"{t:.3f}", event, "" if people is None else people])
        self._file.flush()

    def close(self) -> None:
        self._file.close()


def read_key_windows() -> str:
    """One key press without Enter (Windows console); Ctrl+C raises KeyboardInterrupt."""
    import msvcrt                                       # Windows only; imported here so tests run anywhere
    key = msvcrt.getwch()
    if key == "\x03":
        raise KeyboardInterrupt
    return key


def read_key_line() -> str:
    """Fallback for other systems: type the key and press Enter."""
    return input().strip()[:1]


def run(label: str, people: int, out_dir: Path = MARKER_DIR,
        read_key: Callable[[], str] | None = None, clock: Callable[[], float] = time.time,
        echo: Callable[[str], None] = print) -> Path:
    """Record one segment until q / Ctrl+C / end of input; returns the marker file.

    read_key: returns one key per call (default: the console). clock: wall clock in seconds.
    """
    if people not in PEOPLE_KEYS.values():
        raise MarkerError(f"--people must be 0, 1 or 2, got {people}")
    if read_key is None:
        read_key = read_key_windows if sys.platform == "win32" else read_key_line
    t0 = clock()
    markers = MarkerFile(out_dir, label, datetime.fromtimestamp(t0))
    markers.write(t0, "start", people)
    echo(f"{label}: started with {people} people. Keys: 0/1/2 = people now, q = stop. File: {markers.path}")
    current = people
    try:
        while True:
            try:
                key = read_key()
            except EOFError:
                break
            if key in STOP_KEYS:
                break
            if key not in PEOPLE_KEYS:
                echo(f"  key {key!r} ignored (0/1/2 or q)")
                continue
            t = clock()
            new = PEOPLE_KEYS[key]
            if new == current:
                echo(f"  already {new} people - not recorded")
                continue
            markers.write(t, "change", new)
            current = new
            elapsed = int(t - t0)
            echo(f"  [{elapsed // 60:02d}:{elapsed % 60:02d}] people = {new}")
    except KeyboardInterrupt:
        pass
    finally:
        t = clock()
        markers.write(t, "stop", None)
        markers.close()
    elapsed = int(t - t0)
    echo(f"{label}: stopped after {elapsed // 60} min {elapsed % 60:02d} s. Saved {markers.path}")
    return markers.path


def main(argv: Sequence[str] | None = None) -> int:
    """Command line entry point; returns the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("label", help="segment name, e.g. S2_still or long_run")
    parser.add_argument("--people", type=int, required=True, help="people in the room at the start (0, 1, 2)")
    parser.add_argument("--out-dir", type=Path, default=MARKER_DIR, help=f"folder (default: {MARKER_DIR})")
    args = parser.parse_args(argv)
    try:
        run(args.label, args.people, args.out_dir)
    except MarkerError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
