"""Session log of board mode: every MQTT message from the board, one CSV row each (input of Stage 7).

One file per dashboard run: ``<log_dir>/board_<YYYYmmdd_HHMMSS>.csv``. Columns:

    received_at   PC receive time, local ISO 8601 with milliseconds
    received_s    the same as seconds since the epoch (for computing durations)
    kind          state | status | health
    problem       empty if the message passed the bridge's checks, else why it was skipped
    seq, state, device, p_occupied, p_smooth, count, count_raw, uptime_s
                  copied from a valid state message (empty for other rows), for reading by eye
    payload       the message exactly as received (the full record; status rows: online/offline)

Each row is flushed at once, so a crash or Ctrl+C loses at most the row being written.
"""

from __future__ import annotations

import csv
import json
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, TextIO

COLUMNS = ["received_at", "received_s", "kind", "problem", "seq", "state", "device", "p_occupied",
           "p_smooth", "count", "count_raw", "uptime_s", "payload"]
STATE_FIELDS = ["seq", "state", "device", "p_occupied", "p_smooth", "count", "count_raw", "uptime_s"]


class BoardLog:
    """Appends board messages to a new CSV file. ``record`` is a board.RecordObserver.

    Thread-safe (paho's thread writes; close() may come from the server's thread).
    Raises OSError if the folder or file cannot be created.
    """

    def __init__(self, log_dir: Path, now: datetime | None = None) -> None:
        log_dir.mkdir(parents=True, exist_ok=True)
        stamp = (now or datetime.now()).strftime("%Y%m%d_%H%M%S")
        path = log_dir / f"board_{stamp}.csv"
        n = 1
        while path.exists():                                  # two runs in the same second
            path = log_dir / f"board_{stamp}_{n}.csv"
            n += 1
        self.path = path
        self._lock = threading.Lock()
        self._file: TextIO | None = path.open("x", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(COLUMNS)
        self._file.flush()
        self.rows = 0

    def record(self, kind: str, received_s: float, payload: str, problem: str | None) -> None:
        """Write one message (no-op after close)."""
        fields: dict[str, Any] = {}
        if kind == "state" and problem is None:
            data = json.loads(payload)                        # valid: the bridge checked it
            fields = {key: data.get(key) for key in STATE_FIELDS}
        received_at = datetime.fromtimestamp(received_s).isoformat(timespec="milliseconds")
        row = [received_at, f"{received_s:.3f}", kind, problem or ""]
        row += ["" if fields.get(key) is None else fields[key] for key in STATE_FIELDS]
        row.append(payload)
        with self._lock:
            if self._file is None:
                return
            self._writer.writerow(row)
            self._file.flush()
            self.rows += 1

    def close(self) -> None:
        """Close the file (later records are ignored)."""
        with self._lock:
            if self._file is not None:
                self._file.close()
                self._file = None
