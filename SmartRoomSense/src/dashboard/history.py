"""Recent window results (last HISTORY_S seconds) and the people-count statistics shown on the page.

Statistics for the newest window (all times from the window time stamps, in seconds):
    same_count_s  how long the count has had its current value (0 right after a change). A gap of
                  more than RUN_BREAK_S between windows (stream lost) also starts a new run.
    changes       how many times the count changed within the covered span
    peak          highest count within the covered span
    span_s        how much time the history covers (less than HISTORY_S right after start)
"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass
from typing import Any

HISTORY_S = 600.0                # 10 minutes
RUN_BREAK_S = 7.5                # 3 missed windows (2.5 s hop): the stream was interrupted


@dataclass(frozen=True)
class Entry:
    """One window result kept in the history."""

    ts_ms: int
    count: int
    p_occupied: float


class CountHistory:
    """Thread-safe ring of the last HISTORY_S seconds of window results (engine writes, server reads)."""

    def __init__(self, history_s: float = HISTORY_S, run_break_s: float = RUN_BREAK_S) -> None:
        self._history_ms = history_s * 1000
        self._break_ms = run_break_s * 1000
        self._entries: deque[Entry] = deque()
        self._run_start_ms: int | None = None
        self._lock = threading.Lock()

    def add(self, ts_ms: int, count: int, p_occupied: float) -> dict[str, Any]:
        """Add the newest window and return the statistics including it.

        ts_ms comes from the engine's wall clock, which (unlike a monotonic clock) can step
        backward, e.g. an NTP correction. If it does, this call is treated as having taken no
        time (clamped to the previous ts_ms) instead of producing a negative duration.
        """
        with self._lock:
            prev = self._entries[-1] if self._entries else None
            if prev is not None and ts_ms < prev.ts_ms:
                ts_ms = prev.ts_ms
            if prev is None or count != prev.count or ts_ms - prev.ts_ms > self._break_ms:
                self._run_start_ms = ts_ms
            self._entries.append(Entry(ts_ms, count, p_occupied))
            while self._entries and self._entries[0].ts_ms < ts_ms - self._history_ms:
                self._entries.popleft()
            counts = [e.count for e in self._entries]
            return {
                "same_count_s": round((ts_ms - self._run_start_ms) / 1000, 1),
                "changes": sum(a != b for a, b in zip(counts, counts[1:])),
                "peak": max(counts),
                "span_s": round((ts_ms - self._entries[0].ts_ms) / 1000, 1),
            }

    def entries(self) -> list[Entry]:
        """Copy of the kept entries, oldest first."""
        with self._lock:
            return list(self._entries)


def count_probabilities(p_occupied: float, count_proba: tuple[float, ...] | list[float]) -> list[float]:
    """P(0), P(1), P(2) under the count-follows-presence rule.

    The count is 0 when presence says empty, otherwise the more likely of 1 and 2 by the random
    forest. So P(0) = 1 - p_occupied, and p_occupied is split between 1 and 2 in the forest's
    1 : 2 ratio (evenly if the forest gives both 0). Near the presence threshold the chosen count
    need not have the largest value (e.g. p_occupied = 0.55 with an even split).
    """
    p1, p2 = float(count_proba[1]), float(count_proba[2])
    share1 = 0.5 if p1 + p2 <= 0 else p1 / (p1 + p2)
    return [1.0 - p_occupied, p_occupied * share1, p_occupied * (1.0 - share1)]
