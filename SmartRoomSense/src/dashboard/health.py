"""Stream health, measured once per second from the engine's activity counters.

Each tick gives a JSON-ready message:

    {"type": "health", "state": "waiting" | "ok" | "lost" | "ended" | "failed",
     "pps": packets in the last tick per second, "expected_pps": float | None, "low_rate": bool,
     "packet_age_s": s since the last packet | None, "window_age_s": s since the last window | None,
     "error": text | None}

state:
    waiting  no packet yet
    ok       packets are arriving
    lost     no packet for more than LOST_AFTER_S (cable, port, board or router problem)
    ended    the source finished (a replay without --loop)
    failed   the engine stopped with an error (``error`` says which; details in the server log)
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable
from typing import Any, Protocol

LOST_AFTER_S = 2.0           # recordings never have gaps above 0.32 s; the logger also warns after 2 s
LOW_RATE_FRACTION = 0.8      # below 80 % of the expected rate (the checker's 80-of-100 rows/s rule)
HISTORY_LEN = 40             # sparkline length: the last 40 ticks
TICK_S = 1.0

Message = dict[str, Any]


class EngineActivity(Protocol):
    """What the tracker reads from the engine (see Engine's docstring)."""

    packets_received: int
    last_packet_at: float | None
    last_window_at: float | None
    ended: bool
    error: str | None


def _age(now: float, at: float | None) -> float | None:
    return None if at is None else round(max(0.0, now - at), 2)


class HealthTracker:
    """Turns the engine's counters into one health message per tick.

    expected_pps: the source's normal rate (None = no fixed rate, so no low-rate check).
    monotonic:    the same clock the engine uses for last_packet_at / last_window_at.
    """

    def __init__(self, engine: EngineActivity, expected_pps: float | None,
                 monotonic: Callable[[], float] = time.monotonic) -> None:
        self._engine = engine
        self._expected = expected_pps
        self._now = monotonic
        self._prev_t = monotonic()
        self._prev_n = engine.packets_received
        self._prev_state: str | None = None
        self.history: deque[float] = deque(maxlen=HISTORY_LEN)
        self.latest: Message | None = None

    def tick(self) -> Message:
        """Measure since the previous tick and return the new health message."""
        engine = self._engine
        now = self._now()
        n = engine.packets_received
        dt = now - self._prev_t
        pps = (n - self._prev_n) / dt if dt > 0 else 0.0
        self._prev_t, self._prev_n = now, n

        packet_age = _age(now, engine.last_packet_at)
        if engine.error is not None:
            state = "failed"
        elif engine.ended:
            state = "ended"
        elif packet_age is None:
            state = "waiting"
        elif packet_age > LOST_AFTER_S:
            state = "lost"
        else:
            state = "ok"
        # Only judge the rate over a full tick of streaming: the first tick after (re)start is partial.
        low_rate = (state == "ok" and self._prev_state == "ok" and self._expected is not None
                    and pps < LOW_RATE_FRACTION * self._expected)
        self._prev_state = state

        self.history.append(round(pps, 1))
        self.latest = {
            "type": "health",
            "state": state,
            "pps": round(pps, 1),
            "expected_pps": self._expected,
            "low_rate": low_rate,
            "packet_age_s": packet_age,
            "window_age_s": _age(now, engine.last_window_at),
            "error": engine.error,
        }
        return self.latest

    def snapshot(self) -> Message | None:
        """Latest message plus the rate history (for a page that has just loaded); None before the first tick."""
        if self.latest is None:
            return None
        return {**self.latest, "pps_history": list(self.history)}
