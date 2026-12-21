"""Decision layer: per-window model outputs -> a stable device ON/OFF state (plan step 2E.1).

The presence model gives one probability every 2.5 s, and single windows are often wrong. A device
must not follow them directly. This state machine adds the rules occupancy-controlled lights use:

1. Smoothing:  p_smooth = mean of p_occupied over the last ``smooth_windows`` windows.
2. Hysteresis: a window is "occupied" when p_smooth >= on_threshold, "empty" when
               p_smooth < off_threshold, and "unsure" in between.
3. Fast ON:    OFF -> ON after ``on_windows`` occupied windows in a row.
4. Slow OFF:   ON -> OFF once the empty timer has run for ``off_hold_s``. An "empty" window starts the
               timer. A running timer is restarted by ``off_reset_spike_windows`` "occupied" windows in
               a row, or by ``off_reset_windows`` non-empty (unsure or occupied) windows in a row; an
               "empty" window ends both runs. With off_reset_windows = 1 any non-empty window restarts
               it. off_reset_spike_windows = 1 is the previous rule, where a single occupied reading
               (a brief spike) restarted the timer on its own.
5. Fail-safe:  no window for ``fault_after_s`` (stream lost) -> FAULT, which keeps the device ON.
               The next window ends the fault: the state becomes ON and the smoothing restarts.

Rule behind 2-4: a switch needs a run of clear evidence. An unsure window resets the occupied run
(no ON). For OFF, a short unsure blip is ignored but a longer unsure stretch restarts the timer, so it
keeps the device ON. This matters for people sitting still: their readings often sit in the band for
a long time, the way an occupancy sensor's hold timer is restarted by any sign of presence. In an empty
room p_smooth can hover just around off_threshold, and with off_reset_windows = 1 single readings just
above it restarted the timer again and again, so the device never switched OFF (live Room A runs,
2026-12-21). Replay of the Room A days (src/realtime/off_rule_compare.py, 120 s hold): off_reset_windows
= 3 gave 0 false OFFs and no still-person time in the dark, like the strict rule, and reached OFF in
more empty blocks. (The alternative "band readings change nothing" let low readings add up across a
seated person and gave more false OFFs.) Separately, a single occupied reading used to restart the
timer on its own (off_reset_spike_windows = 1); a brief noise spike above on_threshold could then keep
an empty room's device ON indefinitely. off_reset_spike_windows = 2 (2026-12-21) needs two such
readings in a row, so a lone spike no longer resets the timer while a real walk-in still does.

The count (display only, never used for switching) is the most common count of the last
``count_windows`` windows; a tie goes to the count seen most recently.

Times are stream times in seconds (window end times), so the same code works on recorded data.
Only plain arithmetic and fixed-size buffers are used, so it can be ported to C line by line.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from enum import Enum


class DeviceState(str, Enum):
    """Decision state. The device is ON in ``ON`` and ``FAULT``."""

    OFF = "off"
    ON = "on"
    FAULT = "fault"


@dataclass(frozen=True)
class DecisionConfig:
    """Parameters of the decision rules (see the module docstring).

    smooth_windows: windows averaged into p_smooth (1 = no smoothing).
    on_threshold:   p_smooth at or above this is an "occupied" window.
    off_threshold:  p_smooth below this is an "empty" window (must be <= on_threshold).
    on_windows:     occupied windows in a row needed to switch ON.
    off_hold_s:     seconds the empty timer must run to switch OFF (0 = at once).
    fault_after_s:  seconds without any window before the state becomes FAULT.
    count_windows:  windows in the count majority vote.
    off_reset_windows: non-empty windows in a row that restart a running empty timer (1 = any
                    non-empty window restarts it).
    off_reset_spike_windows: occupied windows in a row that alone restart a running empty timer,
                    regardless of off_reset_windows (1 = a single occupied reading restarts it).
    """

    smooth_windows: int = 4
    on_threshold: float = 0.6
    off_threshold: float = 0.4
    on_windows: int = 2
    off_hold_s: float = 120.0
    fault_after_s: float = 15.0
    count_windows: int = 12
    off_reset_windows: int = 1
    off_reset_spike_windows: int = 2

    def __post_init__(self) -> None:
        """Reject values that would make the rules meaningless."""
        for name in ("smooth_windows", "on_windows", "count_windows", "off_reset_windows",
                     "off_reset_spike_windows"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be an integer >= 1, got {value!r}")
        if not 0.0 < self.off_threshold <= self.on_threshold <= 1.0:
            raise ValueError("thresholds must satisfy 0 < off_threshold <= on_threshold <= 1, "
                             f"got off={self.off_threshold}, on={self.on_threshold}")
        if not math.isfinite(self.off_hold_s) or self.off_hold_s < 0:
            raise ValueError(f"off_hold_s must be >= 0, got {self.off_hold_s}")
        if not math.isfinite(self.fault_after_s) or self.fault_after_s <= 0:
            raise ValueError(f"fault_after_s must be > 0, got {self.fault_after_s}")

    @classmethod
    def raw(cls, threshold: float = 0.5) -> DecisionConfig:
        """Rules that reproduce the model's own per-window decision (p >= threshold), for comparison."""
        return cls(smooth_windows=1, on_threshold=threshold, off_threshold=threshold,
                   on_windows=1, off_hold_s=0.0, count_windows=1)


@dataclass(frozen=True)
class Decision:
    """The state after one window (or after a fault check).

    time_s:    stream time of the window end (or of the check).
    state:     OFF, ON or FAULT.
    device_on: True in ON and FAULT.
    p_smooth:  smoothed presence probability; None in FAULT.
    count:     majority-vote count; None in FAULT.
    changed:   True if the state changed at this step.
    """

    time_s: float
    state: DeviceState
    device_on: bool
    p_smooth: float | None
    count: int | None
    changed: bool


class PresenceDecider:
    """Stateful decision rules for one stream. Feed every window to ``update`` in time order."""

    def __init__(self, config: DecisionConfig | None = None, start_on: bool = False,
                 start_s: float = 0.0) -> None:
        """start_on: initial state (ON or OFF); start_s: stream time the decider starts at."""
        self.config = config or DecisionConfig()
        self.reset(start_on=start_on, start_s=start_s)

    def reset(self, start_on: bool = False, start_s: float = 0.0) -> None:
        """Forget all history, e.g. after the stream restarts with a new time base."""
        _check_finite("start_s", start_s)
        self.state = DeviceState.ON if start_on else DeviceState.OFF
        self._p: deque[float] = deque(maxlen=self.config.smooth_windows)
        self._counts: deque[int] = deque(maxlen=self.config.count_windows)
        self._occupied_run = 0
        self._not_empty_run = 0
        self._empty_since: float | None = None
        self._last_s = float(start_s)

    @property
    def device_on(self) -> bool:
        """True if the device should be on now."""
        return self.state is not DeviceState.OFF

    def update(self, time_s: float, p_occupied: float, count: int) -> Decision:
        """Apply one window's outputs (window end time, presence probability, count).

        Raises ValueError for a non-finite time, a time earlier than the last one, a probability
        outside [0, 1] or a negative count.
        """
        _check_finite("time_s", time_s)
        if time_s < self._last_s:
            raise ValueError(f"time went backwards ({time_s} < {self._last_s}); call reset() first")
        if not (math.isfinite(p_occupied) and 0.0 <= p_occupied <= 1.0):
            raise ValueError(f"p_occupied must be in [0, 1], got {p_occupied}")
        if isinstance(count, bool) or int(count) != count or count < 0:
            raise ValueError(f"count must be an integer >= 0, got {count!r}")

        cfg = self.config
        before = self.state
        if self.state is DeviceState.FAULT:          # stream is back: stay on, start fresh
            self._p.clear()
            self._counts.clear()
            self._occupied_run = 0
            self._not_empty_run = 0
            self._empty_since = None
            self.state = DeviceState.ON

        self._last_s = float(time_s)
        self._p.append(float(p_occupied))
        self._counts.append(int(count))
        p_smooth = sum(self._p) / len(self._p)

        # ON needs an unbroken run of occupied readings; any other reading (including one in the band
        # off_threshold <= p_smooth < on_threshold) breaks it. The OFF timer is rule 4.
        self._occupied_run = self._occupied_run + 1 if p_smooth >= cfg.on_threshold else 0
        self._update_empty_timer(float(time_s), p_smooth)

        if self.state is DeviceState.OFF and self._occupied_run >= cfg.on_windows:
            self.state = DeviceState.ON
        elif (self.state is DeviceState.ON and self._empty_since is not None
              and time_s - self._empty_since >= cfg.off_hold_s):
            self.state = DeviceState.OFF

        return Decision(time_s=float(time_s), state=self.state, device_on=self.device_on,
                        p_smooth=p_smooth, count=self._majority_count(), changed=self.state is not before)

    def _update_empty_timer(self, time_s: float, p_smooth: float) -> None:
        """Rule 4: an "empty" reading starts the timer and ends the run of non-empty readings; the
        timer restarts after ``off_reset_spike_windows`` occupied readings in a row, or after
        ``off_reset_windows`` non-empty ones in a row."""
        cfg = self.config
        if p_smooth < cfg.off_threshold:
            self._not_empty_run = 0
            if self._empty_since is None:
                self._empty_since = time_s
            return
        self._not_empty_run += 1
        if self._occupied_run >= cfg.off_reset_spike_windows or self._not_empty_run >= cfg.off_reset_windows:
            self._empty_since = None

    def check(self, now_s: float) -> Decision | None:
        """Call regularly (e.g. once a second). Enters FAULT if no window came for ``fault_after_s``.

        Returns the new Decision when the state changes to FAULT, else None.
        """
        _check_finite("now_s", now_s)
        if self.state is DeviceState.FAULT or now_s - self._last_s <= self.config.fault_after_s:
            return None
        self.state = DeviceState.FAULT
        return Decision(time_s=float(now_s), state=self.state, device_on=True,
                        p_smooth=None, count=None, changed=True)

    def _majority_count(self) -> int:
        """Most common count in the vote buffer; a tie goes to the one seen most recently."""
        tally: dict[int, int] = {}
        for c in self._counts:
            tally[c] = tally.get(c, 0) + 1
        best = max(tally.values())
        for c in reversed(self._counts):             # newest first
            if tally[c] == best:
                return c
        raise AssertionError("unreachable: the vote buffer is never empty here")


def _check_finite(name: str, value: float) -> None:
    """Raise ValueError unless ``value`` is a finite number."""
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}")
