"""Tests for the OFF-timer rule comparison (src/realtime/off_rule_compare.py)."""

from __future__ import annotations

import pytest

from src.realtime.decision import DecisionConfig, PresenceDecider
from src.realtime.decision_replay import STEP_S
from src.realtime.off_rule_compare import RULES, KeepTimerDecider, keep_timer

# No smoothing, so p_smooth equals each reading; 10 s hold = 4 steps of 2.5 s.
CFG = DecisionConfig(smooth_windows=1, on_threshold=0.6, off_threshold=0.4, on_windows=1, off_hold_s=10.0)


def states(decider: PresenceDecider, ps: list[float]) -> list[bool]:
    """Feed readings at 2.5 s steps (t = 2.5, 5.0, ...) to a decider started ON; return device_on."""
    return [decider.update((i + 1) * STEP_S, p, 1).device_on for i, p in enumerate(ps)]


# Timer starts at t=2.5 (0.3). Readings at 0.45 / 0.55 are in the band. With the timer kept running,
# t - 2.5 >= 10 first at t = 12.5, i.e. the 5th reading.
BAND_045 = [0.3, 0.45, 0.3, 0.45, 0.3, 0.3]
BAND_055 = [0.3, 0.55, 0.3, 0.55, 0.3, 0.3]


def test_current_rule_band_restarts_timer():
    # restarts at 0.45 (t=5) and (t=10); restarted at t=12.5 -> needs t=22.5: never OFF here
    assert states(PresenceDecider(CFG, start_on=True), BAND_045) == [True] * 6


def test_keep_05_ignores_band_below_05():
    assert states(KeepTimerDecider(CFG, True, reset_at=0.5), BAND_045) == [True] * 4 + [False] * 2


def test_keep_05_restarts_on_055():
    assert states(KeepTimerDecider(CFG, True, reset_at=0.5), BAND_055) == [True] * 6


def test_keep_on_ignores_whole_band():
    # reset_at 1.0 is clipped to on_threshold 0.6, so 0.55 does not restart the timer
    decider = KeepTimerDecider(CFG, True, reset_at=1.0)
    assert decider.reset_at == 0.6
    assert states(decider, BAND_055) == [True] * 4 + [False] * 2


def test_keep_timer_still_needs_empty_reading_to_start():
    # band readings alone never start the timer, whatever the rule
    assert states(KeepTimerDecider(CFG, True, reset_at=0.6), [0.45, 0.55] * 4) == [True] * 8


def test_occupied_reading_restarts_timer():
    ps = [0.3, 0.3, 0.7, 0.3, 0.3, 0.3, 0.3]           # restart at t=7.5; new start t=10 -> OFF at t=20
    assert states(KeepTimerDecider(CFG, True, reset_at=1.0), ps) == [True] * 7
    assert states(KeepTimerDecider(CFG, True, reset_at=1.0), ps + [0.3]) == [True] * 7 + [False]


def test_reset_at_clipped_up_to_off_threshold_is_current_rule():
    keep = KeepTimerDecider(CFG, True, reset_at=0.1)
    assert keep.reset_at == 0.4
    ps = [0.3, 0.45, 0.3, 0.45, 0.3, 0.3, 0.3, 0.3, 0.3]
    assert states(keep, ps) == states(PresenceDecider(CFG, start_on=True), ps)


def test_switch_on_unchanged():
    ps = [0.2, 0.5, 0.65, 0.3, 0.7]
    a, b = KeepTimerDecider(CFG, False, reset_at=0.5), PresenceDecider(CFG)
    assert states(a, ps) == states(b, ps) == [False, False, True, True, True]


@pytest.mark.parametrize("bad", [0.0, -0.1, 1.5])
def test_reset_at_rejects_bad_values(bad):
    with pytest.raises(ValueError):
        KeepTimerDecider(CFG, reset_at=bad)


def test_factories_build_fresh_deciders():
    make = keep_timer(0.5)
    a, b = make(CFG, True, 0.0), make(CFG, True, 0.0)
    assert a is not b and a.reset_at == 0.5 and a.device_on
    assert set(RULES) == {"strict (reset 1)", "reset 2", "reset 3", "reset 4", "keep<0.5", "keep<on"}


def test_reset_after_replaces_the_config_value():
    three = DecisionConfig(smooth_windows=1, on_threshold=0.6, off_threshold=0.4, on_windows=1,
                           off_hold_s=10.0, off_reset_windows=3)
    strict = RULES["strict (reset 1)"](three, True, 0.0)
    assert strict.config.off_reset_windows == 1 and strict.config.off_hold_s == 10.0
    # strict: restarted by the band readings at t=5 and t=10 -> never OFF (as the current-rule test)
    assert states(strict, BAND_045) == [True] * 6
    # reset 3: single band readings are ignored -> OFF 10 s after t=2.5, at t=12.5 (5th reading)
    assert states(RULES["reset 3"](CFG, True, 0.0), BAND_045) == [True] * 4 + [False] * 2
