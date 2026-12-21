"""Tests for the decision layer (src/realtime/decision.py) and its offline replay helpers."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.realtime.decision import DecisionConfig, DeviceState, PresenceDecider
from src.realtime.decision_replay import (STEP_S, Tally, choose, day_tally, first_switch_delay,
                                          join_blocks, run_decider)


def feed(decider: PresenceDecider, ps: list[float], start: float = 2.5, count: int = 1) -> list:
    """Send probabilities at 2.5 s steps; return the Decisions."""
    return [decider.update(start + i * STEP_S, p, count) for i, p in enumerate(ps)]


# ---------------------------------------------------------------- config

@pytest.mark.parametrize("kwargs", [
    {"smooth_windows": 0}, {"on_windows": 0}, {"count_windows": 0}, {"smooth_windows": 2.0},
    {"on_windows": True}, {"on_threshold": 0.4, "off_threshold": 0.6}, {"off_threshold": 0.0},
    {"on_threshold": 1.5}, {"off_hold_s": -1.0}, {"off_hold_s": math.nan}, {"fault_after_s": 0.0},
    {"off_reset_windows": 0}, {"off_reset_windows": 2.0},
    {"off_reset_spike_windows": 0}, {"off_reset_spike_windows": 2.0},
])
def test_config_rejects_bad_values(kwargs):
    with pytest.raises(ValueError):
        DecisionConfig(**kwargs)


def test_raw_rules_follow_every_window():
    ps = [0.2, 0.7, 0.4, 0.5, 0.49, 0.9, 0.1]
    states = [d.device_on for d in feed(PresenceDecider(DecisionConfig.raw()), ps)]
    assert states == [p >= 0.5 for p in ps]


# ---------------------------------------------------------------- switching rules

def test_fast_on_needs_consecutive_occupied_windows():
    cfg = DecisionConfig(smooth_windows=1, on_threshold=0.6, off_threshold=0.4, on_windows=2)
    out = feed(PresenceDecider(cfg), [0.9, 0.3, 0.9, 0.9])
    assert [d.state for d in out] == [DeviceState.OFF, DeviceState.OFF, DeviceState.OFF, DeviceState.ON]
    assert [d.changed for d in out] == [False, False, False, True]


def test_smoothing_averages_the_last_windows():
    cfg = DecisionConfig(smooth_windows=3, on_threshold=0.6, off_threshold=0.4, on_windows=1)
    out = feed(PresenceDecider(cfg), [0.9, 0.0, 0.0, 0.9])
    assert [round(d.p_smooth, 6) for d in out] == [0.9, 0.45, 0.3, 0.3]
    assert out[0].device_on and all(not d.changed for d in out[1:])   # ON, then the hold keeps it on


def test_slow_off_waits_for_the_hold_without_a_break():
    cfg = DecisionConfig(smooth_windows=1, on_threshold=0.6, off_threshold=0.4, on_windows=1, off_hold_s=10.0)
    d = PresenceDecider(cfg, start_on=True)
    # empty from t=2.5; a genuinely occupied window (0.9) at t=7.5 restarts the timer; empty again from t=10.0
    out = feed(d, [0.1, 0.1, 0.9, 0.1, 0.1, 0.1, 0.1, 0.1])
    times_off = [o.time_s for o in out if not o.device_on]
    assert times_off == [20.0]                     # 10 s after the empty run that restarted at t=10.0


def test_hysteresis_band_breaks_both_runs():
    """An unsure reading in [off_threshold, on_threshold) breaks both runs (see the module docstring)."""
    cfg = DecisionConfig(smooth_windows=1, on_threshold=0.6, off_threshold=0.4, on_windows=3)
    on_out = feed(PresenceDecider(cfg), [0.9, 0.9, 0.5, 0.9, 0.9, 0.9])    # band reading mid an occupied run
    assert [o.device_on for o in on_out] == [False, False, False, False, False, True]   # run restarts at t=10

    off_cfg = DecisionConfig(smooth_windows=1, on_threshold=0.6, off_threshold=0.4, on_windows=1, off_hold_s=10.0)
    off_out = feed(PresenceDecider(off_cfg, start_on=True),
                   [0.1, 0.1, 0.5, 0.1, 0.1, 0.1, 0.1, 0.1])  # band reading at t=7.5 mid an empty run
    times_off = [o.time_s for o in off_out if not o.device_on]
    assert times_off == [20.0]                     # 10 s after the empty run restarted at t=10.0


def test_hysteresis_band_holds_the_state():
    cfg = DecisionConfig(smooth_windows=1, on_threshold=0.6, off_threshold=0.4, on_windows=1, off_hold_s=0.0)
    assert not any(o.device_on for o in feed(PresenceDecider(cfg), [0.5, 0.55, 0.45]))
    assert all(o.device_on for o in feed(PresenceDecider(cfg, start_on=True), [0.5, 0.55, 0.45]))


def off_times(ps: list[float], reset_windows: int, hold_s: float = 10.0) -> list[float]:
    """Times the device is OFF, from ON, with no smoothing, at 2.5 s steps from t = 2.5."""
    cfg = DecisionConfig(smooth_windows=1, on_threshold=0.6, off_threshold=0.4, on_windows=1,
                         off_hold_s=hold_s, off_reset_windows=reset_windows)
    return [o.time_s for o in feed(PresenceDecider(cfg, start_on=True), ps) if not o.device_on]


def test_short_unsure_blip_does_not_restart_the_timer():
    ps = [0.1, 0.5, 0.5, 0.1, 0.1, 0.1]            # timer from t=2.5; band at 5.0 and 7.5 (run of 2 < 3)
    assert off_times(ps, reset_windows=3) == [12.5, 15.0]       # 10 s after t=2.5
    assert off_times(ps, reset_windows=1) == []                 # current rule: restarted at t=10.0


def test_long_unsure_stretch_restarts_the_timer():
    ps = [0.1, 0.5, 0.5, 0.5, 0.1, 0.1, 0.1, 0.1, 0.1]   # third band reading in a row at t=10.0
    assert off_times(ps, reset_windows=3) == [22.5]      # restarted at t=12.5, OFF 10 s later


def test_one_occupied_reading_alone_does_not_restart_the_timer():
    # with off_reset_spike_windows = 2 (the default), a single occupied reading is not enough on its own
    ps = [0.1, 0.9, 0.1, 0.1, 0.1, 0.1, 0.1]             # occupied at t=5.0; timer keeps running from t=2.5
    assert off_times(ps, reset_windows=3) == [12.5, 15.0, 17.5]


def test_two_consecutive_occupied_readings_restart_the_timer():
    ps = [0.1, 0.9, 0.9, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]   # occupied at t=5.0 and t=7.5; restarted at t=7.5
    assert off_times(ps, reset_windows=3) == [20.0, 22.5]


def test_empty_reading_ends_the_unsure_run():
    ps = [0.1, 0.5, 0.5, 0.1, 0.5, 0.5, 0.1]             # two runs of 2 band readings, split at t=10.0
    assert off_times(ps, reset_windows=3, hold_s=15.0) == [17.5]   # 15 s after t=2.5
    assert off_times(ps, reset_windows=1, hold_s=15.0) == []


def test_zero_hold_switches_off_at_the_first_empty_window():
    cfg = DecisionConfig(smooth_windows=1, on_windows=1, off_hold_s=0.0)
    out = feed(PresenceDecider(cfg, start_on=True), [0.9, 0.1])
    assert [o.device_on for o in out] == [True, False]


# ---------------------------------------------------------------- fail-safe

def test_fault_keeps_device_on_and_recovery_restarts_smoothing():
    cfg = DecisionConfig(smooth_windows=4, on_windows=1, off_hold_s=0.0, fault_after_s=15.0)
    d = PresenceDecider(cfg)
    feed(d, [0.1, 0.1])                            # OFF, last window at t=5
    assert d.check(20.0) is None                   # exactly 15 s: not yet
    fault = d.check(20.1)
    assert fault.state is DeviceState.FAULT and fault.device_on and fault.changed
    assert d.check(30.0) is None                   # already in FAULT
    back = d.update(32.5, 0.3, 1)
    assert back.state is DeviceState.OFF and back.p_smooth == pytest.approx(0.3)   # history cleared


def test_recovery_with_people_stays_on():
    d = PresenceDecider(DecisionConfig(smooth_windows=4, on_windows=2, off_hold_s=60.0))
    d.check(100.0)
    assert d.update(102.5, 0.9, 1).state is DeviceState.ON


def test_fault_before_the_first_window():
    d = PresenceDecider(DecisionConfig(fault_after_s=15.0), start_s=0.0)
    assert d.check(10.0) is None
    assert d.check(16.0).state is DeviceState.FAULT


# ---------------------------------------------------------------- count vote and input checks

def test_count_vote_takes_most_common_and_breaks_ties_by_recency():
    d = PresenceDecider(DecisionConfig(count_windows=4))
    counts = [d.update(2.5 * (i + 1), 0.9, c).count for i, c in enumerate([1, 2, 2, 1, 1, 0])]
    # buffers: [1] [1,2] [1,2,2] [1,2,2,1] [2,2,1,1] [2,1,1,0]
    assert counts == [1, 2, 2, 1, 1, 1]


@pytest.mark.parametrize("args", [(5.0, 1.2, 1), (5.0, -0.1, 1), (5.0, math.nan, 1), (math.inf, 0.5, 1),
                                  (5.0, 0.5, -1), (5.0, 0.5, True), (5.0, 0.5, 1.5), (1.0, 0.5, 1)])
def test_update_rejects_bad_input(args):
    d = PresenceDecider(DecisionConfig())
    d.update(2.5, 0.5, 1)
    with pytest.raises(ValueError):
        d.update(*args)


def test_reset_allows_a_new_time_base():
    d = PresenceDecider(DecisionConfig.raw())
    d.update(100.0, 0.9, 1)
    d.reset(start_s=0.0)
    assert d.update(2.5, 0.1, 0).state is DeviceState.OFF


# ---------------------------------------------------------------- replay helpers

def _block(file, presence, ps, activity="still", count=None):
    """One recorded block as replay-table rows, windows every 2.5 s from t=10."""
    n = len(ps)
    return pd.DataFrame({
        "file": file, "session_id": "day", "block": file, "true_presence": presence,
        "true_count": presence, "activity": activity, "end_s": 10.0 + STEP_S * np.arange(n),
        "p_occupied": ps, "count": [presence if count is None else count] * n,
    })


def test_join_blocks_places_blocks_back_to_back():
    line = join_blocks(pd.concat([_block("a", 1, [0.9] * 3), _block("b", 1, [0.9] * 2)]))
    assert line["time_s"].tolist() == [2.5, 5.0, 7.5, 10.0, 12.5]


def test_first_switch_delay():
    line = join_blocks(_block("a", 1, [0.1, 0.9, 0.9, 0.9]))
    run = run_decider(line, DecisionConfig(smooth_windows=1, on_windows=2), start_on=False)
    assert first_switch_delay(line, run, to_on=True) == pytest.approx(5.0)
    assert first_switch_delay(line, run, to_on=False) == 0.0
    never = run_decider(join_blocks(_block("b", 1, [0.1] * 3)), DecisionConfig(), start_on=False)
    assert first_switch_delay(line, never, to_on=True) == math.inf


def test_day_tally_counts_wrong_switches_and_time():
    day = pd.concat([
        _block("E1", 0, [0.1, 0.9, 0.1, 0.1], activity="quiet"),
        _block("S1", 1, [0.9, 0.2, 0.9, 0.9], activity="still"),
        _block("D1", 1, [0.9, 0.9], activity="walk"),
    ])
    m = day_tally(day, DecisionConfig.raw()).metrics()
    # occupied timeline 6 windows (15 s), one OFF window -> one false OFF; empty 4 windows, one ON
    assert m["missed_on_share"] == pytest.approx(1 / 6)
    assert m["missed_on_share_still"] == pytest.approx(1 / 4) and m["missed_on_share_walk"] == 0
    assert m["false_off_per_hour"] == pytest.approx(1 / (15 / 3600))
    assert m["wasted_on_share"] == pytest.approx(1 / 4)
    assert m["wasted_on_share_quiet"] == pytest.approx(1 / 4) and math.isnan(m["wasted_on_share_fan"])
    assert m["off_in_block_share"] == 1.0          # raw rules: the empty block switched OFF at once
    assert m["median_on_delay_s"] == 0.0           # from the walking block only
    assert m["still_start_on_share"] == 1.0
    assert m["false_on_per_hour"] == pytest.approx(1 / (10 / 3600))
    assert m["switches_per_hour"] == pytest.approx(4 / (25 / 3600))   # OFF+ON in occupied, ON+OFF in empty
    assert m["count_accuracy_raw"] == 1.0


def test_tally_add_pools_sums_and_lists():
    a = Tally(occupied_s=10, missed_s=1, on_delays=[5.0])
    b = Tally(occupied_s=30, missed_s=3, on_delays=[15.0])
    pooled = a.add(b)
    assert pooled.occupied_s == 40 and pooled.missed_s == 4 and pooled.on_delays == [5.0, 15.0]
    assert a.on_delays == [5.0]                   # inputs unchanged


def test_choose_applies_the_rule_in_order():
    slow = DecisionConfig(off_hold_s=30.0)
    safe = DecisionConfig(off_hold_s=60.0)
    safer_but_wasteful = DecisionConfig(off_hold_s=120.0)
    tallies = {
        # rule 1 removes "slow" (median on-delay 60 s) although it has no false OFF
        slow: Tally(occupied_s=3600, false_off=0, empty_s=3600, wasted_s=0, on_delays=[60.0]),
        safe: Tally(occupied_s=3600, false_off=1, empty_s=3600, wasted_s=360, on_delays=[10.0]),
        safer_but_wasteful: Tally(occupied_s=3600, false_off=1, empty_s=3600, wasted_s=720, on_delays=[5.0]),
    }
    assert choose(tallies) == safe                # same false-OFF, less wasted ON
    with pytest.raises(ValueError):
        choose({})
