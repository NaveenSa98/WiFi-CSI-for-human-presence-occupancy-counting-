"""Compare OFF-timer rules on the recorded Room A days (offline replay, no live-test data).

In every rule the empty timer starts on a reading p_smooth < off_threshold. They differ in what
restarts a running timer:
- reset k (src/realtime/decision.py, off_reset_windows = k): one "occupied" reading
  (p_smooth >= on_threshold), or k non-empty readings in a row. "strict (reset 1)" is the rule used
  until 2026-12-21: any reading in the unsure band [off_threshold, on_threshold) restarts it.
  "reset 3" was chosen and deployed on 2026-12-21 (live runs: the strict rule never switched OFF
  because an empty room's p_smooth hovered around off_threshold).
- keep timer: only a reading at or above ``reset_at`` restarts it; readings in
  [off_threshold, reset_at) let it keep running. Two levels are compared:
  keep<0.5: reset_at = 0.5 (the presence model's own threshold; the rule proposed after the dry run);
  keep<on:  reset_at = on_threshold (only an "occupied" reading restarts the timer).
  reset_at is clipped to [off_threshold, on_threshold]: below off_threshold it would be the strict
  rule, and above on_threshold an "occupied" reading could not stop a switch OFF.

Two comparisons, on src/realtime/decision_replay.py's timelines and metrics:
A. the deployed configuration (models/roomA/decision_config.json) with each rule: the direct effect;
B. the full leave-one-day-out selection with each rule: each rule gets its own best configuration,
   chosen on three days and scored on the fourth, exactly as the deployed one was chosen.

Writes reports/tables/off_rule_compare.csv. Never writes the decision configuration.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import pandas as pd

from src.realtime.decision import DecisionConfig, PresenceDecider
from src.realtime.decision_replay import (CONFIG_OUT, DEFAULT_TABLE, TABLES_DIR, DeciderFactory, Tally,
                                          _config_columns, day_tally, evaluate, load_windows)

OUT_TABLE = TABLES_DIR / "off_rule_compare.csv"
SHOW = ["part", "rule", "held_out_day", "smooth_windows", "on_threshold", "off_threshold", "on_windows",
        "off_hold_s", "false_off_per_hour", "missed_on_share", "missed_on_share_still", "false_on_per_hour",
        "wasted_on_share", "wasted_on_share_quiet", "wasted_on_share_fan", "median_off_delay_s",
        "off_in_block_share", "median_on_delay_s", "switches_per_hour"]


class KeepTimerDecider(PresenceDecider):
    """PresenceDecider whose empty timer survives readings below ``reset_at`` (see the module docstring)."""

    def __init__(self, config: DecisionConfig | None = None, start_on: bool = False,
                 start_s: float = 0.0, *, reset_at: float) -> None:
        """reset_at: p_smooth at or above this restarts a running empty timer (clipped, see above).

        Raises ValueError unless 0 < reset_at <= 1.
        """
        if not 0.0 < reset_at <= 1.0:
            raise ValueError(f"reset_at must be in (0, 1], got {reset_at}")
        super().__init__(config, start_on=start_on, start_s=start_s)
        self.reset_at = min(max(reset_at, self.config.off_threshold), self.config.on_threshold)

    def _update_empty_timer(self, time_s: float, p_smooth: float) -> None:
        """Start on an "empty" reading; once running, only a reading >= reset_at restarts it."""
        if self._empty_since is None:
            if p_smooth < self.config.off_threshold:
                self._empty_since = time_s
        elif p_smooth >= self.reset_at:
            self._empty_since = None


def keep_timer(reset_at: float) -> DeciderFactory:
    """Factory for decision_replay: builds a KeepTimerDecider with this reset level
    (its own timer rule; the config's off_reset_windows is not used)."""
    def make(config: DecisionConfig, start_on: bool, start_s: float) -> PresenceDecider:
        """Fresh KeepTimerDecider (same arguments as PresenceDecider)."""
        return KeepTimerDecider(config, start_on, start_s, reset_at=reset_at)
    return make


def reset_after(windows: int) -> DeciderFactory:
    """Factory for decision_replay: a PresenceDecider with off_reset_windows = ``windows``
    (1 = the strict rule; the config's own value is replaced)."""
    def make(config: DecisionConfig, start_on: bool, start_s: float) -> PresenceDecider:
        """Fresh PresenceDecider with the given off_reset_windows."""
        return PresenceDecider(replace(config, off_reset_windows=windows), start_on, start_s)
    return make


RULES: dict[str, DeciderFactory] = {
    "strict (reset 1)": reset_after(1),      # any non-empty reading restarts the timer
    "reset 2": reset_after(2),
    "reset 3": reset_after(3),               # deployed from 2026-12-21
    "reset 4": reset_after(4),
    "keep<0.5": keep_timer(0.5),
    "keep<on": keep_timer(1.0),              # clipped to on_threshold
}


def deployed_config(path: Path = CONFIG_OUT) -> DecisionConfig:
    """The decision configuration the board runs (Room A)."""
    return DecisionConfig(**json.loads(path.read_text(encoding="utf-8"))["config"])


def _columns(config: DecisionConfig) -> dict[str, float]:
    """The configuration's table columns without off_reset_windows: the rule name sets the timer rule."""
    cols = _config_columns(config)
    cols.pop("off_reset_windows")
    return cols


def compare_fixed(windows: pd.DataFrame, config: DecisionConfig) -> pd.DataFrame:
    """Part A: every rule with one configuration; one row per rule and day plus pooled "all days"."""
    rows = []
    days = sorted(windows["session_id"].unique())
    for name, make in RULES.items():
        total = Tally()
        for d in days:
            t = day_tally(windows[windows["session_id"] == d], config, make)
            total = total.add(t)
            rows.append({"part": "A fixed", "rule": name, "held_out_day": d, **_columns(config), **t.metrics()})
        rows.append({"part": "A fixed", "rule": name, "held_out_day": "all days", **_columns(config),
                     **total.metrics()})
    return pd.DataFrame(rows)


def compare_selected(windows: pd.DataFrame) -> pd.DataFrame:
    """Part B: leave-one-day-out selection per rule; the pooled held-out row plus the all-days choice."""
    rows = []
    for name, make in RULES.items():
        _, held_out, final = evaluate(windows, make)
        pooled = held_out[(held_out["held_out_day"] == "all days") & (held_out["rules"] == "decision")]
        per_day = held_out[(held_out["held_out_day"] != "all days") & (held_out["rules"] == "decision")]
        for _, r in pd.concat([per_day, pooled]).iterrows():
            rows.append({"part": "B selected", "rule": name,
                         **r.drop(["rules", "off_reset_windows"], errors="ignore").to_dict()})
        rows.append({"part": "B chosen on all days", "rule": name, "held_out_day": "-", **_columns(final)})
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    """Command line: run both comparisons, save the table and print the pooled rows."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--table", type=Path, default=DEFAULT_TABLE, help="leave-one-day-out replay CSV")
    args = parser.parse_args(argv)

    windows = load_windows(args.table)
    table = pd.concat([compare_fixed(windows, deployed_config()), compare_selected(windows)],
                      ignore_index=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_TABLE, index=False)

    show = table[table["held_out_day"].isin(["all days", "-"])][SHOW]
    with pd.option_context("display.width", 300, "display.max_columns", None):
        print(show.round(3).to_string(index=False))
    print(f"\nsaved {OUT_TABLE}")


if __name__ == "__main__":
    main()
