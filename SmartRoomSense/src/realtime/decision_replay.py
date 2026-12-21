"""Replay the decision layer over the recorded Room A days.

Input: the leave-one-day-out replay table (``python -m src.realtime.replay --models lodo``): every
window of every Room A recording, predicted by models that never saw that day. Windows at the
recording edges (``end_trim``) are dropped, as in the notebook.

Timelines, built per day:
- occupied timeline: the day's occupied blocks (1 or 2 people, still or walking) back to back, in
  recording order. People are present the whole time, so every OFF is wrong.
- empty timeline: the day's empty blocks (quiet, and with a fan) back to back. Every ON is wrong.
Blocks are joined by re-timing: each block starts one step (2.5 s) after the previous one ends.
This is a simulation: the transitions between blocks were not recorded as one stream.

Single blocks, each with a fresh decider:
- walking block started OFF -> on-delay: time from the block's first window to the switch ON
  (someone came in: nobody enters a room without moving; the first window already needed 5 s of
  signal). Never ON = infinite.
- still block started OFF -> still_start_on_share: share that switched ON at all. This is the case
  "someone is already sitting still when the decider starts", reported as a limitation.
- empty block started ON -> off-delay: time from the first window to the switch OFF.

Each window stands for one step (2.5 s) of time. Metrics per day or pooled over days:
- false_off_per_hour: ON->OFF switches on the occupied timeline (started ON) per occupied hour.
- missed_on_share:    share of occupied time the device was OFF (also split into still / walk).
- false_on_per_hour:  OFF->ON switches on the empty timeline (started OFF) per empty hour.
- wasted_on_share:    share of empty time the device was ON. 1 - this = ON-time avoided versus a
                      device that is always on. Also split into quiet room / fan running.
- switches_per_hour:  all switches on both timelines per hour.
- median_on_delay_s, median_off_delay_s, off_in_block_share (empty blocks, 3 min long, that
  switched OFF before they ended), count_accuracy (raw window count vs majority vote).

Choosing the parameters without touching the test day: for each held-out day, the configuration
is chosen on the other three days by this rule, then scored on the held-out day:
  1. median on-delay <= MAX_ON_DELAY_S (if no configuration passes, all are kept);
  2. fewest false-OFF switches per occupied hour;
  3. then the lowest wasted-ON share;
  4. then the shortest median on-delay.
The configuration saved for the board is chosen the same way on all four days.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from src.realtime.decision import DecisionConfig, PresenceDecider
from src.realtime.replay import PROJECT_ROOT, load_manifest
from src.realtime.stream import FS_OUT, STEP_SAMPLES

STEP_S = STEP_SAMPLES / FS_OUT                      # 2.5 s between windows
MAX_ON_DELAY_S = 30.0                               # rule 1: a light must come on within about 30 s
DEFAULT_TABLE = PROJECT_ROOT / "reports" / "tables" / "replay_lodo.csv"
TABLES_DIR = PROJECT_ROOT / "reports" / "tables"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
CONFIG_OUT = PROJECT_ROOT / "models" / "roomA" / "decision_config.json"
# Builds a fresh decider from (config, start_on, start_s); PresenceDecider itself is the default.
DeciderFactory = Callable[[DecisionConfig, bool, float], PresenceDecider]
REQUIRED = ("file", "session_id", "block", "true_count", "true_presence", "activity",
            "end_s", "end_trim", "p_occupied", "count")

GRID: dict[str, tuple] = {
    "smooth_windows": (1, 4, 8),
    "thresholds": ((0.5, 0.5), (0.6, 0.4)),         # (on, off)
    "on_windows": (1, 2, 3),
    "off_hold_s": (30.0, 60.0, 120.0, 180.0),
}


def grid_configs() -> list[DecisionConfig]:
    """Every configuration in GRID (other parameters at their defaults)."""
    configs = []
    for smooth, (on, off), on_windows, hold in itertools.product(
            GRID["smooth_windows"], GRID["thresholds"], GRID["on_windows"], GRID["off_hold_s"]):
        configs.append(DecisionConfig(smooth_windows=smooth, on_threshold=on, off_threshold=off,
                                      on_windows=on_windows, off_hold_s=hold))
    return configs


def load_windows(path: str | Path = DEFAULT_TABLE) -> pd.DataFrame:
    """Room A windows of the replay table, edges dropped, ordered by recording start and time.

    Raises ValueError if columns are missing or a file is not in the manifest.
    """
    table = pd.read_csv(path)
    missing = sorted(set(REQUIRED) - set(table.columns))
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    table = table[table["session_id"].str.startswith("roomA") & ~table["end_trim"].astype(bool)].copy()
    if table.empty:
        raise ValueError(f"{path}: no Room A windows")

    starts = load_manifest()["start"]
    unknown = sorted(set(table["file"]) - set(starts.index))
    if unknown:
        raise ValueError(f"files not in the manifest: {unknown}")
    table["file_start"] = table["file"].map(starts)
    return table.sort_values(["session_id", "file_start", "end_s"]).reset_index(drop=True)


def join_blocks(windows: pd.DataFrame) -> pd.DataFrame:
    """Windows of several blocks (already in recording order) -> one timeline with a new ``time_s``.

    Inside a block, the spacing of the windows is kept; block k+1 starts one step after block k.
    """
    parts = []
    next_first = STEP_S
    for _, block in windows.groupby("file", sort=False):
        block = block.sort_values("end_s")
        time_s = block["end_s"] - block["end_s"].iloc[0] + next_first
        parts.append(block.assign(time_s=time_s.to_numpy()))
        next_first = float(time_s.iloc[-1]) + STEP_S
    if not parts:
        raise ValueError("no windows to join")
    return pd.concat(parts, ignore_index=True)


def run_decider(timeline: pd.DataFrame, config: DecisionConfig, start_on: bool,
                make: DeciderFactory = PresenceDecider) -> pd.DataFrame:
    """Feed a timeline (``time_s``, ``p_occupied``, ``count``) to a fresh decider built by ``make``.

    Returns one row per window: device_on, vote_count, changed.
    """
    decider = make(config, start_on, float(timeline["time_s"].iloc[0]))
    rows = [decider.update(t, p, c) for t, p, c in
            zip(timeline["time_s"].to_numpy(float), timeline["p_occupied"].to_numpy(float),
                timeline["count"].to_numpy(int))]
    return pd.DataFrame({"device_on": [r.device_on for r in rows],
                         "vote_count": [r.count for r in rows],
                         "changed": [r.changed for r in rows]}, index=timeline.index)


def first_switch_delay(timeline: pd.DataFrame, run: pd.DataFrame, to_on: bool) -> float:
    """Seconds from the first window to the first window whose state is ``to_on``; inf if never."""
    hits = run.index[run["device_on"] == to_on]
    if len(hits) == 0:
        return math.inf
    return float(timeline.loc[hits[0], "time_s"] - timeline["time_s"].iloc[0])


@dataclass
class Tally:
    """Sums over one or more days, from which every metric is computed (so days can be pooled)."""

    occupied_s: float = 0.0
    missed_s: float = 0.0
    still_s: float = 0.0
    still_missed_s: float = 0.0
    walk_s: float = 0.0
    walk_missed_s: float = 0.0
    false_off: int = 0
    empty_s: float = 0.0
    wasted_s: float = 0.0
    quiet_s: float = 0.0
    quiet_wasted_s: float = 0.0
    fan_s: float = 0.0
    fan_wasted_s: float = 0.0
    false_on: int = 0
    switches: int = 0
    count_windows: int = 0
    count_raw_right: int = 0
    count_vote_right: int = 0
    on_delays: list[float] = field(default_factory=list)          # walking blocks started OFF
    still_on_delays: list[float] = field(default_factory=list)    # still blocks started OFF
    off_delays: list[float] = field(default_factory=list)

    def add(self, other: Tally) -> Tally:
        """Return the pooled sum of two tallies."""
        merged = Tally()
        for name in self.__dataclass_fields__:
            setattr(merged, name, getattr(self, name) + getattr(other, name))
        return merged

    def metrics(self) -> dict[str, float]:
        """Rates and shares (see the module docstring); NaN where there is nothing to divide by."""
        def share(part: float, whole: float) -> float:
            return part / whole if whole > 0 else math.nan

        hours = (self.occupied_s + self.empty_s) / 3600
        return {
            "false_off_per_hour": share(self.false_off, self.occupied_s / 3600),
            "missed_on_share": share(self.missed_s, self.occupied_s),
            "missed_on_share_still": share(self.still_missed_s, self.still_s),
            "missed_on_share_walk": share(self.walk_missed_s, self.walk_s),
            "false_on_per_hour": share(self.false_on, self.empty_s / 3600),
            "wasted_on_share": share(self.wasted_s, self.empty_s),
            "wasted_on_share_quiet": share(self.quiet_wasted_s, self.quiet_s),
            "wasted_on_share_fan": share(self.fan_wasted_s, self.fan_s),
            "switches_per_hour": share(self.switches, hours),
            "median_on_delay_s": float(np.median(self.on_delays)) if self.on_delays else math.nan,
            "on_within_limit_share": share(sum(d <= MAX_ON_DELAY_S for d in self.on_delays),
                                           len(self.on_delays)),
            "still_start_on_share": share(sum(math.isfinite(d) for d in self.still_on_delays),
                                          len(self.still_on_delays)),
            "median_off_delay_s": float(np.median(self.off_delays)) if self.off_delays else math.nan,
            "off_in_block_share": share(sum(math.isfinite(d) for d in self.off_delays), len(self.off_delays)),
            "count_accuracy_raw": share(self.count_raw_right, self.count_windows),
            "count_accuracy_vote": share(self.count_vote_right, self.count_windows),
            "occupied_min": self.occupied_s / 60,
            "empty_min": self.empty_s / 60,
        }


def day_tally(day: pd.DataFrame, config: DecisionConfig, make: DeciderFactory = PresenceDecider) -> Tally:
    """Replay one day's windows with one configuration (deciders built by ``make``) and add up
    everything ``Tally`` needs."""
    occupied = day[day["true_presence"] == 1]
    empty = day[day["true_presence"] == 0]
    if occupied.empty or empty.empty:
        raise ValueError(f"day {day['session_id'].iloc[0]} needs both empty and occupied blocks")
    t = Tally()

    occ_line = join_blocks(occupied)
    occ_run = run_decider(occ_line, config, start_on=True, make=make)
    off = ~occ_run["device_on"]
    still = occ_line["activity"] == "still"
    walk = occ_line["activity"] == "walk"
    t.occupied_s = len(occ_line) * STEP_S
    t.missed_s = float(off.sum()) * STEP_S
    t.still_s, t.still_missed_s = float(still.sum()) * STEP_S, float((off & still).sum()) * STEP_S
    t.walk_s, t.walk_missed_s = float(walk.sum()) * STEP_S, float((off & walk).sum()) * STEP_S
    t.false_off = int((occ_run["changed"] & off).sum())

    empty_line = join_blocks(empty)
    empty_run = run_decider(empty_line, config, start_on=False, make=make)
    on = empty_run["device_on"]
    quiet = empty_line["activity"] == "quiet"
    fan = empty_line["activity"] == "disturbance"
    t.empty_s = len(empty_line) * STEP_S
    t.wasted_s = float(on.sum()) * STEP_S
    t.quiet_s, t.quiet_wasted_s = float(quiet.sum()) * STEP_S, float((on & quiet).sum()) * STEP_S
    t.fan_s, t.fan_wasted_s = float(fan.sum()) * STEP_S, float((on & fan).sum()) * STEP_S
    t.false_on = int((empty_run["changed"] & empty_run["device_on"]).sum())
    t.switches = int(occ_run["changed"].sum() + empty_run["changed"].sum())

    for line, run in ((occ_line, occ_run), (empty_line, empty_run)):
        t.count_windows += len(line)
        t.count_raw_right += int((line["count"] == line["true_count"]).sum())
        t.count_vote_right += int((run["vote_count"] == line["true_count"]).sum())

    for _, block in occupied.groupby("file", sort=False):
        line = join_blocks(block)
        delay = first_switch_delay(line, run_decider(line, config, start_on=False, make=make), to_on=True)
        activity = block["activity"].iloc[0]
        if activity == "walk":
            t.on_delays.append(delay)
        elif activity == "still":
            t.still_on_delays.append(delay)
    for _, block in empty.groupby("file", sort=False):
        line = join_blocks(block)
        t.off_delays.append(first_switch_delay(line, run_decider(line, config, start_on=True, make=make),
                                                to_on=False))
    return t


def choose(tallies: dict[DecisionConfig, Tally]) -> DecisionConfig:
    """Apply the selection rule of the module docstring to pooled tallies (one per configuration)."""
    if not tallies:
        raise ValueError("no configurations to choose from")
    scored = {cfg: t.metrics() for cfg, t in tallies.items()}
    fast = [cfg for cfg, m in scored.items() if m["median_on_delay_s"] <= MAX_ON_DELAY_S]
    candidates = fast or list(scored)
    return min(candidates, key=lambda cfg: (scored[cfg]["false_off_per_hour"],
                                            scored[cfg]["wasted_on_share"],
                                            scored[cfg]["median_on_delay_s"]))


def _config_columns(config: DecisionConfig) -> dict[str, float]:
    """The tuned parameters of a configuration, as table columns."""
    c = asdict(config)
    return {k: c[k] for k in ("smooth_windows", "on_threshold", "off_threshold", "on_windows", "off_hold_s",
                              "off_reset_windows")}


def evaluate(windows: pd.DataFrame, make: DeciderFactory = PresenceDecider
             ) -> tuple[pd.DataFrame, pd.DataFrame, DecisionConfig]:
    """Run the grid and the leave-one-day-out choice (deciders built by ``make``).

    Returns (grid table pooled over all days, held-out table, configuration chosen on all days).
    The held-out table has one row per day for the raw decision and for the chosen rules, plus
    "all days" rows that pool the held-out results.
    """
    days = sorted(windows["session_id"].unique())
    if len(days) < 2:
        raise ValueError("need at least two days for leave-one-day-out")
    configs = grid_configs()
    raw = DecisionConfig.raw()
    per_day = {d: {cfg: day_tally(windows[windows["session_id"] == d], cfg,
                                make if cfg != raw else PresenceDecider)
                      for cfg in configs + [raw]}
               for d in days}

    def pooled(cfg: DecisionConfig, use: list[str]) -> Tally:
        total = Tally()
        for d in use:
            total = total.add(per_day[d][cfg])
        return total

    held_rows = []
    pooled_raw, pooled_chosen = Tally(), Tally()
    for d in days:
        train = [x for x in days if x != d]
        chosen = choose({cfg: pooled(cfg, train) for cfg in configs})
        pooled_raw = pooled_raw.add(per_day[d][raw])
        pooled_chosen = pooled_chosen.add(per_day[d][chosen])
        held_rows.append({"held_out_day": d, "rules": "raw", **_config_columns(raw), **per_day[d][raw].metrics()})
        held_rows.append({"held_out_day": d, "rules": "decision", **_config_columns(chosen),
                          **per_day[d][chosen].metrics()})
    held_rows.append({"held_out_day": "all days", "rules": "raw", **pooled_raw.metrics()})
    held_rows.append({"held_out_day": "all days", "rules": "decision", **pooled_chosen.metrics()})

    grid_rows = [{"rules": "raw" if cfg == raw else "decision", **_config_columns(cfg),
                  **pooled(cfg, days).metrics()} for cfg in configs + [raw]]
    final = choose({cfg: pooled(cfg, days) for cfg in configs})
    return pd.DataFrame(grid_rows), pd.DataFrame(held_rows), final


def save_config(config: DecisionConfig, path: Path = CONFIG_OUT) -> None:
    """Write the chosen configuration, with how it was chosen, as JSON (read later by the firmware export)."""
    payload = {
        "created": date.today().isoformat(),
        "source": "src/realtime/decision_replay.py on reports/tables/replay_lodo.csv (Room A, 4 days)",
        "rule": "median on-delay (walking in) <= %.0f s, then fewest false-OFF/h, lowest wasted-ON "
                "share, shortest on-delay" % MAX_ON_DELAY_S,
        "config": asdict(config),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def plot_day(windows: pd.DataFrame, day: str, config: DecisionConfig, path: Path) -> None:
    """Figure for one day: empty then occupied blocks joined, p_occupied, raw and decided state."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    part = windows[windows["session_id"] == day]
    if part.empty:
        raise ValueError(f"no windows for day {day}")
    line = join_blocks(pd.concat([part[part["true_presence"] == 0], part[part["true_presence"] == 1]]))
    raw = run_decider(line, DecisionConfig.raw(), start_on=False)
    decided = run_decider(line, config, start_on=False)
    minutes = line["time_s"] / 60

    fig, axes = plt.subplots(3, 1, figsize=(11, 5.5), sharex=True, height_ratios=[2, 1, 1])
    axes[0].plot(minutes, line["p_occupied"], lw=0.8, color="0.4", label="p_occupied (model)")
    axes[0].axhline(0.5, color="0.7", lw=0.8, ls="--")
    axes[0].fill_between(minutes, 0, 1, where=line["true_presence"] == 1, color="tab:green", alpha=0.12,
                         step="mid", label="people present (truth)")
    axes[0].set_ylabel("probability")
    axes[0].legend(loc="upper left", fontsize=8)
    axes[1].step(minutes, raw["device_on"].astype(int), where="post", color="tab:red")
    axes[1].set_ylabel("raw\nON/OFF")
    axes[2].step(minutes, decided["device_on"].astype(int), where="post", color="tab:blue")
    axes[2].set_ylabel("decision\nON/OFF")
    axes[2].set_xlabel("minutes (empty blocks, then occupied blocks, joined)")
    for ax in axes[1:]:
        ax.set_yticks([0, 1], ["OFF", "ON"])
        ax.set_ylim(-0.2, 1.2)
    fig.suptitle(f"{day}: raw per-window decision vs decision layer "
                 f"({int(raw['changed'].sum())} vs {int(decided['changed'].sum())} switches)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    """Command line: run the evaluation, save the tables, the chosen configuration and a figure."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--table", type=Path, default=DEFAULT_TABLE, help="leave-one-day-out replay CSV")
    parser.add_argument("--figure-day", default="roomA_d2_s1", help="day to plot")
    parser.add_argument("--no-save-config", action="store_true", help="do not write models/roomA/decision_config.json")
    args = parser.parse_args(argv)

    windows = load_windows(args.table)
    grid, held_out, final = evaluate(windows)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    grid.to_csv(TABLES_DIR / "decision_grid.csv", index=False)
    held_out.to_csv(TABLES_DIR / "decision_lodo.csv", index=False)
    plot_day(windows, args.figure_day, final, FIGURES_DIR / f"decision_timeline_{args.figure_day}.png")
    if not args.no_save_config:
        save_config(final)

    show = ["held_out_day", "rules", "smooth_windows", "on_threshold", "off_threshold", "on_windows",
            "off_hold_s", "false_off_per_hour", "missed_on_share", "missed_on_share_still",
            "false_on_per_hour", "wasted_on_share", "wasted_on_share_quiet", "wasted_on_share_fan",
            "switches_per_hour", "median_on_delay_s", "still_start_on_share", "off_in_block_share",
            "count_accuracy_raw", "count_accuracy_vote"]
    with pd.option_context("display.width", 250, "display.max_columns", None):
        print(held_out[show].round(3).to_string(index=False))
    print(f"\nconfiguration chosen on all days (saved for the board): {_config_columns(final)}")


if __name__ == "__main__":
    main()
