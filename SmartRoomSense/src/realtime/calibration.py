"""Calibration for a new place: adapt the presence and count models with short labelled clips.

Method (notebooks/calibration.ipynb, cells 11-15; the recipe is saved in ``models/calibration``):

1. The user records the guided clips in the new place: empty room 2 min, then 1 person sitting still,
   1 person walking, 2 people sitting still, 2 people walking (1 min each).
2. The empty clip is also the Baseline: every window gets ``f_calc_decorr`` = 1 - Pearson correlation
   between its per-subcarrier profile and the empty-room profile.
3. Presence (LightGBM) and count (random forest) are retrained on the Room A windows + the clip windows,
   clip windows weighted as the recipe says.
4. The adapted models and the baseline are saved in one folder that ``predict.OccupancyModel`` loads.
   Count follows presence: the count model only chooses 1 or 2 people when presence says occupied.

Usage::

    recipe = load_recipe(PROJECT_ROOT / "models" / "calibration")
    recorder = ClipRecorder(recipe.steps)
    for step in recipe.steps:                       # the dashboard tells the user what to do
        recorder.start_step(step.name, start_s=stream_time_now)
        while not recorder.step_complete:
            for window in new_windows():
                recorder.add(window)
    clips = recorder.finish()                       # CalibrationError if a clip is too short
    save_adapted_model(recipe, clips, PROJECT_ROOT / "models" / "places" / "roomC", place="roomC")
    model = OccupancyModel(PROJECT_ROOT / "models" / "places" / "roomC")
"""


from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any

import joblib
import lightgbm
import numpy as np
import pandas as pd
import scipy
import sklearn
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier

from src.realtime.features import FEATURE_NAMES, window_features
from src.realtime.parse import N_SUBCARRIERS
from src.realtime.stream import FS_OUT, WARMUP_S, WINDOW_SAMPLES, Window


CAL_FEATURE = "f_calc_decorr"
BASELINE_S = 120.0
MIN_BASELINE_WINDOWS = 20
MIN_STEP_WINDOWS = 10                  # a 60 s clip gives about 23 windows; fewer than 10 = clip broken off
RECIPE_FILE = "calibration_config.json"
MODEL_CONFIG_FILE = "model_config.json"     # the file name predict.OccupancyModel reads
BASELINE_FILE = "baseline_profile.npy"
CLIP_WINDOWS_FILE = "clip_windows.csv"
COUNT_CLASSES = (0, 1, 2)


class CalibrationError(ValueError):
    """Calibration cannot go on: a broken recipe, too few clip windows, or a flat baseline profile."""


# ---------------------------------------------------------------------------------------------
# Baseline and f_calc_decorr
# ---------------------------------------------------------------------------------------------

def window_level(samples: np.ndarray) -> np.ndarray:
    """(100, 52) raw window -> (52,) per-subcarrier median over time, before normalisation.

    The median is taken in float32 and then cast to float64, as in the notebook.
    """
    if samples.shape != (WINDOW_SAMPLES, N_SUBCARRIERS):
        raise ValueError(f"expected window shape {(WINDOW_SAMPLES, N_SUBCARRIERS)}, got {samples.shape}")
    level = np.median(samples.astype(np.float32, copy=False), axis=0).astype(np.float64)
    if not np.isfinite(level).all():
        raise ValueError("window contains NaN or infinite values")
    return level


def _centred(profile: np.ndarray) -> tuple[np.ndarray, float]:
    """Profile minus its mean over subcarriers, and the norm of the result."""
    centred = profile - profile.mean()
    return centred, float(np.linalg.norm(centred))


@dataclass(frozen=True)
class Baseline:
    """Empty-room reference.

    profile:   (52,) median over the baseline windows of each window's ``window_level``.
    n_windows: number of windows the profile was built from.
    start_s:   start of the baseline period (stream time, seconds).
    end_s:     end of the last baseline window.
    """

    profile: np.ndarray
    n_windows: int
    start_s: float
    end_s: float

    def __post_init__(self) -> None:
        if self.profile.shape != (N_SUBCARRIERS,) or not np.isfinite(self.profile).all():
            raise CalibrationError(f"baseline profile must be {N_SUBCARRIERS} finite values")
        if _centred(self.profile)[1] == 0.0:
            raise CalibrationError("baseline profile is flat; correlation is undefined")

    def decorr_of_level(self, level: np.ndarray) -> float:
        """(52,) window level -> f_calc_decorr, in [0, 2]; 0 = same shape as the empty room.

        Raises ValueError if the window profile is flat (correlation undefined).
        """
        centred, norm = _centred(level)
        if norm == 0.0:
            raise ValueError("window profile is flat; correlation is undefined")
        ref, ref_norm = _centred(self.profile)
        return float(1.0 - centred @ ref / (norm * ref_norm))

    def decorr(self, samples: np.ndarray) -> float:
        """(100, 52) raw window -> f_calc_decorr (see ``decorr_of_level``)."""
        return self.decorr_of_level(window_level(samples))


class BaselineRecorder:
    """Collect the windows of one empty-room period and build a Baseline from them.

    A window belongs to the period if it lies fully inside [start_s, start_s + duration_s).
    The caller is responsible for the room being empty during the period.
    """

    def __init__(self, start_s: float = WARMUP_S, duration_s: float = BASELINE_S,
                 min_windows: int = MIN_BASELINE_WINDOWS) -> None:
        if duration_s <= 0:
            raise ValueError("duration_s must be > 0")
        if min_windows < 1:
            raise ValueError("min_windows must be >= 1")
        self.start_s = float(start_s)
        self.end_s = self.start_s + float(duration_s)
        self.min_windows = int(min_windows)
        self._levels: list[np.ndarray] = []
        self._last_end_s: float | None = None

    @property
    def n_windows(self) -> int:
        return len(self._levels)

    def add(self, window: Window) -> bool:
        """Add one window; return True if it was inside the period and was kept."""
        if window.start_s < self.start_s or window.end_s >= self.end_s:
            return False
        self._levels.append(window_level(window.samples))
        self._last_end_s = window.end_s
        return True

    def finish(self) -> Baseline:
        """Build the Baseline; CalibrationError if fewer than ``min_windows`` windows were kept."""
        if self.n_windows < self.min_windows:
            raise CalibrationError(f"only {self.n_windows} baseline windows, need {self.min_windows}")
        profile = np.median(np.stack(self._levels), axis=0)
        return Baseline(profile=profile, n_windows=self.n_windows,
                        start_s=self.start_s, end_s=float(self._last_end_s))


# ---------------------------------------------------------------------------------------------
# Recipe (models/calibration)
# ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class ClipStep:
    """One guided calibration step: what the user does, the true count, and how long it lasts."""

    name: str
    count: int
    seconds: float
    also_baseline: bool = False


@dataclass(frozen=True)
class Recipe:
    """The saved calibration method: clip steps, model settings and the Room A training windows."""

    directory: Path
    config: dict[str, Any]
    steps: tuple[ClipStep, ...]
    room_a: pd.DataFrame


def _parse_steps(raw_steps: list[dict[str, Any]]) -> tuple[ClipStep, ...]:
    """Recipe steps -> ClipSteps; exactly one empty step must also be the baseline."""
    steps = tuple(ClipStep(name=str(s["name"]), count=int(s["count"]), seconds=float(s["seconds"]),
                           also_baseline=bool(s.get("also_baseline", False))) for s in raw_steps)
    names = [s.name for s in steps]
    if len(set(names)) != len(names):
        raise CalibrationError(f"step names must be unique: {names}")
    for s in steps:
        if s.count not in COUNT_CLASSES:
            raise CalibrationError(f"step {s.name!r}: count must be one of {COUNT_CLASSES}")
        if s.seconds <= 0:
            raise CalibrationError(f"step {s.name!r}: seconds must be > 0")
    baseline_steps = [s for s in steps if s.also_baseline]
    if len(baseline_steps) != 1 or baseline_steps[0].count != 0:
        raise CalibrationError("exactly one step must be the baseline, and it must be an empty room")
    return steps


def load_recipe(recipe_dir: str | Path) -> Recipe:
    """Read ``calibration_config.json`` and the Room A windows from the recipe folder, and check them."""
    recipe_dir = Path(recipe_dir)
    try:
        config = json.loads((recipe_dir / RECIPE_FILE).read_text())
        steps = _parse_steps(config["clips"]["steps"])
        room_a = pd.read_csv(recipe_dir / config["training_windows"]["file"])
        p_cfg, c_cfg = config["presence"], config["count"]
        features = list(p_cfg["features"]) + list(c_cfg["features"])
        numbers = [float(p_cfg["clip_weight"]), float(c_cfg["clip_weight"]), float(p_cfg["threshold"])]
        settings_ok = isinstance(p_cfg["lightgbm"], dict) and isinstance(c_cfg["random_forest"], dict)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise CalibrationError(f"cannot read the calibration recipe in {recipe_dir}: {exc!r}") from exc

    if not settings_ok:
        raise CalibrationError("recipe model settings must be objects of parameter: value")
    if numbers[0] <= 0 or numbers[1] <= 0 or not 0.0 < numbers[2] < 1.0:
        raise CalibrationError("clip weights must be > 0 and the threshold between 0 and 1")
    unknown = sorted(set(features) - set(FEATURE_NAMES) - {CAL_FEATURE})
    if unknown:
        raise CalibrationError(f"recipe features not computed by features.py: {unknown}")
    missing = sorted((set(features) | {"presence", "count"}) - set(room_a.columns))
    if missing:
        raise CalibrationError(f"{config['training_windows']['file']}: missing columns {missing}")
    if not np.isfinite(room_a[list(dict.fromkeys(features))].to_numpy(dtype=np.float64)).all():
        raise CalibrationError("Room A windows contain NaN or infinite feature values")
    if not ((room_a["count"] > 0).astype(int) == room_a["presence"]).all():
        raise CalibrationError("Room A windows: presence must be 1 exactly when count > 0")
    return Recipe(directory=recipe_dir, config=config, steps=steps, room_a=room_a)


# ---------------------------------------------------------------------------------------------
# Clip recording
# ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class CalibrationClips:
    """Recorded clips of one place: the baseline and one labelled row per clip window.

    windows: columns step, count, presence, start_s, end_s, the 13 features and f_calc_decorr.
    """

    baseline: Baseline
    windows: pd.DataFrame


class _StepSpans:
    """Which windows belong to the step being recorded: those lying fully inside [start_s, start_s + seconds).

    Step timing of ClipRecorder (one training clip at a time). The step is complete once a window reaching its
    end arrives; that window is not kept.
    """

    def __init__(self, steps: Iterable[ClipStep]) -> None:
        self.steps = {s.name: s for s in steps}
        self._active: ClipStep | None = None
        self._start_s = 0.0
        self._complete = False

    @property
    def active_step(self) -> ClipStep | None:
        """The step being recorded, or None."""
        return self._active

    @property
    def step_complete(self) -> bool:
        """True once a window reaching the end of the active step has arrived (the step is fully recorded)."""
        return self._complete

    def _step(self, name: str) -> ClipStep:
        """The step called ``name``; KeyError if there is none."""
        if name not in self.steps:
            raise KeyError(f"unknown step {name!r}; steps are {list(self.steps)}")
        return self.steps[name]

    def _begin(self, name: str, start_s: float) -> ClipStep:
        """Make ``name`` the active step from stream time ``start_s``."""
        step = self._step(name)
        self._active, self._start_s, self._complete = step, float(start_s), False
        return step

    def stop_step(self) -> None:
        """Stop recording; windows that arrive now are ignored until the next ``start_step``."""
        self._active = None

    def _forget_active(self, name: str) -> None:
        """Stop step ``name`` if it is the active one (part of discarding it)."""
        self._step(name)
        if self._active is not None and self._active.name == name:
            self._active, self._complete = None, False

    def _take(self, window: Window) -> ClipStep | None:
        """The active step if ``window`` lies fully inside it, else None (and notes a reached end)."""
        step = self._active
        if step is None:
            return None
        end_s = self._start_s + step.seconds
        if window.end_s >= end_s:
            self._complete = True
        if window.start_s < self._start_s or window.end_s >= end_s:
            return None
        return step


class ClipRecorder(_StepSpans):
    """Record the guided clips of a new place, one step at a time.

    ``start_step`` begins a step at a stream time; a window is kept for the step if it lies fully inside
    [start_s, start_s + seconds). Starting a step again throws away what it recorded before (a redo).
    The caller is responsible for the room matching the step (e.g. nobody inside during "empty room").
    """

    def __init__(self, steps: Iterable[ClipStep], min_step_windows: int = MIN_STEP_WINDOWS) -> None:
        steps = list(steps)
        _parse_steps([asdict(s) for s in steps])                       # same checks as the recipe
        super().__init__(steps)
        if min_step_windows < 1:
            raise ValueError("min_step_windows must be >= 1")
        self.min_step_windows = int(min_step_windows)
        self._rows: dict[str, list[dict[str, Any]]] = {}
        self._levels: dict[str, list[np.ndarray]] = {}
        self._baseline: BaselineRecorder | None = None

    def windows_recorded(self) -> dict[str, int]:
        """Number of windows kept so far, per step name."""
        return {name: len(rows) for name, rows in self._rows.items()}

    def start_step(self, name: str, start_s: float) -> None:
        """Begin (or redo) step ``name`` at stream time ``start_s``."""
        step = self._begin(name, start_s)
        self._rows.pop(name, None)                       # a redo moves the step to the end of the order
        self._levels.pop(name, None)
        self._rows[name], self._levels[name] = [], []
        if step.also_baseline:
            self._baseline = BaselineRecorder(start_s, step.seconds)

    def discard_step(self, name: str) -> None:
        """Forget everything step ``name`` recorded (a skipped or failed step), as if never started.

        Stops the step if it is the active one; discarding the baseline step also drops the baseline.
        """
        self._forget_active(name)
        self._rows.pop(name, None)
        self._levels.pop(name, None)
        if self.steps[name].also_baseline:
            self._baseline = None

    def add(self, window: Window) -> bool:
        """Offer one window; return True if it lies inside the active step and was kept."""
        step = self._take(window)
        if step is None:
            return False

        features = window_features(window.samples)          # both computed before storing, so a bad window
        level = window_level(window.samples)                 # raises without leaving rows and levels out of step
        self._rows[step.name].append({"step": step.name, "count": step.count, "presence": int(step.count > 0),
                                      "start_s": window.start_s, "end_s": window.end_s, **features})
        self._levels[step.name].append(level)
        if step.also_baseline:
            self._baseline.add(window)
        return True

    def finish(self) -> CalibrationClips:
        """Check the clips and add f_calc_decorr; CalibrationError if they cannot adapt the models.

        Steps that were never started are allowed (e.g. no 2 people at all), but every recorded step needs
        ``min_step_windows`` windows, the baseline step is required, and at least one step must have people
        (with only empty clips the clip weight would pull the models towards "empty" in this place). A count
        without clips still has its Room A windows, so all three classes are always trained; it is only not
        adapted to this place. Rows are in recording order (the order the steps were done), as in the notebook.
        """
        self._active = None
        short = {name: len(rows) for name, rows in self._rows.items() if len(rows) < self.min_step_windows}
        if short:
            raise CalibrationError(f"too few windows (need {self.min_step_windows}): {short}")
        if self._baseline is None:
            raise CalibrationError("the empty-room step (baseline) was not recorded")
        baseline = self._baseline.finish()
        counts = {self.steps[name].count for name in self._rows}
        if not counts & {c for c in COUNT_CLASSES if c > 0}:
            raise CalibrationError(f"clips must include at least one step with people; recorded counts "
                                   f"{sorted(counts)}")

        windows = pd.DataFrame([row for rows in self._rows.values() for row in rows])
        windows[CAL_FEATURE] = [baseline.decorr_of_level(level)
                                for levels in self._levels.values() for level in levels]
        return CalibrationClips(baseline=baseline, windows=windows)


@dataclass(frozen=True)
class ScriptPart:
    """One situation of the held-out test script; times are seconds from the start of the script.

    start_s / end_s:  the part's span (parts follow each other without a gap).
    scored_from_s:    start_s + the settle time: windows starting earlier are not kept, because people are
                      still changing position then (a window across a change has no single true count).
    """

    step: ClipStep
    start_s: float
    end_s: float
    scored_from_s: float


class HeldOutRecorder:
    """Record the held-out test as one scripted run: the situations back to back, in the given order.

    ``start`` begins the script at a stream time; part i then covers [start + offset_i, start + offset_i +
    seconds). A window is kept for a part if it lies fully inside [start + scored_from_s, start + end_s);
    the run is complete once a window reaches the end of the last part. The raw windows are kept (no
    features): every model to compare computes its own, including f_calc_decorr against its own baseline.
    The windows are kept apart from the training clips; no part is a baseline. The caller is responsible
    for the room following the script.
    """

    def __init__(self, steps: Iterable[ClipStep], settle_s: float) -> None:
        steps = list(steps)
        names = [s.name for s in steps]
        if not steps or len(set(names)) != len(names):
            raise CalibrationError(f"test steps must be at least one, with unique names: {names}")
        if settle_s < 0:
            raise CalibrationError("settle_s must be >= 0")
        window_span_s = (WINDOW_SAMPLES - 1) / FS_OUT
        parts, offset = [], 0.0
        for s in steps:
            if s.count not in COUNT_CLASSES or s.also_baseline or s.seconds - settle_s <= window_span_s:
                raise CalibrationError(f"test step {s.name!r}: count must be one of {COUNT_CLASSES}, it cannot "
                                       f"be a baseline, and a {window_span_s} s window must fit after settling")
            parts.append(ScriptPart(step=s, start_s=offset, end_s=offset + s.seconds,
                                    scored_from_s=offset + settle_s))
            offset += s.seconds
        self.parts: tuple[ScriptPart, ...] = tuple(parts)
        self.settle_s = float(settle_s)
        self.total_s = offset
        self.start_s: float | None = None
        self._running = False
        self._complete = False
        self._windows: dict[str, list[Window]] = {name: [] for name in names}

    @property
    def running(self) -> bool:
        """True between ``start`` and the end of the script (or ``stop``)."""
        return self._running

    @property
    def complete(self) -> bool:
        """True once a window reaching the end of the last part has arrived."""
        return self._complete

    def start(self, start_s: float) -> None:
        """Begin (or rerun) the script at stream time ``start_s``; a rerun drops every window recorded before."""
        self.start_s = float(start_s)
        self._running, self._complete = True, False
        self._windows = {name: [] for name in self._windows}

    def stop(self) -> None:
        """Stop recording; the windows kept so far stay (the caller decides which parts to trust)."""
        self._running = False

    def add(self, window: Window) -> ScriptPart | None:
        """Offer one window; return the part it was kept for, or None if it was not kept.

        Raises ValueError (and keeps nothing) for a window of the wrong shape or with NaN/inf values.
        """
        if not self._running:
            return None
        if window.end_s >= self.start_s + self.total_s:
            self._running, self._complete = False, True
            return None
        for part in self.parts:
            if self.start_s + part.scored_from_s <= window.start_s and window.end_s < self.start_s + part.end_s:
                if window.samples.shape != (WINDOW_SAMPLES, N_SUBCARRIERS) or not np.isfinite(window.samples).all():
                    raise ValueError("test window must be (100, 52) finite values")
                self._windows[part.step.name].append(window)
                return part
        return None

    def windows_recorded(self) -> dict[str, int]:
        """Number of windows kept so far, per part name (every part, in script order)."""
        return {name: len(windows) for name, windows in self._windows.items()}

    def discard_part(self, name: str) -> None:
        """Forget the windows of part ``name`` (e.g. too few of them to trust); KeyError if unknown."""
        if name not in self._windows:
            raise KeyError(f"unknown test part {name!r}; parts are {list(self._windows)}")
        self._windows[name] = []

    def recorded(self) -> list[tuple[ClipStep, list[Window]]]:
        """Each part that kept windows with its windows, in script order (copies of the lists)."""
        return [(part.step, list(self._windows[part.step.name])) for part in self.parts
                if self._windows[part.step.name]]


# ---------------------------------------------------------------------------------------------
# Adapted models
# ---------------------------------------------------------------------------------------------

def _fit_with_clips(room_a: pd.DataFrame, clips: pd.DataFrame, features: list[str], label: str,
                    clip_weight: float, model: Any) -> Any:
    """Train ``model`` on the Room A rows + the clip rows, clip rows weighted ``clip_weight``."""
    rows = pd.concat([room_a[features + [label]], clips[features + [label]]], ignore_index=True)
    weights = np.r_[np.ones(len(room_a)), np.full(len(clips), float(clip_weight))]
    return model.fit(rows[features], rows[label], sample_weight=weights)


def fit_adapted_models(recipe: Recipe, clips: CalibrationClips) -> tuple[LGBMClassifier, RandomForestClassifier]:
    """Presence and count models of the recipe, retrained on the Room A windows + this place's clips."""
    p_cfg, c_cfg = recipe.config["presence"], recipe.config["count"]
    presence = _fit_with_clips(recipe.room_a, clips.windows, list(p_cfg["features"]), "presence",
                               p_cfg["clip_weight"], LGBMClassifier(**p_cfg["lightgbm"], verbose=-1))
    count = _fit_with_clips(recipe.room_a, clips.windows, list(c_cfg["features"]), "count",
                            c_cfg["clip_weight"], RandomForestClassifier(**c_cfg["random_forest"], n_jobs=-1))
    if list(presence.classes_) != [0, 1]:
        raise CalibrationError(f"presence model classes {list(presence.classes_)}, expected [0, 1]")
    if [int(c) for c in count.classes_] != list(COUNT_CLASSES):
        raise CalibrationError(f"count model classes {list(count.classes_)}, expected {list(COUNT_CLASSES)}")
    return presence, count


def save_adapted_model(recipe: Recipe, clips: CalibrationClips, out_dir: str | Path, place: str,
                       overwrite: bool = False) -> Path:
    """Retrain on Room A + the clips and save a model folder that ``predict.OccupancyModel`` loads.

    Saved: presence_lgbm.joblib, count_rf.joblib, the baseline profile, the clip windows (for checking)
    and model_config.json. Raises FileExistsError if ``out_dir`` already holds a model and not ``overwrite``.
    """
    out_dir = Path(out_dir)
    if (out_dir / MODEL_CONFIG_FILE).exists() and not overwrite:
        raise FileExistsError(f"{out_dir} already holds a model; pass overwrite=True to replace it")
    presence, count = fit_adapted_models(recipe, clips)
    p_cfg, c_cfg = recipe.config["presence"], recipe.config["count"]

    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(presence, out_dir / "presence_lgbm.joblib")
    joblib.dump(count, out_dir / "count_rf.joblib")
    np.save(out_dir / BASELINE_FILE, clips.baseline.profile)
    clips.windows.to_csv(out_dir / CLIP_WINDOWS_FILE, index=False)

    config = {
        "created": date.today().isoformat(),
        "place": place,
        "method": recipe.config.get("method", ""),
        "recipe": str(recipe.directory),
        "presence": {"model_file": "presence_lgbm.joblib", "features": list(p_cfg["features"]),
                     "threshold": float(p_cfg["threshold"]), "settings": dict(p_cfg["lightgbm"]),
                     "clip_weight": float(p_cfg["clip_weight"])},
        "count": {"model_file": "count_rf.joblib", "features": list(c_cfg["features"]),
                  "follows_presence": True, "settings": dict(c_cfg["random_forest"]),
                  "clip_weight": float(c_cfg["clip_weight"])},
        "calibration": {"feature": CAL_FEATURE, "baseline_file": BASELINE_FILE,
                        "baseline_windows": clips.baseline.n_windows,
                        "baseline_start_s": clips.baseline.start_s, "baseline_end_s": clips.baseline.end_s},
        "training": {"room_a_windows": len(recipe.room_a), "clip_windows": len(clips.windows),
                     "clip_windows_per_step": clips.windows["step"].value_counts(sort=False).to_dict()},
        "versions": {"python_lightgbm": lightgbm.__version__, "scikit_learn": sklearn.__version__,
                     "scipy": scipy.__version__, "numpy": np.__version__},
    }
    (out_dir / MODEL_CONFIG_FILE).write_text(json.dumps(config, indent=2))
    return out_dir


def load_baseline(model_dir: str | Path, config: dict[str, Any]) -> Baseline | None:
    """Baseline saved with an adapted model, or None if the folder has none (e.g. the Room A models)."""
    cal = config.get("calibration", {})
    if "baseline_file" not in cal:
        return None
    return Baseline(profile=np.load(Path(model_dir) / cal["baseline_file"]),
                    n_windows=int(cal["baseline_windows"]),
                    start_s=float(cal["baseline_start_s"]), end_s=float(cal["baseline_end_s"]))
