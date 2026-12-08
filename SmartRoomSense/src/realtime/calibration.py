"""Empty-room calibration for the optional calibrated mode (notebooks/calibration.ipynb, cells 5 and 8).

A baseline is the per-subcarrier amplitude profile of a quiet empty room. Each later window gets
``f_calc_decorr`` = 1 - Pearson correlation between its own profile and the baseline profile.

Usage::

    recorder = BaselineRecorder(start_s=stream_start_or_button_time)
    for window in windows:                      # room empty and quiet
        recorder.add(window)
    baseline = recorder.finish()                # CalibrationError if too few windows
    value = baseline.decorr(window.samples)     # -> features[CAL_FEATURE]
"""


from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.realtime.parse import N_SUBCARRIERS
from src.realtime.stream import WARMUP_S, WINDOW_SAMPLES, Window


CAL_FEATURE = "f_calc_decorr"
BASELINE_S =  120.0
MIN_BASELINE_WINDOWS = 20


class CalibrationError(ValueError):
    """A baseline cannot be built (too few windows, or a flat profile)."""


def window_level(samples: np.ndarray) -> np.ndarray:
    """(100, 52) raw window -> (52,) per-subcarrier median over time, before normalisation.

    The median is taken in float32 and then cast to float64, as in cell 5.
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

    def decorr(self, samples: np.ndarray) -> float:
        """(100, 52) raw window -> f_calc_decorr, in [0, 2]; 0 = same shape as the empty room.

        Raises ValueError if the window profile is flat (correlation undefined).
        """
        centred, norm = _centred(window_level(samples))
        if norm == 0.0:
            raise ValueError("window profile is flat; correlation is undefined")
        ref, ref_norm = _centred(self.profile)
        return float(1.0 - centred @ ref / (norm * ref_norm))


class BaselineRecorder:
    """Collect the windows of one calibration period and build a Baseline from them.

    A window belongs to the period if it lies fully inside [start_s, start_s + duration_s).
    The caller is responsible for the room being empty and quiet during the period.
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

    def is_complete(self, now_s: float) -> bool:
        """True once stream time has passed the end of the period."""
        return now_s >= self.end_s

    def finish(self) -> Baseline:
        """Build the Baseline; CalibrationError if fewer than ``min_windows`` windows were kept."""
        if self.n_windows < self.min_windows:
            raise CalibrationError(f"only {self.n_windows} baseline windows, need {self.min_windows}")
        profile = np.median(np.stack(self._levels), axis=0)
        return Baseline(profile=profile, n_windows=self.n_windows,
                        start_s=self.start_s, end_s=float(self._last_end_s))