"""Load a saved model folder and turn window features into presence and count predictions.

Two kinds of folder:
- ``models/roomA``: the base Room A models; presence and count are predicted independently
  (unless ``OccupancyModel(..., follows_presence=True)`` is used).
- an adapted folder from ``calibration.save_adapted_model``: the models also use f_calc_decorr against the
  saved baseline, and count follows presence (0 when presence says empty, otherwise the more likely of 1 and 2).
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import lightgbm
import numpy as np
import pandas as pd
import scipy
import sklearn

from src.realtime.calibration import CAL_FEATURE, load_baseline
from src.realtime.features import FEATURE_NAMES, window_features


CONFIG_FILE = "model_config.json"

class ModelConfigError(ValueError):
    """The model folder is incomplete or does not match the real-time features."""


@dataclass(frozen=True)
class Prediction:
    """Model outputs for one window.

    p_occupied:  LightGBM probability that someone is in the room.
    occupied:    p_occupied >= the saved threshold.
    count:       0, 1 or 2 people. Base models: the random-forest class with the highest probability.
                 Count follows presence: 0 if not occupied, else the more likely of 1 and 2.
    count_proba: random-forest probability of 0, 1 and 2 people, in that order.
    """

    p_occupied: float
    occupied: bool
    count: int
    count_proba: tuple[float, ...]


def _column_of(model: Any, label: int, name: str) -> int:
    classes = list(model.classes_)
    if label not in classes:
        raise ModelConfigError(f"{name} model has classes {classes}, expected class {label}")
    return classes.index(label)


def _check_features(model: Any, expected: list[str], name: str, known: tuple[str, ...]) -> None:
    unknown = [f for f in expected if f not in known]
    if unknown:
        raise ModelConfigError(f"{name} features not computed by features.py: {unknown}")
    trained = [str(f) for f in getattr(model, "feature_names_in_", [])]
    if trained != expected:
        raise ModelConfigError(f"{name} model was trained on {trained}, config says {expected}")


class OccupancyModel:
    """Presence (LightGBM) + count (random forest) models, as saved in one model folder.

    follows_presence: None = as saved in the folder's config; True/False overrides it (the dashboard
                      uses True for every model, so the count never contradicts presence).
    """

    def __init__(self, model_dir: str | Path, follows_presence: bool | None = None) -> None:
        model_dir = Path(model_dir)
        try:
            with (model_dir / CONFIG_FILE).open() as f:
                self.config: dict[str, Any] = json.load(f)
            presence, count = self.config["presence"], self.config["count"]
            self.presence_features: list[str] = list(presence["features"])
            self.count_features: list[str] = list(count["features"])
            self.threshold = float(presence["threshold"])
            saved_follows = bool(count.get("follows_presence", False))
            self.follows_presence = saved_follows if follows_presence is None else bool(follows_presence)
            self._presence = joblib.load(model_dir / presence["model_file"])
            self._count = joblib.load(model_dir / count["model_file"])
            self.baseline = load_baseline(model_dir, self.config)
        except (OSError, KeyError, ValueError, json.JSONDecodeError) as exc:
            raise ModelConfigError(f"cannot load models from {model_dir}: {exc!r}") from exc

        known = FEATURE_NAMES
        if "calibration" in self.config:
            if self.config["calibration"].get("feature") != CAL_FEATURE:
                raise ModelConfigError(f"calibration feature must be {CAL_FEATURE!r}")
            known = FEATURE_NAMES + (CAL_FEATURE,)
        _check_features(self._presence, self.presence_features, "presence", known)
        _check_features(self._count, self.count_features, "count", known)
        self._occupied_col = _column_of(self._presence, 1, "presence")
        self.count_classes = [int(c) for c in self._count.classes_]
        if self.follows_presence:
            self._one_col = _column_of(self._count, 1, "count")
            self._two_col = _column_of(self._count, 2, "count")
        if not 0.0 < self.threshold < 1.0:
            raise ModelConfigError(f"presence threshold must be between 0 and 1, got {self.threshold}")
        self._warn_on_version_change()

    @property
    def needs_baseline(self) -> bool:
        """True if the models use the calibration feature, so every window needs a Baseline."""
        return CAL_FEATURE in self.presence_features + self.count_features

    def features_of(self, samples: np.ndarray) -> dict[str, float]:
        """(100, 52) raw window (``stream.Window.samples``) -> every feature these models need.

        Adds f_calc_decorr against the saved baseline when the models use it.
        """
        features = window_features(samples)
        if self.needs_baseline:
            if self.baseline is None:
                raise ModelConfigError(f"the models use {CAL_FEATURE} but the folder has no saved baseline")
            features[CAL_FEATURE] = self.baseline.decorr(samples)
        return features

    def _warn_on_version_change(self) -> None:
        """Different library versions can change predictions slightly; say so, do not fail."""
        saved = self.config.get("versions", {})
        now = {"python_lightgbm": lightgbm.__version__, "scikit_learn": sklearn.__version__,
               "scipy": scipy.__version__, "numpy": np.__version__}
        changed = {k: (saved[k], v) for k, v in now.items() if k in saved and saved[k] != v}
        if changed:
            warnings.warn(f"library versions differ from training (saved, now): {changed}", stacklevel=3)

    def predict(self, features: Mapping[str, float]) -> Prediction:
        """Features of one window (``features.window_features``) -> Prediction."""
        return self.predict_many([features])[0]

    def predict_many(self, rows: Sequence[Mapping[str, float]]) -> list[Prediction]:
        """Features of several windows -> one Prediction each (faster than one call per window)."""
        if not rows:
            return []
        table = pd.DataFrame(list(rows))
        missing = sorted(set(self.presence_features + self.count_features) - set(table.columns))
        if missing:
            raise KeyError(f"missing features: {missing}")
        values = table[self.presence_features + self.count_features].to_numpy(dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError("features contain NaN or infinite values")

        p_occupied = self._presence.predict_proba(table[self.presence_features])[:, self._occupied_col]
        count_proba = self._count.predict_proba(table[self.count_features])
        return [
            Prediction(
                p_occupied=float(p),
                occupied=bool(p >= self.threshold),
                count=self._count_of(bool(p >= self.threshold), cp),
                count_proba=tuple(float(v) for v in cp),
            )
            for p, cp in zip(p_occupied, count_proba)
        ]

    def _count_of(self, occupied: bool, proba: np.ndarray) -> int:
        """People count from the random-forest probabilities (and presence, if count follows presence)."""
        if not self.follows_presence:
            return self.count_classes[int(np.argmax(proba))]
        if not occupied:
            return 0
        return 2 if proba[self._two_col] > proba[self._one_col] else 1      # a tie counts as 1, as in the notebook