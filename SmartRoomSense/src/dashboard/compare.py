"""Compare models on the held-out test windows of a calibration (feature 8b).

Every model predicts the same labelled test windows (recorded after training, never used for training
or the baseline), exactly as on the Live page (count follows presence). Reported per model:

    presence  balanced accuracy (the project's presence metric, sklearn as in the notebooks), plus its
              two errors as counts: missed people (said empty while someone was there) and false
              occupied (said occupied while the room was empty)
    count     macro F1 (sklearn ``average="macro"``, as in the notebooks) and the 3x3 confusion table
              (rows: true 0/1/2 people, columns: predicted 0/1/2)
    per step  windows with the right presence and the right count

A metric is None when the test cannot measure it: balanced accuracy needs both empty and occupied
windows, macro F1 needs at least two different true counts. No confidence interval is given:
neighbouring windows overlap by half, so they are not independent samples.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score

from src.realtime.calibration import COUNT_CLASSES, ClipStep
from src.realtime.predict import OccupancyModel, Prediction
from src.realtime.stream import Window

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Contender:
    """One model to compare: its role ("current" | "new"), how the page names it, and the model."""

    role: str
    label: str
    model: OccupancyModel


def _ratio(n: int, of: int) -> dict[str, int]:
    """An error as a count out of a total (the page shows "n / of")."""
    return {"n": int(n), "of": int(of)}


def _presence_scores(truth: np.ndarray, occupied: np.ndarray) -> dict[str, Any]:
    """Balanced accuracy and its two error counts; truth and occupied are 0/1 arrays."""
    positives, negatives = int(truth.sum()), int(len(truth) - truth.sum())
    missed = int(((truth == 1) & (occupied == 0)).sum())
    false_occupied = int(((truth == 0) & (occupied == 1)).sum())
    balanced = (float(balanced_accuracy_score(truth, occupied))
                if positives > 0 and negatives > 0 else None)
    return {"balanced_accuracy": balanced, "missed": _ratio(missed, positives),
            "false_occupied": _ratio(false_occupied, negatives)}


def _count_scores(truth: np.ndarray, counts: np.ndarray) -> dict[str, Any]:
    """Macro F1 (None with fewer than two true counts) and the 3x3 confusion table."""
    macro_f1 = (float(f1_score(truth, counts, average="macro", zero_division=0))
                if len(np.unique(truth)) >= 2 else None)
    table = confusion_matrix(truth, counts, labels=list(COUNT_CLASSES))
    return {"macro_f1": macro_f1, "confusion": table.astype(int).tolist()}


def _predict_all(contenders: Sequence[Contender], windows: list[Window]) -> tuple[list[list[Prediction]], list[bool]]:
    """Predictions of every contender for every window, and which windows all of them could score.

    A window whose features any model cannot compute (e.g. a flat profile for f_calc_decorr) is left
    out for all models, so every model is scored on exactly the same windows.
    """
    rows: list[list[dict[str, float] | None]] = []
    for contender in contenders:
        features: list[dict[str, float] | None] = []
        for window in windows:
            try:
                values = contender.model.features_of(window.samples)
                if not np.isfinite(list(values.values())).all():
                    raise ValueError("features contain NaN or infinite values")
                features.append(values)
            except ValueError as exc:
                log.warning("test window left out of the comparison: %s", exc)
                features.append(None)
        rows.append(features)
    usable = [all(r[i] is not None for r in rows) for i in range(len(windows))]
    predictions = [contender.model.predict_many([f for f, ok in zip(r, usable) if ok])
                   for contender, r in zip(contenders, rows)]
    return predictions, usable


def compare_models(contenders: Sequence[Contender],
                   recorded: Sequence[tuple[ClipStep, list[Window]]]) -> dict[str, Any]:
    """Score every contender on the recorded test steps (see the module docstring for the metrics).

    Returns {"windows", "skipped", "counts_tested", "steps": [{"name", "count", "windows",
    "results": [{"presence_ok", "count_ok"} per contender]}], "models": [{"role", "label",
    "presence": {...}, "count": {...}} per contender]}.
    """
    windows = [w for _, ws in recorded for w in ws]
    labels = [step.count for step, ws in recorded for _ in ws]
    names = [step.name for step, ws in recorded for _ in ws]
    predictions, usable = _predict_all(contenders, windows) if windows else ([[] for _ in contenders], [])

    truth = np.array([c for c, ok in zip(labels, usable) if ok], dtype=int)
    kept_names = [n for n, ok in zip(names, usable) if ok]
    models, per_model = [], []
    for contender, preds in zip(contenders, predictions):
        counts = np.array([p.count for p in preds], dtype=int)
        occupied = np.array([int(p.occupied) for p in preds], dtype=int)
        per_model.append((counts, occupied))
        has_data = len(truth) > 0
        models.append({
            "role": contender.role, "label": contender.label,
            "presence": _presence_scores((truth > 0).astype(int), occupied) if has_data else None,
            "count": _count_scores(truth, counts) if has_data else None,
        })

    steps = []
    for step, _ in recorded:
        mask = np.array([n == step.name for n in kept_names], dtype=bool)
        results = [{"presence_ok": int((occupied[mask] == int(step.count > 0)).sum()),
                    "count_ok": int((counts[mask] == step.count).sum())} for counts, occupied in per_model]
        steps.append({"name": step.name, "count": step.count, "windows": int(mask.sum()), "results": results})

    return {"windows": int(len(truth)), "skipped": int(len(windows) - len(truth)),
            "counts_tested": sorted({int(c) for c in truth}), "steps": steps, "models": models}
