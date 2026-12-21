"""Export one model folder (presence LightGBM + count random forest + decision settings) to C.

    python -m src.deploy.export_model                      # models/roomA -> firmware/components/smartroom_model
    python -m src.deploy.export_model --model-dir models/places/roomC     # a model adapted to a place
    python -m src.deploy.export_model --vectors DIR        # also write test vectors for the gcc check

Steps: load the folder -> flatten both models (``trees.py``) -> verify the flat trees against the
original ``predict_proba`` on every recorded window plus rows placed exactly on each split threshold
-> only if that passes, write ``sr_model_data.h`` / ``sr_model_data.c``.

Verification feeds both sides the same float32 feature values (the board computes float32 features).
It passes when every presence decision (p >= threshold) and every count is identical and the largest
probability difference is at most ``TOLERANCE``.

Models adapted to a place (``calibration.save_adapted_model``) also use f_calc_decorr. Their saved
baseline profile is exported as ``sr_baseline_profile`` (and is part of the model id); the board computes
the feature with smartroom_dsp/sr_calib.c. Such folders have no decision_config.json: they use the
Room A decision settings, which were chosen on Room A replays and are not tuned per place. Their
default verification rows are the rows they were trained on: the recipe's Room A windows
(models/calibration) plus the folder's clip windows.
"""

from __future__ import annotations

import argparse
import json
import sys
import zlib
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any

import joblib
import lightgbm
import numpy as np
import pandas as pd
import sklearn

from src.deploy.trees import LEAF, FlatForest, UnsupportedModelError, flatten_forest, flatten_lgbm
from src.realtime.calibration import CAL_FEATURE, CLIP_WINDOWS_FILE, CalibrationError, load_baseline
from src.realtime.decision import DecisionConfig
from src.realtime.features import FEATURE_NAMES
from src.realtime.parse import N_SUBCARRIERS

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_DIR = ROOT / "models" / "roomA"
DEFAULT_OUT_DIR = ROOT / "firmware" / "components" / "smartroom_model"
DEFAULT_DATA = ROOT / "data" / "processed" / "roomA" / "final_dataset.csv"
DECISION_FILE = "decision_config.json"
DEFAULT_DECISION = DEFAULT_MODEL_DIR / DECISION_FILE           # used by folders that have none (places)
CAL_ROOM_A_DATA = ROOT / "models" / "calibration" / "room_a_windows.csv"   # Room A rows with f_calc_decorr
HEADER_NAME = "sr_model_data.h"
SOURCE_NAME = "sr_model_data.c"
TOLERANCE = 1e-6            # largest allowed |probability difference| between flat trees and original model


class ExportError(RuntimeError):
    """The folder cannot be exported, or the exported trees do not reproduce the original models."""


@dataclass(frozen=True)
class Bundle:
    """Everything that goes into the C files for one model folder."""

    name: str                      # folder name, e.g. "roomA"
    model_dir: Path                # the folder itself
    model_id: str                  # name + CRC32 of the exported numbers, e.g. "roomA-1a2b3c4d"
    presence: FlatForest
    count: FlatForest
    threshold: float               # presence threshold on p_occupied
    decision: DecisionConfig
    decision_source: Path          # the decision_config.json the settings came from
    baseline: np.ndarray | None    # (52,) empty-room profile if the models use f_calc_decorr, else None
    presence_model: Any            # the original fitted models, kept for verification
    count_model: Any


@dataclass(frozen=True)
class Check:
    """Result of comparing one flat model with its original on a set of rows."""

    model: str
    rows: int
    max_abs_diff: float
    label_mismatches: int

    @property
    def passed(self) -> bool:
        """True when no label differs and the probabilities agree within TOLERANCE."""
        return self.label_mismatches == 0 and self.max_abs_diff <= TOLERANCE


def _load_json(path: Path) -> dict[str, Any]:
    """Read a JSON file, turning any read or parse problem into ExportError."""
    try:
        with path.open(encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        raise ExportError(f"cannot read {path}: {exc}") from exc


def _check_features(forest: FlatForest, expected: list[str], name: str, known: Sequence[str]) -> None:
    """The model's own feature order must equal the config's, and every feature must be in ``known``."""
    if list(forest.feature_names) != expected:
        raise ExportError(f"{name} model features {list(forest.feature_names)} differ from config {expected}")
    unknown = [f for f in expected if f not in known]
    if unknown:
        raise ExportError(f"{name} uses features the board cannot compute: {unknown}")


def _model_id(name: str, presence: FlatForest, count: FlatForest, threshold: float,
              decision: DecisionConfig, baseline: np.ndarray | None = None) -> str:
    """Folder name + CRC32 over every exported number, so the board reports exactly which models it runs.

    The baseline profile is included only when there is one, so the Room A id stays what it was.
    """
    crc = 0
    for forest in (presence, count):
        for arr in (forest.roots, forest.feature, forest.threshold, forest.left, forest.right, forest.leaf_values):
            crc = zlib.crc32(np.ascontiguousarray(arr).tobytes(), crc)
        crc = zlib.crc32(",".join(forest.feature_names).encode(), crc)
    crc = zlib.crc32(json.dumps([threshold, asdict(decision)], sort_keys=True).encode(), crc)
    if baseline is not None:
        crc = zlib.crc32(np.ascontiguousarray(baseline, dtype="<f8").tobytes(), crc)
    return f"{name}-{crc:08x}"


def _load_baseline(model_dir: Path, config: dict[str, Any], uses_baseline: bool) -> np.ndarray | None:
    """The folder's baseline profile if the models use f_calc_decorr (checked like predict.py does), else None."""
    if not uses_baseline:
        return None
    if config.get("calibration", {}).get("feature") != CAL_FEATURE:
        raise ExportError(f"the models use {CAL_FEATURE} but model_config.json has no matching calibration entry")
    try:
        baseline = load_baseline(model_dir, config)
    except (CalibrationError, KeyError, TypeError, ValueError, OSError) as exc:
        raise ExportError(f"cannot load the baseline of {model_dir}: {exc!r}") from exc
    if baseline is None:
        raise ExportError(f"the models use {CAL_FEATURE} but {model_dir} has no saved baseline")
    if baseline.profile.shape != (N_SUBCARRIERS,):        # also checked by Baseline; the C array needs it
        raise ExportError(f"baseline profile must have {N_SUBCARRIERS} values")
    return np.asarray(baseline.profile, dtype=np.float64)


def decision_path(model_dir: Path) -> Path:
    """The decision settings a folder uses: its own decision_config.json, else the Room A one."""
    own = Path(model_dir) / DECISION_FILE
    return own if own.exists() else DEFAULT_DECISION


def load_decision(model_dir: Path) -> DecisionConfig:
    """The DecisionConfig a folder uses (see decision_path); ExportError if it cannot be read."""
    try:
        return DecisionConfig(**_load_json(decision_path(model_dir))["config"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ExportError(f"bad decision settings for {model_dir}: {exc!r}") from exc


def exported_model_id(component_dir: Path = DEFAULT_OUT_DIR) -> str:
    """SR_MODEL_ID in a component's generated sr_model_data.h: the model the firmware will run."""
    header = component_dir / "include" / HEADER_NAME
    try:
        lines = header.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ExportError(f"cannot read {header}: {exc}") from exc
    for line in lines:
        if line.startswith("#define SR_MODEL_ID "):
            return line.split('"')[1]
    raise ExportError(f"SR_MODEL_ID not found in {header}")


def load_bundle(model_dir: Path) -> Bundle:
    """Load and check a model folder (model_config.json, both joblib models, decision settings, baseline).

    Decision settings: the folder's decision_config.json, else the Room A one (DEFAULT_DECISION).
    """
    config = _load_json(model_dir / "model_config.json")
    decision_source = decision_path(model_dir)
    try:
        presence_cfg, count_cfg = config["presence"], config["count"]
        threshold = float(presence_cfg["threshold"])
        presence_model = joblib.load(model_dir / presence_cfg["model_file"])
        count_model = joblib.load(model_dir / count_cfg["model_file"])
        decision = DecisionConfig(**_load_json(decision_source)["config"])
    except (KeyError, TypeError, ValueError, OSError) as exc:
        raise ExportError(f"cannot load {model_dir}: {exc!r}") from exc
    if not 0.0 < threshold < 1.0:
        raise ExportError(f"presence threshold must be between 0 and 1, got {threshold}")

    saved = config.get("versions", {})
    now = {"python_lightgbm": lightgbm.__version__, "scikit_learn": sklearn.__version__}
    changed = {k: (saved[k], v) for k, v in now.items() if k in saved and saved[k] != v}
    if changed:
        print(f"warning: library versions differ from training (saved, now): {changed}", file=sys.stderr)

    try:
        presence = flatten_lgbm(presence_model)
        count = flatten_forest(count_model)
        presence.check()
        count.check()
    except UnsupportedModelError as exc:
        raise ExportError(str(exc)) from exc
    known = (*FEATURE_NAMES, CAL_FEATURE)
    _check_features(presence, list(presence_cfg["features"]), "presence", known)
    _check_features(count, list(count_cfg["features"]), "count", known)
    if presence.kind != "lgbm_binary" or count.kind != "rf_mean":
        raise ExportError("expected a LightGBM presence model and a random-forest count model")
    baseline = _load_baseline(model_dir, config,
                              CAL_FEATURE in (*presence.feature_names, *count.feature_names))

    name = model_dir.name
    return Bundle(name=name, model_dir=model_dir, model_id=_model_id(name, presence, count, threshold, decision, baseline),
                  presence=presence, count=count, threshold=threshold, decision=decision,
                  decision_source=decision_source, baseline=baseline,
                  presence_model=presence_model, count_model=count_model)


def default_data(model_dir: Path, bundle: Bundle) -> pd.DataFrame:
    """Verification rows when --data is not given.

    Base models: the Room A feature table. Models with a baseline: the rows they were trained on, i.e.
    the recipe's Room A windows (which carry f_calc_decorr) plus the folder's clip windows if present.
    """
    if bundle.baseline is None:
        return pd.read_csv(DEFAULT_DATA)
    parts = [pd.read_csv(CAL_ROOM_A_DATA)]
    clips = model_dir / CLIP_WINDOWS_FILE
    if clips.exists():
        parts.append(pd.read_csv(clips))
    return pd.concat(parts, ignore_index=True)


# ----------------------------------------------------------------------------- verification

def float32_values(x: np.ndarray) -> np.ndarray:
    """Round features to float32 (what the board computes) and return them as float64 for the libraries."""
    return np.asarray(x, dtype=np.float64).astype(np.float32).astype(np.float64)


def threshold_rows(forest: FlatForest, base: np.ndarray) -> np.ndarray:
    """Rows that sit exactly on each split threshold and one float32 step above it.

    ``base`` is one feature row; each split changes only its own feature. These rows catch any
    rounding or ``<=`` versus ``<`` mistake in the threshold export.
    """
    base32 = np.asarray(base, dtype=np.float32)
    split = np.flatnonzero(forest.feature != LEAF)
    rows = np.repeat(base32[None, :], 2 * split.size, axis=0)
    t = forest.threshold[split]
    rows[0::2, forest.feature[split]] = t
    rows[1::2, forest.feature[split]] = np.nextafter(t, np.float32(np.inf))
    return rows.astype(np.float64)


def original_proba(model: Any, names: Sequence[str], x: np.ndarray) -> np.ndarray:
    """``predict_proba`` of the original fitted model on a float64 feature matrix."""
    return np.asarray(model.predict_proba(pd.DataFrame(x, columns=list(names))), dtype=np.float64)


def compare(name: str, forest: FlatForest, model: Any, x: np.ndarray, threshold: float | None) -> Check:
    """Flat trees vs original model on rows x (already float32 values).

    threshold: presence threshold (labels = p >= threshold); None for the count model (labels = argmax).
    """
    ref = original_proba(model, forest.feature_names, x)
    mine = forest.predict_proba(x)
    if threshold is None:
        mismatches = int((ref.argmax(axis=1) != mine.argmax(axis=1)).sum())
    else:
        mismatches = int(((ref[:, 1] >= threshold) != (mine[:, 1] >= threshold)).sum())
    return Check(name, int(x.shape[0]), float(np.abs(ref - mine).max()), mismatches)


def verify(bundle: Bundle, data: pd.DataFrame) -> list[Check]:
    """Compare both flat models with the originals on every data row and on the threshold rows."""
    checks = []
    for name, forest, model, threshold in (
        ("presence", bundle.presence, bundle.presence_model, bundle.threshold),
        ("count", bundle.count, bundle.count_model, None),
    ):
        missing = [f for f in forest.feature_names if f not in data.columns]
        if missing:
            raise ExportError(f"data file lacks {name} features {missing}")
        x = float32_values(data[list(forest.feature_names)].to_numpy())
        checks.append(compare(f"{name} (recorded windows)", forest, model, x, threshold))
        edge = threshold_rows(forest, np.median(x, axis=0))
        checks.append(compare(f"{name} (on each threshold)", forest, model, edge, threshold))
    return checks


# ----------------------------------------------------------------------------- C output

def c_float(value: float) -> str:
    """float32 value -> C float literal that parses back to exactly the same float (9 significant digits)."""
    v = np.float32(value)
    if not np.isfinite(v):
        raise ExportError(f"cannot write non-finite value {value} to C")
    text = f"{float(v):.9g}"
    if not any(ch in text for ch in ".e"):
        text += ".0"
    return text + "f"


def c_double(value: float) -> str:
    """Python float -> C double literal that parses back to exactly the same double."""
    text = repr(float(value))
    return text if any(ch in text for ch in ".e") else text + ".0"


def _wrap(items: Sequence[str], per_line: int, indent: str = "    ") -> str:
    """Join C initialiser items, ``per_line`` per line."""
    lines = [", ".join(items[i:i + per_line]) for i in range(0, len(items), per_line)]
    return ",\n".join(indent + line for line in lines)


def _forest_c(prefix: str, forest: FlatForest, kind: str) -> str:
    """C arrays and the sr_forest_t for one model."""
    nodes = [f"{{{int(f)}, {int(lo)}, {int(r)}, {c_float(t)}}}"
             for f, lo, r, t in zip(forest.feature, forest.left, forest.right, forest.threshold)]
    leaves = [c_float(v) for v in forest.leaf_values.ravel()]
    roots = [str(int(r)) for r in forest.roots]
    return (
        f"static const int32_t {prefix}_roots[{forest.n_trees}] = {{\n{_wrap(roots, 16)}\n}};\n\n"
        f"/* {{feature, left, right, threshold}}; feature {LEAF} = leaf whose `left` is its row in leaf_values */\n"
        f"static const sr_node_t {prefix}_nodes[{forest.n_nodes}] = {{\n{_wrap(nodes, 4)}\n}};\n\n"
        f"static const float {prefix}_leaf_values[{len(leaves)}] = {{\n{_wrap(leaves, 6)}\n}};\n\n"
        f"const sr_forest_t sr_{prefix}_model = {{\n"
        f"    .kind = {kind},\n"
        f"    .n_features = {len(forest.feature_names)},\n"
        f"    .n_trees = {forest.n_trees},\n"
        f"    .n_nodes = {forest.n_nodes},\n"
        f"    .n_leaves = {forest.leaf_values.shape[0]},\n"
        f"    .n_outputs = {forest.n_outputs},\n"
        f"    .sigmoid_scale = {c_float(forest.sigmoid_scale)},\n"
        f"    .roots = {prefix}_roots,\n"
        f"    .nodes = {prefix}_nodes,\n"
        f"    .leaf_values = {prefix}_leaf_values,\n"
        f"}};\n"
    )


def _shown(path: Path) -> str:
    """Path for the generated comments: relative to the project (forward slashes), else as given."""
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _baseline_header(b: Bundle) -> str:
    """Header lines that say whether the models use f_calc_decorr, and declare the profile if they do."""
    head = "/* Calibration: 1 if the models use f_calc_decorr against sr_baseline_profile (a place model). */\n"
    if b.baseline is None:
        return head + "#define SR_MODEL_USES_BASELINE 0\n"
    return (head + "#define SR_MODEL_USES_BASELINE 1\n"
            f"#define SR_BASELINE_N {b.baseline.size}\n"
            "extern const double sr_baseline_profile[SR_BASELINE_N];   /* empty-room level per subcarrier */\n")


def _baseline_source(b: Bundle) -> str:
    """The baseline profile array (exact doubles), or nothing for models without one."""
    if b.baseline is None:
        return ""
    if not np.isfinite(b.baseline).all():
        raise ExportError("cannot write a non-finite baseline value to C")
    values = _wrap([c_double(v) for v in b.baseline], 4)
    return f"\nconst double sr_baseline_profile[SR_BASELINE_N] = {{\n{values}\n}};\n"


def render_header(b: Bundle) -> str:
    """Contents of sr_model_data.h: model id, feature order, threshold, count classes, decision settings,
    and the calibration baseline (if any)."""
    d = b.decision
    guard = "SR_MODEL_DATA_H"
    decision_from = _shown(b.decision_source)
    return f"""/*
 * {HEADER_NAME} - GENERATED by `python -m src.deploy.export_model` from {_shown(b.model_dir)}. Do not edit.
 */
#ifndef {guard}
#define {guard}

#include "sr_trees.h"

#ifdef __cplusplus
extern "C" {{
#endif

#define SR_MODEL_ID "{b.model_id}"

/* Presence: LightGBM, occupied when p_occupied >= SR_PRESENCE_THRESHOLD. */
#define SR_PRESENCE_N_FEATURES {len(b.presence.feature_names)}
#define SR_PRESENCE_THRESHOLD {c_double(b.threshold)}
extern const sr_forest_t sr_presence_model;
extern const char *const sr_presence_feature_names[SR_PRESENCE_N_FEATURES];

/* Count: random forest; class index -> people via sr_count_classes. */
#define SR_COUNT_N_FEATURES {len(b.count.feature_names)}
#define SR_COUNT_N_CLASSES {len(b.count.classes)}
extern const sr_forest_t sr_count_model;
extern const char *const sr_count_feature_names[SR_COUNT_N_FEATURES];
extern const int32_t sr_count_classes[SR_COUNT_N_CLASSES];

{_baseline_header(b)}
/* Decision layer (src/realtime/decision.py, {decision_from}). */
#define SR_DECISION_SMOOTH_WINDOWS {d.smooth_windows}
#define SR_DECISION_ON_THRESHOLD {c_double(d.on_threshold)}
#define SR_DECISION_OFF_THRESHOLD {c_double(d.off_threshold)}
#define SR_DECISION_ON_WINDOWS {d.on_windows}
#define SR_DECISION_OFF_HOLD_S {c_double(d.off_hold_s)}
#define SR_DECISION_FAULT_AFTER_S {c_double(d.fault_after_s)}
#define SR_DECISION_COUNT_WINDOWS {d.count_windows}
#define SR_DECISION_OFF_RESET_WINDOWS {d.off_reset_windows}
#define SR_DECISION_OFF_RESET_SPIKE_WINDOWS {d.off_reset_spike_windows}

#ifdef __cplusplus
}}
#endif

#endif /* {guard} */
"""


def render_source(b: Bundle) -> str:
    """Contents of sr_model_data.c: the node, leaf and root arrays of both models."""
    names = lambda forest: _wrap([f'"{n}"' for n in forest.feature_names], 1)   # noqa: E731
    classes = ", ".join(str(c) for c in b.count.classes)
    return f"""/*
 * {SOURCE_NAME} - GENERATED by `python -m src.deploy.export_model` from {_shown(b.model_dir)}. Do not edit.
 * Model id {b.model_id}. Presence: {b.presence.n_trees} trees, {b.presence.n_nodes} nodes.
 * Count: {b.count.n_trees} trees, {b.count.n_nodes} nodes. Thresholds are the largest float32 <= the trained ones.
 */
#include "{HEADER_NAME}"

const char *const sr_presence_feature_names[SR_PRESENCE_N_FEATURES] = {{
{names(b.presence)}
}};

const char *const sr_count_feature_names[SR_COUNT_N_FEATURES] = {{
{names(b.count)}
}};

const int32_t sr_count_classes[SR_COUNT_N_CLASSES] = {{{classes}}};
{_baseline_source(b)}
/* ---- presence (LightGBM) ---- */
{_forest_c("presence", b.presence, "SR_LGBM_BINARY")}
/* ---- count (random forest) ---- */
{_forest_c("count", b.count, "SR_RF_MEAN")}"""


def write_c(b: Bundle, out_dir: Path) -> tuple[Path, Path]:
    """Write sr_model_data.h (into out_dir/include) and sr_model_data.c (into out_dir)."""
    header, source = out_dir / "include" / HEADER_NAME, out_dir / SOURCE_NAME
    header.parent.mkdir(parents=True, exist_ok=True)
    header.write_text(render_header(b), encoding="utf-8", newline="\n")
    source.write_text(render_source(b), encoding="utf-8", newline="\n")
    return header, source


# ----------------------------------------------------------------------------- test vectors

def write_vectors(b: Bundle, data: pd.DataFrame, out_dir: Path) -> tuple[Path, Path]:
    """Write presence.csv and count.csv for the gcc check, with the ORIGINAL models' outputs as expected.

    presence.csv: features..., p_occupied          count.csv: features..., p_class0..., best_class_index
    Rows: every recorded window, then the threshold rows. Features use 9 significant digits (exact float32).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, forest, model in (("presence", b.presence, b.presence_model), ("count", b.count, b.count_model)):
        x = float32_values(data[list(forest.feature_names)].to_numpy())
        x = np.vstack([x, threshold_rows(forest, np.median(x, axis=0))])
        ref = original_proba(model, forest.feature_names, x)
        if name == "presence":
            expected, cols = ref[:, 1:2], ["p_occupied"]
        else:
            expected = np.column_stack([ref, ref.argmax(axis=1)])
            cols = [f"p_class{c}" for c in forest.classes] + ["best_class_index"]
        path = out_dir / f"{name}.csv"
        with path.open("w", encoding="utf-8", newline="\n") as f:
            f.write(",".join(list(forest.feature_names) + cols) + "\n")
            for row, exp in zip(x, expected):
                f.write(",".join([f"{v:.9g}" for v in row] + [f"{v:.17g}" for v in exp]) + "\n")
        paths.append(path)
    return paths[0], paths[1]


# ----------------------------------------------------------------------------- CLI

def main(argv: Sequence[str] | None = None) -> int:
    """Command line entry point; returns the process exit code (0 = exported and verified)."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR, help="model folder to export")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR, help="ESP-IDF component folder")
    parser.add_argument("--data", type=Path, default=None,
                        help="feature table used for verification (default: see default_data)")
    parser.add_argument("--vectors", type=Path, default=None, help="also write gcc test vectors to this folder")
    args = parser.parse_args(argv)

    try:
        bundle = load_bundle(args.model_dir)
        data = pd.read_csv(args.data) if args.data is not None else default_data(args.model_dir, bundle)
        checks = verify(bundle, data)
    except (ExportError, OSError, pd.errors.ParserError) as exc:
        print(f"export failed: {exc}", file=sys.stderr)
        return 1

    print(f"model id {bundle.model_id}  (exported {date.today().isoformat()})")
    print(f"  decision settings from {_shown(bundle.decision_source)}")
    print(f"  calibration baseline: {'exported (f_calc_decorr on the board)' if bundle.baseline is not None else 'none'}")
    for c in checks:
        print(f"  {c.model:<28} rows {c.rows:>5}  max |dp| {c.max_abs_diff:.2e}  "
              f"label mismatches {c.label_mismatches}  {'OK' if c.passed else 'FAIL'}")
    if not all(c.passed for c in checks):
        print("export failed: the flat trees do not reproduce the original models; nothing written",
              file=sys.stderr)
        return 1

    header, source = write_c(bundle, args.out)
    kb = lambda f: (f.n_nodes * 16 + f.leaf_values.size * 4 + f.n_trees * 4) / 1024    # noqa: E731
    print(f"wrote {header}\nwrote {source}")
    print(f"  presence: {bundle.presence.n_trees} trees, {bundle.presence.n_nodes} nodes, ~{kb(bundle.presence):.1f} KB")
    print(f"  count:    {bundle.count.n_trees} trees, {bundle.count.n_nodes} nodes, ~{kb(bundle.count):.1f} KB")
    print(f"  decision: {asdict(bundle.decision)}")
    if args.vectors is not None:
        for path in write_vectors(bundle, data, args.vectors):
            print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
