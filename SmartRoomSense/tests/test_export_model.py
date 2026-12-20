"""Tests for the model export to C (src/deploy/trees.py, src/deploy/export_model.py).

Most tests build a small synthetic model folder, so they do not depend on the trained Room A models.
The gcc test compiles the real C walker with the generated data and is skipped when gcc is not found.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier

from src.deploy import export_model as ex
from src.deploy.trees import (LEAF, FlatForest, UnsupportedModelError, _add_lgbm_node, _Builder,
                              _sigmoid_scale, flatten_forest, flatten_lgbm, threshold_f32)
from src.realtime.calibration import CAL_FEATURE
from src.realtime.features import FEATURE_NAMES
from src.realtime.parse import N_SUBCARRIERS

PRESENCE_FEATURES = list(FEATURE_NAMES[:5])
COUNT_FEATURES = list(FEATURE_NAMES[5:9])
FIRMWARE = Path(__file__).resolve().parents[1] / "firmware"
COMPONENT = FIRMWARE / "components" / "smartroom_model"
ROOM_A = Path(__file__).resolve().parents[1] / "models" / "roomA"


def synthetic_data(n: int = 400, seed: int = 0) -> pd.DataFrame:
    """Random feature table with labels that depend on a few features."""
    rng = np.random.default_rng(seed)
    data = pd.DataFrame(rng.normal(size=(n, len(FEATURE_NAMES))), columns=list(FEATURE_NAMES))
    data["y_presence"] = (data[PRESENCE_FEATURES[0]] + 0.5 * rng.normal(size=n) > 0).astype(int)
    data["y_count"] = np.digitize(data[COUNT_FEATURES[0]] + data[COUNT_FEATURES[1]], [-0.5, 0.8])
    return data


@pytest.fixture(scope="module")
def models() -> tuple[LGBMClassifier, RandomForestClassifier, pd.DataFrame]:
    """A small fitted LightGBM presence model, random-forest count model, and their data."""
    data = synthetic_data()
    lgbm = LGBMClassifier(n_estimators=20, max_depth=3, num_leaves=7, min_child_samples=5, verbose=-1)
    lgbm.fit(data[PRESENCE_FEATURES], data["y_presence"])
    rf = RandomForestClassifier(n_estimators=15, max_depth=4, random_state=0)
    rf.fit(data[COUNT_FEATURES], data["y_count"])
    return lgbm, rf, data


@pytest.fixture()
def model_dir(tmp_path: Path, models) -> Path:
    """A complete synthetic model folder plus its feature table (data.csv)."""
    lgbm, rf, data = models
    folder = tmp_path / "synth"
    folder.mkdir()
    joblib.dump(lgbm, folder / "presence.joblib")
    joblib.dump(rf, folder / "count.joblib")
    (folder / "model_config.json").write_text(json.dumps({
        "presence": {"model_file": "presence.joblib", "features": PRESENCE_FEATURES, "threshold": 0.5},
        "count": {"model_file": "count.joblib", "features": COUNT_FEATURES},
    }))
    (folder / "decision_config.json").write_text(json.dumps({"config": {
        "smooth_windows": 1, "on_threshold": 0.5, "off_threshold": 0.5, "on_windows": 3,
        "off_hold_s": 120.0, "fault_after_s": 15.0, "count_windows": 12}}))
    data.to_csv(tmp_path / "data.csv", index=False)
    return folder


# ---------------------------------------------------------------- threshold rounding

def test_threshold_f32_keeps_every_float32_comparison():
    rng = np.random.default_rng(1)
    for t in np.concatenate([rng.normal(size=2000), rng.normal(size=200) * 1e6, [0.0, -0.0, 1e-40]]):
        t32 = threshold_f32(float(t))
        assert float(t32) <= t
        near = np.float32(t)
        candidates = [near, t32, np.nextafter(t32, np.float32(np.inf)), np.nextafter(t32, np.float32(-np.inf)),
                      np.nextafter(near, np.float32(np.inf))]
        for x in candidates:
            assert (float(x) <= t) == (x <= t32)


def test_threshold_f32_exact_huge_and_nan():
    assert threshold_f32(0.25) == np.float32(0.25)
    assert threshold_f32(1e300) == np.finfo(np.float32).max          # every finite float32 goes left
    with pytest.raises(UnsupportedModelError):
        threshold_f32(float("nan"))


# ---------------------------------------------------------------- flattening

def test_flat_models_match_originals(models):
    lgbm, rf, data = models
    for forest, model, names in ((flatten_lgbm(lgbm), lgbm, PRESENCE_FEATURES),
                                 (flatten_forest(rf), rf, COUNT_FEATURES)):
        forest.check()
        x = ex.float32_values(data[names].to_numpy())
        ref = model.predict_proba(pd.DataFrame(x, columns=names))
        assert np.abs(forest.predict_proba(x) - ref).max() <= ex.TOLERANCE
        edge = ex.threshold_rows(forest, np.median(x, axis=0))
        assert ex.compare("edge", forest, model, edge, 0.5 if forest.kind == "lgbm_binary" else None).passed


def test_flat_forest_layout(models):
    lgbm, rf, _ = models
    for forest in (flatten_lgbm(lgbm), flatten_forest(rf)):
        split = forest.feature != LEAF
        assert (forest.left[split] > np.flatnonzero(split)).all()       # children after parents
        assert forest.leaf_values.dtype == np.float32 and forest.threshold.dtype == np.float32
    assert flatten_lgbm(lgbm).n_outputs == 1 and flatten_forest(rf).n_outputs == 3


def test_predict_proba_rejects_bad_input(models):
    forest = flatten_lgbm(models[0])
    with pytest.raises(ValueError):
        forest.predict_proba(np.zeros((2, 3)))
    bad = np.zeros((1, len(PRESENCE_FEATURES)))
    bad[0, 1] = np.nan
    with pytest.raises(ValueError):
        forest.predict_proba(bad)
    with pytest.raises(ValueError):
        forest.predict_proba(np.full((1, len(PRESENCE_FEATURES)), 1e300))   # overflows float32


def test_check_refuses_a_child_before_its_parent(models):
    forest = flatten_lgbm(models[0])
    left = forest.left.copy()
    left[forest.roots[1]] = forest.roots[1]                               # a split pointing at itself
    broken = FlatForest(**{**forest.__dict__, "left": left})
    with pytest.raises(UnsupportedModelError):
        broken.check()


@pytest.mark.parametrize("node", [
    {"decision_type": "==", "missing_type": "None", "split_feature": 0, "threshold": 1.0},
    {"decision_type": "<=", "missing_type": "Zero", "split_feature": 0, "threshold": 1.0},
    {"decision_type": "<=", "missing_type": "None", "split_feature": 9, "threshold": 1.0},
])
def test_unsupported_lightgbm_splits_are_refused(node):
    node = {**node, "left_child": {"leaf_value": 0.1}, "right_child": {"leaf_value": 0.2}}
    with pytest.raises(UnsupportedModelError):
        _add_lgbm_node(_Builder(), node, n_features=3)


def test_unsupported_models_are_refused(models):
    data = models[2]
    multiclass = LGBMClassifier(n_estimators=3, verbose=-1).fit(data[COUNT_FEATURES], data["y_count"])
    with pytest.raises(UnsupportedModelError):
        flatten_lgbm(multiclass)
    two_outputs = RandomForestClassifier(n_estimators=2, max_depth=2, random_state=0).fit(
        data[COUNT_FEATURES], data[["y_count", "y_presence"]])
    with pytest.raises(UnsupportedModelError):
        flatten_forest(two_outputs)
    with pytest.raises(UnsupportedModelError):
        _sigmoid_scale("regression")
    assert _sigmoid_scale("binary sigmoid:1") == 1.0 and _sigmoid_scale("binary sigmoid:2.5") == 2.5


# ---------------------------------------------------------------- C literals

def test_c_float_round_trips_exactly():
    rng = np.random.default_rng(2)
    values = np.concatenate([rng.normal(size=500).astype(np.float32), np.float32([1.0, 0.0, -3.0, 1e-30, 3e38])])
    for v in values:
        text = ex.c_float(float(v))
        assert text.endswith("f") and any(ch in text for ch in ".e")
        assert np.float32(float(text[:-1])) == v
    assert ex.c_double(120.0) == "120.0" and float(ex.c_double(0.1)) == 0.1
    with pytest.raises(ex.ExportError):
        ex.c_float(float("inf"))


# ---------------------------------------------------------------- folder loading and CLI

def test_load_bundle_refuses_wrong_feature_order(model_dir):
    config = json.loads((model_dir / "model_config.json").read_text())
    config["presence"]["features"] = PRESENCE_FEATURES[::-1]
    (model_dir / "model_config.json").write_text(json.dumps(config))
    with pytest.raises(ex.ExportError, match="differ"):
        ex.load_bundle(model_dir)


def test_load_bundle_refuses_bad_decision_config(model_dir):
    (model_dir / "decision_config.json").write_text(json.dumps({"config": {"on_threshold": 2.0}}))
    with pytest.raises(ex.ExportError):
        ex.load_bundle(model_dir)


def test_main_writes_deterministic_files(model_dir, tmp_path):
    out1, out2 = tmp_path / "out1", tmp_path / "out2"
    data = str(tmp_path / "data.csv")
    assert ex.main(["--model-dir", str(model_dir), "--out", str(out1), "--data", data]) == 0
    assert ex.main(["--model-dir", str(model_dir), "--out", str(out2), "--data", data]) == 0
    for rel in ("include/sr_model_data.h", "sr_model_data.c"):
        assert (out1 / rel).read_text() == (out2 / rel).read_text()
    header = (out1 / "include/sr_model_data.h").read_text()
    assert '#define SR_MODEL_ID "synth-' in header and "#define SR_DECISION_ON_WINDOWS 3" in header


def test_main_fails_without_writing_when_data_lacks_features(model_dir, tmp_path):
    pd.read_csv(tmp_path / "data.csv").drop(columns=[COUNT_FEATURES[0]]).to_csv(tmp_path / "bad.csv", index=False)
    out = tmp_path / "out"
    assert ex.main(["--model-dir", str(model_dir), "--out", str(out), "--data", str(tmp_path / "bad.csv")]) == 1
    assert not out.exists()


# ---------------------------------------------------------------- gcc end-to-end

def find_gcc() -> str | None:
    """gcc on PATH, else the MSYS2 install used on the development PC."""
    found = shutil.which("gcc")
    if found:
        return found
    msys = Path(r"C:\msys64\ucrt64\bin\gcc.exe")
    return str(msys) if msys.exists() else None


def compile_and_run(gcc: str, out: Path, vectors: Path, build: Path) -> subprocess.CompletedProcess:
    """Compile test_trees.c with the real walker and the generated data; run it on the vectors."""
    exe = build / "test_trees.exe"
    env = {**os.environ, "PATH": str(Path(gcc).parent) + os.pathsep + os.environ.get("PATH", "")}
    subprocess.run([gcc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", f"-I{out / 'include'}",
                    f"-I{COMPONENT / 'include'}", str(FIRMWARE / "tests" / "test_trees.c"),
                    str(COMPONENT / "sr_trees.c"), str(out / "sr_model_data.c"), "-lm", "-o", str(exe)],
                   check=True, env=env, capture_output=True, text=True)
    return subprocess.run([str(exe), str(vectors / "presence.csv"), str(vectors / "count.csv")],
                          env=env, capture_output=True, text=True)


@pytest.mark.skipif(find_gcc() is None, reason="gcc not found")
def test_c_walker_reproduces_synthetic_models(model_dir, tmp_path):
    out, vectors = tmp_path / "out", tmp_path / "vectors"
    assert ex.main(["--model-dir", str(model_dir), "--out", str(out), "--data", str(tmp_path / "data.csv"),
                    "--vectors", str(vectors)]) == 0
    result = compile_and_run(find_gcc(), out, vectors, tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "ALL PASSED" in result.stdout


# ---------------------------------------------------------------- a model adapted to a place

PLACE_PRESENCE = PRESENCE_FEATURES + [CAL_FEATURE]
PLACE_COUNT = COUNT_FEATURES + [CAL_FEATURE]


@pytest.fixture(scope="module")
def place_models() -> tuple[LGBMClassifier, RandomForestClassifier, pd.DataFrame]:
    """Small models that also use f_calc_decorr (labels depend on it), and their data."""
    rng = np.random.default_rng(3)
    data = synthetic_data(seed=3)
    data[CAL_FEATURE] = rng.uniform(0.0, 1.0, len(data))
    data["y_presence"] = (data[CAL_FEATURE] + 0.3 * data[PRESENCE_FEATURES[0]] > 0.5).astype(int)
    data["y_count"] = np.digitize(data[CAL_FEATURE] + 0.2 * data[COUNT_FEATURES[0]], [0.35, 0.7])
    lgbm = LGBMClassifier(n_estimators=20, max_depth=3, num_leaves=7, min_child_samples=5, verbose=-1)
    lgbm.fit(data[PLACE_PRESENCE], data["y_presence"])
    rf = RandomForestClassifier(n_estimators=15, max_depth=4, random_state=0)
    rf.fit(data[PLACE_COUNT], data["y_count"])
    return lgbm, rf, data


def write_place(folder: Path, place_models, profile: np.ndarray) -> Path:
    """A place folder as calibration.save_adapted_model writes it (no decision_config.json)."""
    lgbm, rf, data = place_models
    folder.mkdir(parents=True)
    joblib.dump(lgbm, folder / "presence_lgbm.joblib")
    joblib.dump(rf, folder / "count_rf.joblib")
    np.save(folder / "baseline_profile.npy", profile)
    (folder / "model_config.json").write_text(json.dumps({
        "presence": {"model_file": "presence_lgbm.joblib", "features": PLACE_PRESENCE, "threshold": 0.5},
        "count": {"model_file": "count_rf.joblib", "features": PLACE_COUNT, "follows_presence": True},
        "calibration": {"feature": CAL_FEATURE, "baseline_file": "baseline_profile.npy", "baseline_windows": 40,
                        "baseline_start_s": 5.0, "baseline_end_s": 105.0},
    }))
    data.to_csv(folder.parent / "place_data.csv", index=False)
    return folder


PROFILE = np.linspace(10.0, 30.0, N_SUBCARRIERS) + np.sin(np.arange(N_SUBCARRIERS))


@pytest.fixture()
def place_dir(tmp_path: Path, place_models) -> Path:
    return write_place(tmp_path / "roomC", place_models, PROFILE)


def test_place_bundle_has_baseline_and_room_a_decision(place_dir):
    bundle = ex.load_bundle(place_dir)
    assert np.array_equal(bundle.baseline, PROFILE) and bundle.baseline.dtype == np.float64
    assert bundle.decision_source == ex.DEFAULT_DECISION and bundle.model_id.startswith("roomC-")


def test_place_model_id_depends_on_the_baseline(tmp_path, place_models):
    a = ex.load_bundle(write_place(tmp_path / "a" / "roomC", place_models, PROFILE))
    b = ex.load_bundle(write_place(tmp_path / "b" / "roomC", place_models, PROFILE * 1.001))
    assert a.model_id != b.model_id


def test_base_model_id_is_unchanged_by_the_baseline_option(model_dir):
    bundle = ex.load_bundle(model_dir)
    assert bundle.baseline is None
    assert bundle.model_id == ex._model_id(bundle.name, bundle.presence, bundle.count, bundle.threshold,
                                           bundle.decision)


@pytest.mark.parametrize("breakage", ["no_calibration_entry", "no_baseline_file", "flat", "short", "nan"])
def test_place_with_a_bad_baseline_is_refused(place_dir, breakage):
    config = json.loads((place_dir / "model_config.json").read_text())
    if breakage == "no_calibration_entry":
        del config["calibration"]
    elif breakage == "no_baseline_file":
        del config["calibration"]["baseline_file"]
    else:
        profile = {"flat": np.full(N_SUBCARRIERS, 3.0), "short": PROFILE[:-1],
                   "nan": np.where(np.arange(N_SUBCARRIERS) == 4, np.nan, PROFILE)}[breakage]
        np.save(place_dir / "baseline_profile.npy", profile)
    (place_dir / "model_config.json").write_text(json.dumps(config))
    with pytest.raises(ex.ExportError):
        ex.load_bundle(place_dir)


def test_place_folder_with_its_own_decision_config_uses_it(place_dir):
    (place_dir / "decision_config.json").write_text(json.dumps({"config": {
        "smooth_windows": 2, "on_threshold": 0.7, "off_threshold": 0.3, "on_windows": 2,
        "off_hold_s": 60.0, "fault_after_s": 15.0, "count_windows": 6}}))
    bundle = ex.load_bundle(place_dir)
    assert bundle.decision_source == place_dir / "decision_config.json" and bundle.decision.on_windows == 2


def test_place_header_and_source(place_dir, model_dir, tmp_path):
    out = tmp_path / "out"
    assert ex.main(["--model-dir", str(place_dir), "--out", str(out),
                    "--data", str(tmp_path / "place_data.csv")]) == 0
    header = (out / "include/sr_model_data.h").read_text()
    source = (out / "sr_model_data.c").read_text()
    assert "#define SR_MODEL_USES_BASELINE 1" in header and "#define SR_BASELINE_N 52" in header
    values = source.split("sr_baseline_profile[SR_BASELINE_N] = {")[1].split("}")[0]
    assert np.array_equal(np.array([float(v) for v in values.replace("\n", "").split(",")]), PROFILE)
    assert "models/roomA/decision_config.json" in header
    base = ex.render_header(ex.load_bundle(model_dir))
    assert "#define SR_MODEL_USES_BASELINE 0" in base and "extern const double sr_baseline_profile" not in base


@pytest.mark.skipif(find_gcc() is None, reason="gcc not found")
def test_c_walker_reproduces_place_models(place_dir, tmp_path):
    out, vectors = tmp_path / "out", tmp_path / "vectors"
    assert ex.main(["--model-dir", str(place_dir), "--out", str(out), "--data", str(tmp_path / "place_data.csv"),
                    "--vectors", str(vectors)]) == 0
    result = compile_and_run(find_gcc(), out, vectors, tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "ALL PASSED" in result.stdout


# ---------------------------------------------------------------- the real Room A models

@pytest.mark.skipif(not (ROOM_A / "model_config.json").exists() or not ex.DEFAULT_DATA.exists(),
                    reason="Room A models or data not present")
def test_room_a_export_verifies():
    bundle = ex.load_bundle(ROOM_A)
    checks = ex.verify(bundle, pd.read_csv(ex.DEFAULT_DATA))
    assert all(c.passed for c in checks), checks
