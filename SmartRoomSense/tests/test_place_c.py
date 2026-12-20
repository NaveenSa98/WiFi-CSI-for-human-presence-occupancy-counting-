"""End to end: a model adapted to a place, exported to C, against Python's OccupancyModel.

Builds a small place folder from synthetic CSI streams (baseline + models that use f_calc_decorr),
exports it with export_model into a temporary folder, compiles the PC harness with it, and runs one
more stream through both sides. Checked per window: the 13 features, f_calc_decorr, p_occupied,
presence and the count (count follows presence, as on the board). Skipped when gcc is not found.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier

from src.deploy import export_model as ex
from src.deploy import export_selftest as es
from src.deploy import parity
from src.realtime.calibration import CAL_FEATURE, BaselineRecorder
from src.realtime.features import FEATURE_NAMES, window_features
from src.realtime.parse import CsiPacket, amplitude_from_values
from src.realtime.predict import OccupancyModel
from src.realtime.stream import CsiStream
from tests.test_parity import FLOAT32_FEATURES, room_a_deployed, run_both, synthetic_stream

GCC = parity.find_gcc()
pytestmark = pytest.mark.skipif(GCC is None, reason="gcc not found")

PRESENCE_FEATURES = list(FEATURE_NAMES) + [CAL_FEATURE]
COUNT_FEATURES = ["f_std_mean", "f_absdiff_500ms_mean", "f_corr_mean", CAL_FEATURE]
TRAIN_SEEDS = (21, 22, 23, 24)                  # 21 is also the "empty room" (baseline)


def python_windows(seed: int, n: int = 2500) -> list:
    """Windows of one synthetic stream through the Python pipeline."""
    stream, windows = CsiStream(), []
    for ts, raw in synthetic_stream(n, seed=seed):
        windows += stream.push(CsiPacket(timestamp_us=ts, amplitude=amplitude_from_values(raw)))
    return windows + stream.flush()


@pytest.fixture(scope="module")
def place(tmp_path_factory) -> tuple[Path, Path]:
    """(place folder, exported C model folder)."""
    root = tmp_path_factory.mktemp("place")
    streams = {seed: python_windows(seed) for seed in TRAIN_SEEDS}
    recorder = BaselineRecorder(start_s=0.0, duration_s=1e9, min_windows=5)   # a 25 s stream has 7 windows
    for w in streams[TRAIN_SEEDS[0]]:
        recorder.add(w)
    baseline = recorder.finish()
    rows = [{**window_features(w.samples), CAL_FEATURE: baseline.decorr(w.samples)}
            for ws in streams.values() for w in ws]
    data = pd.DataFrame(rows)
    cut = data[CAL_FEATURE].quantile([1 / 3, 2 / 3]).to_numpy()   # labels driven by f_calc_decorr
    data["presence"] = (data[CAL_FEATURE] > cut[0]).astype(int)
    data["count"] = np.digitize(data[CAL_FEATURE], cut)

    folder = root / "roomC"
    folder.mkdir()
    lgbm = LGBMClassifier(n_estimators=30, max_depth=3, num_leaves=7, min_child_samples=5, verbose=-1)
    joblib.dump(lgbm.fit(data[PRESENCE_FEATURES], data["presence"]), folder / "presence_lgbm.joblib")
    rf = RandomForestClassifier(n_estimators=20, max_depth=5, random_state=0)
    joblib.dump(rf.fit(data[COUNT_FEATURES], data["count"]), folder / "count_rf.joblib")
    np.save(folder / "baseline_profile.npy", baseline.profile)
    (folder / "model_config.json").write_text(json.dumps({
        "presence": {"model_file": "presence_lgbm.joblib", "features": PRESENCE_FEATURES, "threshold": 0.5},
        "count": {"model_file": "count_rf.joblib", "features": COUNT_FEATURES, "follows_presence": True},
        "calibration": {"feature": CAL_FEATURE, "baseline_file": "baseline_profile.npy",
                        "baseline_windows": baseline.n_windows, "baseline_start_s": baseline.start_s,
                        "baseline_end_s": baseline.end_s},
    }))
    data.to_csv(root / "data.csv", index=False)
    out = root / "c_model"
    assert ex.main(["--model-dir", str(folder), "--out", str(out), "--data", str(root / "data.csv")]) == 0
    return folder, out


def test_place_model_in_c_matches_python(place, tmp_path):
    folder, c_model = place
    exe = parity.build_harness(GCC, tmp_path, model_data=c_model)
    model = OccupancyModel(folder, follows_presence=True)
    counts: set[int] = set()
    # the baseline stream (decorr near 0), a training stream, and a new stream with a segment break
    for packets in (synthetic_stream(2500, seed=21), synthetic_stream(2500, seed=23),
                    synthetic_stream(3000, seed=25, gaps={1500: 80_000})):
        windows, c, _ = run_both(exe, packets, tmp_path)
        assert len(windows) == len(c) > 0
        py = pd.DataFrame([model.features_of(w.samples) for w in windows])
        preds = [model.predict(row) for row in py.to_dict("records")]

        for f in FLOAT32_FEATURES:
            assert np.array_equal(py[f].to_numpy(), c[f].to_numpy()), f
        assert np.abs(c[CAL_FEATURE].to_numpy() - py[CAL_FEATURE].to_numpy()).max() < 1e-12
        p_py = np.array([p.p_occupied for p in preds])
        assert np.abs(c["p_occupied"].to_numpy() - p_py).max() < 1e-6
        assert c["count"].tolist() == [p.count for p in preds]
        counts |= {p.count for p in preds}
    assert len(counts) >= 2                                    # the comparison covers different answers


# ---------------------------------------------------------------- the board's self-test with a place model

HAVE_CASES = all((es.RAW_DIR / c).is_file() for c in es.DEFAULT_CASES)


@pytest.fixture(scope="module")
def place_cases(place) -> list[es.Case]:
    """Self-test cases (the default Room A recordings) with the synthetic place model's results."""
    if not HAVE_CASES:
        pytest.skip("recordings not present")
    model = OccupancyModel(place[0], follows_presence=True)
    return [es.build_case(c, model, es.DEFAULT_WINDOWS) for c in es.DEFAULT_CASES]


def selftest(work: Path, place, cases: list[es.Case]):
    """Write the cases, build the self-test with the exported place model, run it."""
    work.mkdir(parents=True, exist_ok=True)
    es.write_c(ex.load_bundle(place[0]).model_id, cases, work)
    return es.run_on_pc(GCC, work, data_dir=work, model_data=place[1])


def test_place_selftest_passes_and_checks_decorr(place, place_cases, tmp_path):
    assert all(w.decorr is not None for c in place_cases for w in c.windows)
    result = selftest(tmp_path / "ok", place, place_cases)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.startswith("PASS cases=2 windows=4 failures=0")
    assert "#define NODE_SELFTEST_HAS_DECORR 1" in (tmp_path / "ok" / es.HEADER_NAME).read_text()

    first = place_cases[0]
    windows = list(first.windows)
    windows[1] = dataclasses.replace(windows[1], decorr=windows[1].decorr * 1.0001)
    bad = [dataclasses.replace(first, windows=tuple(windows)), place_cases[1]]
    result = selftest(tmp_path / "bad", place, bad)
    assert result.returncode == 1 and f"w1: {CAL_FEATURE} =" in result.stdout


def test_place_selftest_refuses_data_without_decorr(place, place_cases, tmp_path):
    stripped = [dataclasses.replace(c, windows=tuple(dataclasses.replace(w, decorr=None) for w in c.windows))
                for c in place_cases]
    result = selftest(tmp_path, place, stripped)
    assert result.returncode == 1 and "lacks f_calc_decorr" in result.stdout


def test_room_a_harness_reports_no_decorr(tmp_path):
    if not room_a_deployed():
        pytest.skip("the firmware holds another model (deploy_place)")
    exe = parity.build_harness(GCC, tmp_path)                  # the component's own model (Room A)
    _, c, _ = run_both(exe, synthetic_stream(2500, seed=26), tmp_path)
    assert len(c) > 0 and c[CAL_FEATURE].isna().all()
