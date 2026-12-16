"""Tests for src/realtime: each stage against the notebook's saved outputs, and the calibration rules.

Tests marked ``needs_data`` use data/processed/calibration (saved by notebooks/calibration.ipynb), the raw
recordings and models/calibration; they are skipped when those files are not present.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import balanced_accuracy_score, f1_score

from src.realtime.calibration import (BASELINE_S, CAL_FEATURE, CalibrationError, ClipRecorder, ClipStep,
                                      HeldOutRecorder, load_recipe, save_adapted_model, window_level, Baseline)
from src.realtime.features import FEATURE_NAMES, window_features
from src.realtime.parse import N_SUBCARRIERS, read_recording
from src.realtime.predict import OccupancyModel
from src.realtime.stream import WARMUP_S, WINDOW_SAMPLES, CsiStream, Window

ROOT = Path(__file__).resolve().parents[1]
CAL_DIR = ROOT / "data" / "processed" / "calibration"
RAW_DIR = ROOT / "data" / "raw"
RECIPE_DIR = ROOT / "models" / "calibration"
ROOM_B = "roomB_d1_s1"
ROOM_B_CLIP_BLOCKS = {"S2": "1 person sitting still", "D1": "1 person walking", "T4": "2 people walking"}

needs_data = pytest.mark.skipif(
    not (CAL_DIR / "raw_windows.npy").exists() or not (RECIPE_DIR / "calibration_config.json").exists(),
    reason="needs data/processed/calibration and models/calibration")


@pytest.fixture(scope="module")
def saved():
    """Notebook windows: raw (n, 100, 52) samples and their info + features, row-aligned."""
    raw = np.load(CAL_DIR / "raw_windows.npy")
    table = pd.read_csv(CAL_DIR / "all_features.csv")
    assert len(raw) == len(table)
    return raw, table


def fake_window(start_s: float, seed: int = 0) -> Window:
    """A 5 s window of positive random amplitudes starting at ``start_s``."""
    samples = np.random.default_rng(seed).uniform(1.0, 2.0, (WINDOW_SAMPLES, N_SUBCARRIERS)).astype(np.float32)
    return Window(segment=0, start_s=start_s, end_s=start_s + 4.95, samples=samples)


STEPS = (ClipStep("empty room", 0, BASELINE_S, also_baseline=True), ClipStep("1 person walking", 1, 60.0),
         ClipStep("2 people walking", 2, 60.0))


# ---- notebook reproduction ----------------------------------------------------------------

@needs_data
def test_stream_reproduces_notebook_windows(saved):
    raw, table = saved
    file = table.loc[table["session_id"] == ROOM_B, "file"].iloc[0]
    stream = CsiStream()
    windows = [w for p in read_recording(RAW_DIR / file) for w in stream.push(p)] + stream.flush()
    rows = table.index[table["file"] == file]
    assert len(windows) == len(rows)
    assert np.allclose([w.start_s for w in windows], table.loc[rows, "start_s"])
    assert np.array_equal(np.stack([w.samples for w in windows]), raw[rows])


@needs_data
def test_features_reproduce_notebook(saved):
    raw, table = saved
    rows = np.linspace(0, len(table) - 1, 25).astype(int)
    ours = pd.DataFrame([window_features(raw[i]) for i in rows])
    assert np.array_equal(ours[list(FEATURE_NAMES)].to_numpy(), table.loc[rows, list(FEATURE_NAMES)].to_numpy())


@needs_data
def test_decorr_reproduces_notebook(saved):
    raw, table = saved
    part = table[table["session_id"] == ROOM_B]
    base = part.index[(part["block"] == "E1") & (part["end_s"] < WARMUP_S + BASELINE_S)]
    baseline = Baseline(np.median(np.stack([window_level(raw[i]) for i in base]), axis=0), len(base), 5.0, 125.0)
    ours = [baseline.decorr(raw[i]) for i in part.index]
    assert np.allclose(ours, part[CAL_FEATURE], rtol=0, atol=1e-12)


@needs_data
def test_adapted_model_reproduces_room_b(saved, tmp_path):
    """Recorder -> save_adapted_model -> OccupancyModel gives the notebook's Room B results (cells 12 and 14)."""
    raw, table = saved
    part = table[(table["session_id"] == ROOM_B) & ~table["end_trim"]]
    recipe = load_recipe(RECIPE_DIR)
    recorder = ClipRecorder(recipe.steps)
    for block, rows in part.groupby("block", sort=False):          # recording order, as in the notebook
        step = "empty room" if block == "E1" else ROOM_B_CLIP_BLOCKS.get(block)
        if step is None:
            continue
        recorder.start_step(step, WARMUP_S if block == "E1" else rows["start_s"].min())
        for i, row in rows.iterrows():
            recorder.add(Window(int(row["segment"]), row["start_s"], row["end_s"], raw[i]))
    clips = recorder.finish()
    model = OccupancyModel(save_adapted_model(recipe, clips, tmp_path / "roomB", place=ROOM_B))

    in_baseline = (part["block"] == "E1") & (part["start_s"] < WARMUP_S + BASELINE_S)
    test = part[~in_baseline & ~part["block"].isin(ROOM_B_CLIP_BLOCKS)]
    preds = model.predict_many([model.features_of(raw[i]) for i in test.index])
    occupied = np.array([p.occupied for p in preds], dtype=int)
    count = np.array([p.count for p in preds])

    adapt = pd.read_csv(CAL_DIR / "adapt_presence.csv")
    gated = pd.read_csv(CAL_DIR / "count_follows_presence.csv")
    want_presence = adapt.query("place == @ROOM_B and method == 'M3+C'")["balanced_accuracy"].item()
    want_count = gated.query("place == @ROOM_B and count_model == 'M3+C' and use == 'follows presence'")
    assert np.isclose(balanced_accuracy_score(test["presence"], occupied), want_presence)
    assert np.isclose(f1_score(test["count"], count, average="macro"), want_count["macro_f1"].item())
    assert set(count[occupied == 0]) <= {0} and set(count[occupied == 1]) <= {1, 2}


# ---- clip recorder rules ------------------------------------------------------------------

def test_recorder_keeps_only_windows_inside_the_step():
    recorder = ClipRecorder(STEPS)
    recorder.start_step("1 person walking", start_s=100.0)
    assert not recorder.add(fake_window(97.5))                        # starts before the step
    assert recorder.add(fake_window(100.0))
    assert recorder.add(fake_window(155.0))                           # ends at 159.95 < 160
    assert not recorder.step_complete
    assert not recorder.add(fake_window(157.5))                       # ends after the step
    assert recorder.step_complete
    assert recorder.windows_recorded() == {"1 person walking": 2}


def test_redo_discards_the_earlier_windows():
    recorder = ClipRecorder(STEPS)
    recorder.start_step("1 person walking", start_s=0.0)
    for k in range(5):
        recorder.add(fake_window(2.5 * k))
    recorder.start_step("1 person walking", start_s=100.0)
    assert recorder.windows_recorded() == {"1 person walking": 0}


def test_discard_step_forgets_the_step_and_its_baseline():
    recorder = ClipRecorder(STEPS)
    recorder.start_step("empty room", start_s=WARMUP_S)
    for k in range(25):
        recorder.add(fake_window(WARMUP_S + 2.5 * k, seed=k))
    recorder.discard_step("empty room")
    assert recorder.windows_recorded() == {} and recorder.active_step is None
    assert not recorder.add(fake_window(WARMUP_S))                    # no longer recording
    with pytest.raises(CalibrationError, match="baseline"):          # the baseline went with it
        recorder.finish()
    with pytest.raises(KeyError):
        recorder.discard_step("dancing")


def test_held_out_script_keeps_settled_windows_of_each_part():
    empty, walk = ClipStep("empty room", 0, 60.0), ClipStep("1 person walking", 1, 60.0)
    recorder = HeldOutRecorder([empty, walk], settle_s=10.0)
    assert [(p.start_s, p.scored_from_s, p.end_s) for p in recorder.parts] == [(0.0, 10.0, 60.0), (60.0, 70.0, 120.0)]
    assert recorder.total_s == 120.0 and recorder.add(fake_window(10.0)) is None    # not started: nothing kept

    recorder.start(100.0)                                            # parts: 100-160 (scored from 110), 160-220
    assert recorder.add(fake_window(107.5)) is None                  # still settling
    kept_empty = [fake_window(110.0 + 2.5 * k, seed=k) for k in range(19)]   # starts 110 .. 155, ends < 160
    assert all(recorder.add(w).step == empty for w in kept_empty)
    assert recorder.add(fake_window(157.5)) is None                  # crosses the change at 160
    assert recorder.add(fake_window(160.0)) is None                  # settling time of the next part
    bad = fake_window(180.0)
    bad.samples[0, 0] = np.nan
    with pytest.raises(ValueError):
        recorder.add(bad)
    assert recorder.add(fake_window(170.0)).step == walk
    assert recorder.running and not recorder.complete
    assert recorder.add(fake_window(217.5)) is None                  # ends after 220: the script is complete
    assert recorder.complete and not recorder.running and recorder.add(fake_window(170.0)) is None
    assert recorder.windows_recorded() == {"empty room": 19, "1 person walking": 1}

    recorder.discard_part("1 person walking")
    [(step, windows)] = recorder.recorded()                          # parts without windows are left out
    assert step == empty and windows == kept_empty
    recorder.start(500.0)                                            # a rerun starts from nothing
    assert recorder.recorded() == [] and recorder.running
    recorder.stop()
    assert recorder.add(fake_window(520.0)) is None

    with pytest.raises(CalibrationError):                            # a part cannot be the baseline
        HeldOutRecorder([ClipStep("empty room", 0, 60.0, also_baseline=True)], settle_s=10.0)
    with pytest.raises(CalibrationError):                            # no window fits after settling
        HeldOutRecorder([ClipStep("empty room", 0, 14.0)], settle_s=10.0)
    with pytest.raises(KeyError):
        recorder.discard_part("dancing")


def test_windows_are_ignored_without_an_active_step():
    recorder = ClipRecorder(STEPS)
    assert not recorder.add(fake_window(10.0))
    recorder.start_step("1 person walking", start_s=0.0)
    recorder.stop_step()
    assert not recorder.add(fake_window(10.0))


def test_finish_rejects_incomplete_clips():
    recorder = ClipRecorder(STEPS)
    with pytest.raises(CalibrationError, match="baseline"):
        recorder.finish()
    recorder.start_step("empty room", start_s=WARMUP_S)
    for k in range(40):
        recorder.add(fake_window(WARMUP_S + 2.5 * k, seed=k))
    with pytest.raises(CalibrationError, match="at least one step with people"):
        recorder.finish()
    recorder.start_step("1 person walking", start_s=200.0)
    for k in range(12):
        recorder.add(fake_window(200.0 + 2.5 * k, seed=k))
    assert set(recorder.finish().windows["count"]) == {0, 1}           # no 2 people: allowed
    recorder.start_step("2 people walking", start_s=300.0)
    for k in range(3):
        recorder.add(fake_window(300.0 + 2.5 * k, seed=k))
    with pytest.raises(CalibrationError, match="too few windows"):
        recorder.finish()


def test_finish_adds_decorr_in_recording_order():
    recorder = ClipRecorder(STEPS, min_step_windows=2)
    for name, start in [("2 people walking", 300.0), ("empty room", WARMUP_S), ("1 person walking", 200.0)]:
        recorder.start_step(name, start_s=start)
        for k in range(25 if name == "empty room" else 3):
            recorder.add(fake_window(start + 2.5 * k, seed=k))
    clips = recorder.finish()
    assert list(dict.fromkeys(clips.windows["step"])) == ["2 people walking", "empty room", "1 person walking"]
    assert clips.windows[CAL_FEATURE].between(0.0, 2.0).all()
    assert (clips.windows["presence"] == (clips.windows["count"] > 0)).all()


def test_steps_need_exactly_one_empty_baseline():
    with pytest.raises(CalibrationError):
        ClipRecorder([ClipStep("1 person walking", 1, 60.0)])
    with pytest.raises(CalibrationError):
        ClipRecorder([ClipStep("people", 1, 60.0, also_baseline=True)])
