"""Tests for the C calibration feature (firmware/components/smartroom_dsp/sr_calib.c) against Python.

The C side is the PC harness (firmware/tests/test_pipeline, mode ``decorr``), built with gcc; the tests
are skipped when gcc is not found. Python side: calibration.window_level and Baseline.decorr_of_level.
The window level must be bit-exact; f_calc_decorr may differ by BLAS summation order only (~1e-15).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.deploy import parity
from src.realtime.calibration import Baseline, BaselineRecorder, window_level
from src.realtime.parse import N_SUBCARRIERS, read_recording
from src.realtime.stream import WINDOW_SAMPLES, CsiStream

GCC = parity.find_gcc()
needs_gcc = pytest.mark.skipif(GCC is None, reason="gcc not found")
DECORR_ABS_TOL = 1e-12          # f_calc_decorr lies in [0, 2]; BLAS order changes the last few bits only
SR_ERR_INPUT, SR_ERR_MODEL = -2, -3

pytestmark = needs_gcc


@pytest.fixture(scope="module")
def exe(tmp_path_factory) -> Path:
    """The harness, built once for this module."""
    return parity.build_harness(GCC, tmp_path_factory.mktemp("harness"))


def run_c(exe: Path, work: Path, profile: np.ndarray, windows: np.ndarray) -> tuple[int, list[list[float]]]:
    """C harness on (n, 100, 52) float32 windows -> (baseline rc, one row per window: [rc] or [0, decorr, *level])."""
    (work / "baseline.txt").write_text("\n".join(repr(float(v)) for v in profile) + "\n")
    np.ascontiguousarray(windows, dtype=np.float32).tofile(work / "windows.bin")
    parity.run_harness(GCC, [exe, "decorr", work / "baseline.txt", work / "windows.bin", work / "out.csv"])
    lines = (work / "out.csv").read_text().splitlines()
    head, rows = lines[0].split(","), [[float(v) for v in line.split(",")] for line in lines[1:]]
    assert head[0] == "baseline"
    return int(head[1]), rows


def check_against_python(rows: list[list[float]], profile: np.ndarray, windows: np.ndarray) -> float:
    """Every C row equals Python: level bit for bit, decorr within DECORR_ABS_TOL. Returns the largest diff."""
    baseline = Baseline(profile=profile, n_windows=1, start_s=0.0, end_s=1.0)
    assert len(rows) == len(windows)
    worst = 0.0
    for row, w in zip(rows, windows):
        assert row[0] == 0, row
        level = window_level(w)
        assert np.array_equal(np.array(row[2:]), level)
        worst = max(worst, abs(row[1] - baseline.decorr_of_level(level)))
    assert worst < DECORR_ABS_TOL
    return worst


def synthetic_windows(rng: np.random.Generator, n: int) -> np.ndarray:
    """Positive float32 windows with a different level per subcarrier and some movement over time."""
    level = rng.uniform(5, 40, (n, 1, N_SUBCARRIERS))
    noise = rng.normal(0, 1.5, (n, WINDOW_SAMPLES, N_SUBCARRIERS))
    return np.abs(level + noise).astype(np.float32)


def test_synthetic_windows_match_python(exe, tmp_path):
    rng = np.random.default_rng(7)
    windows = synthetic_windows(rng, 60)
    profile = np.median(np.stack([window_level(w) for w in windows[:20]]), axis=0)
    windows[-1] = np.broadcast_to(windows[-1, :1], windows[-1].shape)   # constant over time: level = row 0
    rc, rows = run_c(exe, tmp_path, profile, windows)
    assert rc == 0
    check_against_python(rows, profile, windows)


def test_window_with_the_baseline_shape_gives_zero(exe, tmp_path):
    rng = np.random.default_rng(8)
    profile = rng.uniform(5, 40, N_SUBCARRIERS).astype(np.float32).astype(np.float64)
    window = np.broadcast_to(profile.astype(np.float32), (WINDOW_SAMPLES, N_SUBCARRIERS))[None] * np.float32(2)
    rc, rows = run_c(exe, tmp_path, profile, window)
    assert rc == 0 and abs(rows[0][1]) < 1e-15                          # same shape, other scale


def test_bad_windows_are_refused(exe, tmp_path):
    rng = np.random.default_rng(9)
    profile = rng.uniform(5, 40, N_SUBCARRIERS)
    flat = np.full((WINDOW_SAMPLES, N_SUBCARRIERS), 12.5, dtype=np.float32)
    nan = synthetic_windows(rng, 1)[0]
    nan[3, 7] = np.nan
    good = synthetic_windows(rng, 1)[0]
    rc, rows = run_c(exe, tmp_path, profile, np.stack([flat, nan, good]))
    assert rc == 0
    assert rows[0] == [SR_ERR_INPUT] and rows[1] == [SR_ERR_INPUT] and rows[2][0] == 0
    with pytest.raises(ValueError):
        Baseline(profile=profile, n_windows=1, start_s=0.0, end_s=1.0).decorr_of_level(window_level(flat))


@pytest.mark.parametrize("bad", ["flat", "nan", "inf"])
def test_bad_baseline_is_refused(exe, tmp_path, bad):
    profile = np.full(N_SUBCARRIERS, 10.0)
    if bad != "flat":
        profile[5] = np.nan if bad == "nan" else np.inf
    rc, rows = run_c(exe, tmp_path, profile, synthetic_windows(np.random.default_rng(10), 2))
    assert rc == SR_ERR_MODEL and rows == []


# ---------------------------------------------------------------- real recordings

REC = parity.RAW_DIR / "roomA_d2_s1"
EMPTY, OCCUPIED = REC / "roomA_d2_s1_E1.csv", [REC / "roomA_d2_s1_S1.csv", REC / "roomA_d2_s1_T1.csv"]


def stream_windows(path: Path) -> list:
    """Every window of one recording, through the Python pipeline."""
    stream, windows = CsiStream(), []
    for packet in read_recording(path):
        windows += stream.push(packet)
    return windows + stream.flush()


@pytest.mark.skipif(not all(p.is_file() for p in [EMPTY, *OCCUPIED]), reason="recordings not present")
def test_real_recordings_match_python(exe, tmp_path):
    recorder = BaselineRecorder(start_s=0.0, duration_s=1e9)          # the whole empty clip is the baseline
    empty = stream_windows(EMPTY)
    for w in empty:
        recorder.add(w)
    profile = recorder.finish().profile
    windows = np.stack([w.samples for w in empty + [w for p in OCCUPIED for w in stream_windows(p)]])
    rc, rows = run_c(exe, tmp_path, profile, windows)
    assert rc == 0
    check_against_python(rows, profile, windows)
