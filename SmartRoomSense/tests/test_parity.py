"""Tests for the C pipeline (firmware/components/smartroom_dsp) against the Python pipeline.

The C tests build firmware/tests/test_pipeline with gcc and are skipped when gcc is not found.
Synthetic streams cover the edge cases (segment gaps, spikes, time-stamp wrap-around, a stream shorter
than the warm-up); one real recording is checked end to end when the data is present.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.deploy import export_dsp, parity
from src.deploy.export_model import exported_model_id, load_bundle
from src.realtime.decision import DecisionConfig, PresenceDecider
from src.realtime.features import FEATURE_NAMES, window_features
from src.realtime.parse import CsiPacket, amplitude_from_values
from src.realtime.stream import CsiStream

GCC = parity.find_gcc()
needs_gcc = pytest.mark.skipif(GCC is None, reason="gcc not found")
FLOAT32_FEATURES = [f for f in FEATURE_NAMES if not f.startswith(("f_power", "f_slow", "f_spectral", "f_corr"))]
WRAP = 2 ** 32


# ---------------------------------------------------------------- generated constants

def test_export_dsp_is_deterministic_and_complete(tmp_path):
    export_dsp.write(tmp_path / "a")
    export_dsp.write(tmp_path / "b")
    for rel in ("include/sr_dsp_consts.h", "sr_dsp_consts.c"):
        assert (tmp_path / "a" / rel).read_text() == (tmp_path / "b" / rel).read_text()
    header = (tmp_path / "a" / "include/sr_dsp_consts.h").read_text()
    for i, name in enumerate(FEATURE_NAMES):
        assert f"#define {export_dsp.macro_name(name):<28} {i}" in header


def test_export_dsp_refuses_unsupported_settings(monkeypatch):
    monkeypatch.setattr(export_dsp, "C_FEATURES", export_dsp.C_FEATURES - {"f_corr_mean"})
    with pytest.raises(export_dsp.DspExportError):
        export_dsp.render_header()
    with pytest.raises(export_dsp.DspExportError):
        export_dsp.bin_range(np.array([False, True, False, True]), "gappy")


def test_relative_diff_and_window_mismatch():
    assert np.array_equal(parity.relative_diff(np.array([1.0, 0.5, 0.0]), np.array([2.0, 0.0, 0.0])),
                          [0.5, 0.5, 0.0])
    a = pd.DataFrame({"segment": [0, 0], "start_s": [5.0, 7.5], "end_s": [9.95, 12.45]})
    result = parity.compare(a, np.zeros((2, 1, 1)), a.iloc[:1], np.zeros((1, 1, 1)), 0.5)
    assert result["same_windows"] is False and "presence_agree" not in result


# ---------------------------------------------------------------- C harness

@pytest.fixture(scope="module")
def exe(tmp_path_factory) -> Path:
    """The harness, built once for this module."""
    return parity.build_harness(GCC, tmp_path_factory.mktemp("harness"))


def synthetic_stream(n: int, seed: int, start_ts: int = 1_000_000, gaps: dict[int, int] | None = None,
                     spikes: tuple[int, ...] = ()) -> list[tuple[int, np.ndarray]]:
    """(time stamp, 128 raw CSI values) packets: ~100 Hz with jitter, a slow moving signal and noise.

    gaps: packet index -> extra microseconds before it; spikes: packet indices with tripled values.
    """
    rng = np.random.default_rng(seed)
    gaps = gaps or {}
    phase = rng.uniform(0, 2 * np.pi, 64)
    level = rng.uniform(12, 30, 64)
    ts, packets = start_ts, []
    for i in range(n):
        if i:
            ts += 10_000 + int(rng.integers(-1500, 1500)) + gaps.get(i, 0)
        amp = level * (1 + 0.15 * np.sin(2 * np.pi * 0.4 * i / 100 + phase)) + rng.normal(0, 1.0, 64)
        if i in spikes:
            amp = amp * 3
        angle = rng.uniform(0, 2 * np.pi, 64)
        re = np.clip(np.round(amp * np.cos(angle)), -127, 127)
        im = np.clip(np.round(amp * np.sin(angle)), -127, 127)
        raw = np.empty(128, dtype=np.int64)
        raw[0::2], raw[1::2] = im, re                                # pairs are (imag, real)
        packets.append((ts % WRAP, raw))
    return packets


def run_both(exe: Path, packets: list[tuple[int, np.ndarray]], work: Path):
    """Python CsiStream windows + features, and the C harness output, for the same packets."""
    path = work / "packets.csv"
    with path.open("w", newline="\n") as f:
        f.write("timestamp_us," + ",".join(f"v{i}" for i in range(128)) + "\n")
        for ts, raw in packets:
            f.write(f"{ts}," + ",".join(str(v) for v in raw) + "\n")
    c_table, c_samples = parity.c_windows(GCC, exe, path, work)
    stream = CsiStream()
    windows = []
    for ts, raw in packets:
        windows += stream.push(CsiPacket(timestamp_us=ts, amplitude=amplitude_from_values(raw)))
    windows += stream.flush()
    return windows, c_table, c_samples


@needs_gcc
def test_amplitudes_match_numpy_for_every_pair(exe, tmp_path):
    assert parity.check_amplitudes(GCC, exe, tmp_path) == 0


@needs_gcc
@pytest.mark.parametrize("case", [
    {"n": 2500, "seed": 1},                                                   # plain 25 s stream
    {"n": 3000, "seed": 2, "gaps": {900: 80_000, 2000: 30_000}},             # a segment break and a small gap
    {"n": 2500, "seed": 3, "spikes": (0, 1, 400, 401, 1500, 2499)},          # spikes, also at the edges
    {"n": 2500, "seed": 4, "start_ts": WRAP - 3_000_000},                    # 32-bit time stamp wraps after 3 s
    {"n": 2200, "seed": 5, "gaps": {2000: 200_000}},                         # last segment (2 s) shorter than a window
])
def test_c_windows_and_features_match_python(exe, tmp_path, case):
    windows, c, c_samples = run_both(exe, synthetic_stream(**case), tmp_path)
    assert len(windows) == len(c) > 0
    assert [w.segment for w in windows] == c["segment"].tolist()
    assert [w.start_s for w in windows] == c["start_s"].tolist()
    assert [w.end_s for w in windows] == c["end_s"].tolist()
    assert np.array_equal(np.stack([w.samples for w in windows]), c_samples)        # bit for bit
    py = pd.DataFrame([window_features(w.samples) for w in windows])
    for f in FLOAT32_FEATURES:
        assert np.array_equal(py[f].to_numpy(), c[f].to_numpy()), f
    for f in set(FEATURE_NAMES) - set(FLOAT32_FEATURES) - {"f_corr_mean"}:
        assert parity.relative_diff(c[f].to_numpy(), py[f].to_numpy()).max() < 1e-9, f   # DFT vs FFT
    # corr_mean lies in [-1, 1]; numpy's float32 matrix product is accurate to ~1e-7 absolute, and the
    # random-phase synthetic signal has correlations near 0, so the check is absolute here
    assert np.abs(c["f_corr_mean"].to_numpy() - py["f_corr_mean"].to_numpy()).max() < 1e-6


@needs_gcc
def test_stream_shorter_than_the_warm_up_gives_no_window(exe, tmp_path):
    windows, c, _ = run_both(exe, synthetic_stream(400, seed=6), tmp_path)
    assert windows == [] and c.empty


def decide_script(rng: np.random.Generator, cfg: DecisionConfig, start_on: bool) -> list[tuple]:
    """A random sequence of updates (some in the hysteresis band) and fault checks."""
    steps, t = [], 0.0
    for _ in range(400):
        t += 2.5 if rng.random() > 0.05 else float(rng.uniform(10, 30))     # sometimes the stream pauses
        if rng.random() < 0.15:
            steps.append(("c", t))
        else:
            p = float(rng.choice([rng.random(), cfg.off_threshold, cfg.on_threshold,
                                  (cfg.off_threshold + cfg.on_threshold) / 2]))
            steps.append(("u", t, p, int(rng.integers(0, 3))))
    return steps


@needs_gcc
@pytest.mark.parametrize("cfg,start_on", [
    (DecisionConfig(smooth_windows=8, on_threshold=0.6, off_threshold=0.4, on_windows=3, off_hold_s=120.0), False),
    (DecisionConfig(smooth_windows=1, on_threshold=0.5, off_threshold=0.5, on_windows=1, off_hold_s=0.0,
                    count_windows=1), True),
    (DecisionConfig(smooth_windows=4, on_threshold=0.7, off_threshold=0.3, on_windows=2, off_hold_s=30.0,
                    fault_after_s=12.0, count_windows=5), False),
    (DecisionConfig(smooth_windows=8, on_threshold=0.6, off_threshold=0.4, on_windows=3, off_hold_s=120.0,
                    off_reset_windows=3), False),
    (DecisionConfig(smooth_windows=2, on_threshold=0.6, off_threshold=0.4, on_windows=1, off_hold_s=20.0,
                    off_reset_windows=2), True),
])
def test_c_decision_matches_python(exe, tmp_path, cfg, start_on):
    rng = np.random.default_rng(cfg.smooth_windows)
    steps = decide_script(rng, cfg, start_on)
    lines = [f"config,{cfg.smooth_windows},{cfg.on_threshold!r},{cfg.off_threshold!r},{cfg.on_windows},"
             f"{cfg.off_hold_s!r},{cfg.fault_after_s!r},{cfg.count_windows},{cfg.off_reset_windows},"
             f"{cfg.off_reset_spike_windows},{int(start_on)},0.0"]
    lines += [",".join(repr(v) if isinstance(v, float) else str(v) for v in s) for s in steps]
    (tmp_path / "in.csv").write_text("\n".join(lines) + "\n")
    parity.run_harness(GCC, [exe, "decide", tmp_path / "in.csv", tmp_path / "out.csv"])
    out = (tmp_path / "out.csv").read_text().splitlines()
    assert out[0] == "config,0" and len(out) == len(lines)

    decider = PresenceDecider(cfg, start_on=start_on, start_s=0.0)
    for step, line in zip(steps, out[1:]):
        fields = line.split(",")
        dec = decider.update(*step[1:]) if step[0] == "u" else decider.check(step[1])
        if dec is None:
            assert fields == ["c", "0"]
            continue
        state, on, has_values, p_smooth, count, changed = fields[2:]
        assert int(state) == parity.STATE_CODE[dec.state] and int(on) == int(dec.device_on)
        assert int(changed) == int(dec.changed) and int(has_values) == int(dec.p_smooth is not None)
        if dec.p_smooth is not None:
            assert float(p_smooth) == dec.p_smooth and int(count) == dec.count


@needs_gcc
def test_c_decision_rejects_bad_input(exe, tmp_path):
    lines = ["config,4,0.6,0.4,2,120.0,15.0,12,1,2,0,10.0", "u,5.0,0.5,1", "u,12.5,1.5,1", "u,12.5,0.5,-1",
             "u,15.0,0.9,1", "u,14.0,0.9,1", "config,0,0.6,0.4,2,120.0,15.0,12,1,2,0,0.0",
             "config,4,0.4,0.6,2,120.0,15.0,12,1,2,0,0.0", "config,4,0.6,0.4,2,120.0,15.0,12,0,2,0,0.0",
             "config,4,0.6,0.4,2,120.0,15.0,12,1,0,0,0.0"]
    (tmp_path / "in.csv").write_text("\n".join(lines) + "\n")
    parity.run_harness(GCC, [exe, "decide", tmp_path / "in.csv", tmp_path / "out.csv"])
    out = (tmp_path / "out.csv").read_text().splitlines()
    assert out[1] == "u,-2"                      # before start_s: time went backwards
    assert out[2] == "u,-1" and out[3] == "u,-1"  # p outside [0, 1], negative count
    assert out[4].startswith("u,0,") and out[5] == "u,-2"
    assert out[6] == "config,-1" and out[7] == "config,-1"
    assert out[8] == "config,-1"                 # off_reset_windows 0
    assert out[9] == "config,-1"                 # off_reset_spike_windows 0
    with pytest.raises(ValueError):
        DecisionConfig(off_reset_windows=0)
    with pytest.raises(ValueError):
        DecisionConfig(off_reset_spike_windows=0)
    with pytest.raises(ValueError):
        PresenceDecider(DecisionConfig(), start_s=10.0).update(5.0, 0.5, 1)


# ---------------------------------------------------------------- one real recording

REAL = parity.RAW_DIR / "roomA_d2_s1" / "roomA_d2_s1_S1.csv"


def room_a_deployed() -> bool:
    """True if the firmware holds the Room A models (not another folder put there by deploy_place)."""
    return exported_model_id() == load_bundle(parity.MODEL_DIR).model_id


@needs_gcc
@pytest.mark.skipif(not REAL.is_file(), reason="recording not present")
def test_real_recording_end_to_end():
    if not room_a_deployed():
        pytest.skip("the firmware holds another model (deploy_place)")
    table, summary, passed = parity.run([f"{REAL.parent.name}/{REAL.name}"], out=None, progress=False)
    assert passed, summary
    assert bool(table.loc[0, "samples_identical"]) and summary["amplitude_mismatches"] == 0
    assert math.isclose(summary["presence_agreement"], 1.0)
