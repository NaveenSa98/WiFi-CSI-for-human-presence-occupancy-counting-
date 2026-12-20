"""Check that the C pipeline (firmware/components/smartroom_dsp + smartroom_model) reproduces Python.

    python -m src.deploy.parity                       # every Room A and Room B recording, models/roomA
    python -m src.deploy.parity --files roomA_d1_s1/E1_quiet.csv
    python -m src.deploy.parity --model-dir models/places/roomC   # after exporting that folder

For each recording the same raw packets go through
  Python: CsiStream -> OccupancyModel.features_of -> OccupancyModel.predict -> PresenceDecider, and
  C:      firmware/tests/test_pipeline (built here with gcc) - the code that will run on the board.
Compared per window: window times, the raw window samples, the 13 features (and f_calc_decorr for a
place model), p_occupied, the presence decision, the count and the device state. The amplitude step is
checked separately on all 65,536 possible (real, imag) pairs. Results go to
reports/tables/parity_c_vs_python.csv.

The C side uses the model exported to firmware/components/smartroom_model; the run is refused if that
is not the model folder given here. The count follows presence on both sides (as on the board and in
the dashboard); the decision settings are the ones export_model writes into the C header.
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.collect.common import EXPECTED_LEN
from src.deploy.export_model import ROOT, ExportError, exported_model_id, load_bundle, load_decision
from src.realtime.calibration import CAL_FEATURE
from src.realtime.decision import DecisionConfig, DeviceState, PresenceDecider
from src.realtime.features import FEATURE_NAMES
from src.realtime.parse import read_recording
from src.realtime.predict import OccupancyModel
from src.realtime.stream import N_SUBCARRIERS, WINDOW_SAMPLES, CsiStream

RAW_DIR = ROOT / "data" / "raw"
MODEL_DIR = ROOT / "models" / "roomA"
FIRMWARE = ROOT / "firmware"
DSP_DIR = FIRMWARE / "components" / "smartroom_dsp"
MODEL_COMPONENT = FIRMWARE / "components" / "smartroom_model"
HARNESS = FIRMWARE / "tests" / "test_pipeline.c"
DEFAULT_OUT = ROOT / "reports" / "tables" / "parity_c_vs_python.csv"
MSYS_GCC = Path(r"C:\msys64\ucrt64\bin\gcc.exe")

STATE_CODE = {DeviceState.OFF: 0, DeviceState.ON: 1, DeviceState.FAULT: 2}
TARGETS = {"presence_agreement": 0.99, "count_agreement": 0.99, "state_agreement": 0.995}
FEATURE_MEDIAN_REL_TARGET = 1e-4


class ParityError(RuntimeError):
    """The harness could not be built or run, or its output is unusable."""


# ----------------------------------------------------------------------------- building and running C

def find_gcc() -> str | None:
    """gcc on PATH, else the MSYS2 install of the development PC."""
    found = shutil.which("gcc")
    if found:
        return found
    return str(MSYS_GCC) if MSYS_GCC.exists() else None


def _env_for(gcc: str) -> dict[str, str]:
    """Environment with gcc's folder on PATH (MSYS2 programs need its DLLs)."""
    return {**os.environ, "PATH": str(Path(gcc).parent) + os.pathsep + os.environ.get("PATH", "")}


def build_harness(gcc: str, build_dir: Path, model_data: Path | None = None) -> Path:
    """Compile test_pipeline.c with every C file of both components; return the executable.

    model_data: a folder written by export_model (include/sr_model_data.h + sr_model_data.c) to use
    instead of the model in the smartroom_model component (default: the component's own).
    """
    model_files = sorted(MODEL_COMPONENT.glob("*.c"))
    includes = [DSP_DIR / "include", MODEL_COMPONENT / "include"]
    if model_data is not None:
        model_files = [f for f in model_files if f.name != "sr_model_data.c"] + [model_data / "sr_model_data.c"]
        includes.insert(0, model_data / "include")          # its sr_model_data.h is found first
    sources = [HARNESS, *sorted(DSP_DIR.glob("*.c")), *model_files]
    exe = build_dir / "test_pipeline.exe"
    cmd = [gcc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off",
           *(f"-I{i}" for i in includes), *map(str, sources), "-lm", "-o", str(exe)]
    result = subprocess.run(cmd, env=_env_for(gcc), capture_output=True, text=True)
    if result.returncode != 0:
        raise ParityError(f"gcc failed:\n{result.stderr}")
    return exe


def run_harness(gcc: str, args: Sequence[str | Path]) -> subprocess.CompletedProcess:
    """Run the harness (path first in args); a usage or input error (exit code 2) raises ParityError."""
    result = subprocess.run([str(a) for a in args], env=_env_for(gcc), capture_output=True, text=True)
    if result.returncode == 2:
        raise ParityError(f"harness failed: {result.stderr.strip()}")
    return result


def check_amplitudes(gcc: str, exe: Path, work: Path) -> int:
    """C amplitudes vs numpy |complex64| for every int8 (real, imag) pair; returns the number that differ."""
    out = work / "amp_table.txt"
    run_harness(gcc, [exe, "amp-table", out])
    c_amp = np.loadtxt(out, dtype=np.float64).astype(np.float32)
    re, im = np.meshgrid(np.arange(-128, 128), np.arange(-128, 128), indexing="ij")
    z = np.empty(re.size, dtype=np.complex64)
    z.real, z.imag = re.ravel(), im.ravel()
    return int((np.abs(z) != c_amp).sum())


# ----------------------------------------------------------------------------- recordings

def raw_packets(path: Path) -> Iterator[tuple[int, list[str]]]:
    """(time stamp, the 128 raw CSI values as text) for every row of a recording, in file order."""
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        for row_number, row in enumerate(reader, start=2):
            values = row["data"].strip().strip("[]").split(",")
            if len(values) != EXPECTED_LEN:
                raise ParityError(f"{path.name}, row {row_number}: {len(values)} CSI values")
            yield int(row["local_timestamp"]), [v.strip() for v in values]


def write_packet_file(path: Path, out: Path) -> int:
    """Recording -> the harness's packet file (time stamp + raw values); returns the packet count."""
    n = 0
    with out.open("w", newline="\n") as f:
        f.write("timestamp_us," + ",".join(f"v{i}" for i in range(EXPECTED_LEN)) + "\n")
        for ts, values in raw_packets(path):
            f.write(f"{ts}," + ",".join(values) + "\n")
            n += 1
    return n


def python_windows(path: Path, model: OccupancyModel, config: DecisionConfig) -> tuple[pd.DataFrame, np.ndarray]:
    """The Python pipeline on one recording: one row per window, plus the (n, 100, 52) window samples."""
    stream = CsiStream()
    decider = PresenceDecider(config, start_on=False, start_s=0.0)
    rows: list[dict[str, Any]] = []
    samples: list[np.ndarray] = []

    def handle(windows) -> None:
        for w in windows:
            features = model.features_of(w.samples)
            pred = model.predict(features)
            dec = decider.update(w.end_s, pred.p_occupied, pred.count)
            samples.append(w.samples)
            rows.append({"segment": w.segment, "start_s": w.start_s, "end_s": w.end_s, **features,
                         "p_occupied": pred.p_occupied, "count": pred.count, "state": STATE_CODE[dec.state],
                         "device_on": int(dec.device_on), "p_smooth": dec.p_smooth, "vote_count": dec.count})

    for packet in read_recording(path):
        handle(stream.push(packet))
    handle(stream.flush())
    shape = (len(samples), WINDOW_SAMPLES, N_SUBCARRIERS)
    return pd.DataFrame(rows), (np.stack(samples) if samples else np.empty(shape, dtype=np.float32))


INT_COLUMNS = ("segment", "count", "state", "device_on", "vote_count", "error")


def read_c_table(path: Path) -> pd.DataFrame:
    """The harness's window CSV, parsed with Python's float() so every %.17g value comes back exactly."""
    with path.open(newline="") as f:
        rows = [{k: int(v) if k in INT_COLUMNS else float(v) for k, v in row.items()} for row in csv.DictReader(f)]
    return pd.DataFrame(rows)


def c_windows(gcc: str, exe: Path, packets: Path, work: Path) -> tuple[pd.DataFrame, np.ndarray]:
    """The C pipeline on one packet file: one row per window, plus the window samples."""
    out, samples_bin = work / "c_windows.csv", work / "c_samples.bin"
    result = run_harness(gcc, [exe, "run", packets, out, "--samples", samples_bin, "--follows", "1"])
    table = read_c_table(out)
    if table.empty:
        table = pd.DataFrame(columns=["segment", "start_s", "end_s", "error"])
    if result.returncode != 0 or (table["error"] != 0).any():
        raise ParityError(f"C pipeline reported errors: {result.stdout.strip()} {result.stderr.strip()}")
    samples = np.fromfile(samples_bin, dtype=np.float32)
    if samples.size != len(table) * WINDOW_SAMPLES * N_SUBCARRIERS:
        raise ParityError("C sample dump does not match the window count")
    return table, samples.reshape(len(table), WINDOW_SAMPLES, N_SUBCARRIERS)


# ----------------------------------------------------------------------------- comparison

def relative_diff(c: np.ndarray, py: np.ndarray) -> np.ndarray:
    """|c - py| / |py| (|c - py| where py is 0)."""
    diff = np.abs(c - py)
    scale = np.abs(py)
    return np.where(scale > 0, diff / np.where(scale > 0, scale, 1.0), diff)


def compare(py: pd.DataFrame, py_samples: np.ndarray, c: pd.DataFrame, c_samples: np.ndarray,
            threshold: float, features: Sequence[str] = FEATURE_NAMES) -> dict[str, Any]:
    """Per-file comparison of the two pipelines (windows are matched by position; times must agree).

    features: the feature columns to compare (FEATURE_NAMES, plus f_calc_decorr for a place model).
    """
    n = min(len(py), len(c))
    same_windows = len(py) == len(c) and all(
        np.array_equal(py[col].to_numpy()[:n], c[col].to_numpy()[:n]) for col in ("segment", "start_s", "end_s"))
    result: dict[str, Any] = {"windows_py": len(py), "windows_c": len(c), "same_windows": bool(same_windows)}
    if n == 0 or not same_windows:
        return result
    rel = {f: relative_diff(c[f].to_numpy(float), py[f].to_numpy(float)) for f in features}
    worst = max(features, key=lambda f: rel[f].max())
    occupied_py = py["p_occupied"].to_numpy() >= threshold
    occupied_c = c["p_occupied"].to_numpy() >= threshold
    result.update({
        "samples_identical": bool(np.array_equal(py_samples, c_samples)),
        "samples_max_abs_diff": float(np.abs(py_samples.astype(np.float64) - c_samples).max()),
        "features_identical": int(sum(np.array_equal(c[f].to_numpy(float), py[f].to_numpy(float))
                                      for f in features)),
        "feature_max_rel_diff": float(rel[worst].max()),
        "worst_feature": worst,
        "p_max_abs_diff": float(np.abs(c["p_occupied"].to_numpy() - py["p_occupied"].to_numpy()).max()),
        "presence_agree": int((occupied_py == occupied_c).sum()),
        "count_agree": int((py["count"].to_numpy() == c["count"].to_numpy()).sum()),
        "state_agree": int((py["device_on"].to_numpy() == c["device_on"].to_numpy()).sum()),
        **{f"rel_{f}": float(rel[f].max()) for f in features},
    })
    result["_rel"] = np.concatenate([rel[f] for f in features])             # for the overall median
    return result


def recordings(files: Sequence[str] | None) -> list[Path]:
    """The recordings to check: the given ones (relative to data/raw), else every Room A and Room B file."""
    if files:
        paths = [RAW_DIR / f for f in files]
        missing = [str(p) for p in paths if not p.is_file()]
        if missing:
            raise ParityError(f"recordings not found: {missing}")
        return paths
    return sorted(p for p in RAW_DIR.glob("room[AB]_*/*.csv"))


def summarise(table: pd.DataFrame, rels: list[np.ndarray], amp_mismatches: int) -> tuple[dict[str, Any], bool]:
    """Overall numbers and whether every target is met."""
    windows = int(table["windows_py"].sum())
    compared = table[table["same_windows"]]
    n = int(compared["windows_py"].sum())
    all_rel = np.concatenate(rels) if rels else np.array([np.nan])
    summary = {
        "recordings": len(table),
        "windows": windows,
        "amplitude_mismatches": amp_mismatches,
        "recordings_with_same_windows": int(table["same_windows"].sum()),
        "recordings_with_identical_samples": int(compared["samples_identical"].sum()) if n else 0,
        "feature_median_rel_diff": float(np.median(all_rel)),
        "feature_max_rel_diff": float(np.max(all_rel)),
        "p_max_abs_diff": float(compared["p_max_abs_diff"].max()) if n else float("nan"),
        "presence_agreement": compared["presence_agree"].sum() / n if n else 0.0,
        "count_agreement": compared["count_agree"].sum() / n if n else 0.0,
        "state_agreement": compared["state_agree"].sum() / n if n else 0.0,
    }
    passed = (amp_mismatches == 0 and summary["recordings_with_same_windows"] == len(table)
              and summary["feature_median_rel_diff"] < FEATURE_MEDIAN_REL_TARGET
              and all(summary[k] >= v for k, v in TARGETS.items()))
    return summary, passed


def check_exported(model_dir: Path) -> str:
    """The model id of model_dir; ParityError unless it is the model exported to the firmware."""
    try:
        wanted, exported = load_bundle(model_dir).model_id, exported_model_id()
    except ExportError as exc:
        raise ParityError(str(exc)) from exc
    if wanted != exported:
        raise ParityError(f"the firmware holds model {exported}, but {model_dir} is {wanted}: "
                          f"export it first (python -m src.deploy.export_model --model-dir {model_dir})")
    return wanted


def run(files: Sequence[str] | None = None, out: Path | None = DEFAULT_OUT,
        progress: bool = True, model_dir: Path = MODEL_DIR) -> tuple[pd.DataFrame, dict[str, Any], bool]:
    """Build the harness, compare every recording; returns (per-file table, summary, passed)."""
    gcc = find_gcc()
    if gcc is None:
        raise ParityError("gcc not found (install MSYS2 gcc or put gcc on PATH)")
    check_exported(model_dir)
    model = OccupancyModel(model_dir, follows_presence=True)
    try:
        config = load_decision(model_dir)
    except ExportError as exc:
        raise ParityError(str(exc)) from exc
    features = list(FEATURE_NAMES) + ([CAL_FEATURE] if model.needs_baseline else [])
    paths = recordings(files)
    rows, rels = [], []
    with tempfile.TemporaryDirectory(prefix="sr_parity_") as tmp:
        work = Path(tmp)
        exe = build_harness(gcc, work)
        amp_mismatches = check_amplitudes(gcc, exe, work)
        for path in paths:
            packets = work / "packets.csv"
            write_packet_file(path, packets)
            py, py_samples = python_windows(path, model, config)
            c, c_samples = c_windows(gcc, exe, packets, work)
            result = compare(py, py_samples, c, c_samples, model.threshold, features)
            rel = result.pop("_rel", None)
            if rel is not None:
                rels.append(rel)
            rows.append({"file": f"{path.parent.name}/{path.name}", **result})
            if progress:
                print(f"{rows[-1]['file']}: {result['windows_py']} windows, "
                      f"same={result['same_windows']}, samples identical={result.get('samples_identical')}, "
                      f"max feature rel diff={result.get('feature_max_rel_diff', float('nan')):.1e}")
    table = pd.DataFrame(rows)
    summary, passed = summarise(table, rels, amp_mismatches)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(out, index=False)
    return table, summary, passed


def main(argv: Sequence[str] | None = None) -> int:
    """Command line entry point; exit code 0 = every target met."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--files", nargs="+", help="recordings relative to data/raw (default: all rooms A and B)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="per-recording table (CSV)")
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR,
                        help="model folder; must be the one exported to the firmware")
    args = parser.parse_args(argv)
    try:
        table, summary, passed = run(args.files, args.out, model_dir=args.model_dir)
    except ParityError as exc:
        print(f"parity check failed to run: {exc}", file=sys.stderr)
        return 2
    print()
    for key, value in summary.items():
        print(f"  {key:<36} {value:.6g}" if isinstance(value, float) else f"  {key:<36} {value}")
    feature_cols = [f"rel_{f}" for f in (*FEATURE_NAMES, CAL_FEATURE) if f"rel_{f}" in table]
    if feature_cols:
        print("\n  largest relative difference per feature:")
        for col in feature_cols:
            print(f"    {col[4:]:<24} {table[col].max():.2e}")
    print(f"\nsaved {args.out}\n{'PASSED' if passed else 'FAILED'}: targets {TARGETS}, "
          f"feature median rel diff < {FEATURE_MEDIAN_REL_TARGET}, identical windows, exact amplitudes")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
