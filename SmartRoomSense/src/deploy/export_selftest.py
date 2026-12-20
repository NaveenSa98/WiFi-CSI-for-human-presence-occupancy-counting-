"""Generate the board's start-up self-test: the start of real recordings + Python's results for them.

    python -m src.deploy.export_selftest                                   # models/roomA
    python -m src.deploy.export_selftest --model-dir models/places/roomC   # a model adapted to a place

For each case the first packets of a recording (raw CSI values exactly as recorded) are stored, up to
the packet that completes the requested number of windows. The Python pipeline (CsiStream ->
window features -> OccupancyModel with the count following presence) gives the expected window
times, features (with f_calc_decorr when the model uses a baseline), p_occupied and count. At boot
the board pushes the same packets through its C pipeline and models and compares, which checks the
code on the real chip (its FPU and maths library), not only on the PC.

The model folder must be the one exported to the firmware (export_model): the ids are compared here,
and again on the board. The cases are Room A recordings for every model: the self-test checks the
arithmetic, not how well the model fits the room.

Writes firmware/smartroom_node/main/selftest_data.h and selftest_data.c.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.collect.common import EXPECTED_LEN
from src.deploy.export_model import ROOT, ExportError, _wrap, c_double, exported_model_id, load_bundle
from src.deploy.parity import DSP_DIR, FIRMWARE, MODEL_COMPONENT, _env_for, raw_packets
from src.realtime.calibration import CAL_FEATURE
from src.realtime.features import FEATURE_NAMES
from src.realtime.parse import CsiPacket, amplitude_from_values
from src.realtime.predict import OccupancyModel
from src.realtime.stream import CsiStream

RAW_DIR = ROOT / "data" / "raw"
MODEL_DIR = ROOT / "models" / "roomA"
DEFAULT_OUT_DIR = ROOT / "firmware" / "smartroom_node" / "main"
SELFTEST_RUNNER = FIRMWARE / "tests" / "test_selftest.c"
HEADER_NAME = "selftest_data.h"
SOURCE_NAME = "selftest_data.c"

# An empty room (low p, count 0) and two people (high p, count 2): both sides of the threshold.
DEFAULT_CASES = ("roomA_d1_s1/roomA_d1_s1_E1.csv", "roomA_d1_s1/roomA_d1_s1_T4.csv")
DEFAULT_WINDOWS = 2
TIMESTAMP_WRAP = 2 ** 32
# A window this close to a decision boundary could flip on the chip's last-bit differences: refused.
BOUNDARY_MARGIN = 1e-3


class SelftestError(RuntimeError):
    """A case cannot be built (bad recording, too few windows, value out of int8)."""


@dataclass(frozen=True)
class ExpectedWindow:
    """Python's result for one window."""

    segment: int
    end_s: float
    features: tuple[float, ...]       # FEATURE_NAMES order (= sr_feature_names)
    p_occupied: float
    count: int
    decorr: float | None = None       # f_calc_decorr, if the model uses a baseline


@dataclass(frozen=True)
class Case:
    """The first packets of one recording and the windows they produce."""

    name: str
    timestamps: np.ndarray            # (n,) uint32 time stamps, as the board receives them
    raw: np.ndarray                   # (n, 128) int8 raw CSI values
    windows: tuple[ExpectedWindow, ...]


def _check_margin(relative_path: str, index: int, threshold: float, pred) -> None:
    """SelftestError if the window's answer is within BOUNDARY_MARGIN of flipping (presence, or 1 vs 2)."""
    if abs(pred.p_occupied - threshold) < BOUNDARY_MARGIN:
        raise SelftestError(f"{relative_path} w{index}: p_occupied {pred.p_occupied:.6f} is too close to the "
                            f"threshold for a reliable check; choose other --cases")
    if pred.occupied and abs(pred.count_proba[1] - pred.count_proba[2]) < BOUNDARY_MARGIN:
        raise SelftestError(f"{relative_path} w{index}: 1 and 2 people are almost equally likely; "
                            f"choose other --cases")


def build_case(relative_path: str, model: OccupancyModel, n_windows: int) -> Case:
    """Read packets until the Python pipeline has produced n_windows windows (no flush at the end,
    because the board never flushes a live stream)."""
    if n_windows < 1:
        raise SelftestError(f"n_windows must be >= 1, got {n_windows}")
    path = RAW_DIR / relative_path
    stream = CsiStream()
    timestamps: list[int] = []
    raws: list[list[int]] = []
    windows: list[ExpectedWindow] = []
    for timestamp, text_values in raw_packets(path):
        values = [int(v) for v in text_values]
        if len(values) != EXPECTED_LEN or min(values) < -128 or max(values) > 127:
            raise SelftestError(f"{relative_path}: packet {len(raws)} is not {EXPECTED_LEN} int8 values")
        # Same construction as parse.packet_from_fields; the board gets the time stamp as uint32.
        packet = CsiPacket(timestamp_us=timestamp, amplitude=amplitude_from_values(values))
        timestamps.append(timestamp % TIMESTAMP_WRAP)
        raws.append(values)
        for w in stream.push(packet):
            features = model.features_of(w.samples)
            if [n for n in features if n != CAL_FEATURE] != list(FEATURE_NAMES):
                raise SelftestError(f"feature order {list(features)} differs from FEATURE_NAMES")
            pred = model.predict(features)
            _check_margin(relative_path, len(windows), model.threshold, pred)
            decorr = features.get(CAL_FEATURE)
            windows.append(ExpectedWindow(segment=int(w.segment), end_s=float(w.end_s),
                                          features=tuple(float(features[n]) for n in FEATURE_NAMES),
                                          p_occupied=float(pred.p_occupied), count=int(pred.count),
                                          decorr=None if decorr is None else float(decorr)))
        if len(windows) >= n_windows:
            break
    if len(windows) != n_windows:
        raise SelftestError(f"{relative_path}: got {len(windows)} windows, wanted exactly {n_windows}")
    return Case(name=Path(relative_path).stem, timestamps=np.asarray(timestamps, dtype=np.uint32),
                raw=np.asarray(raws, dtype=np.int8), windows=tuple(windows))


def has_decorr(cases: Sequence[Case]) -> bool:
    """True if the windows carry f_calc_decorr; SelftestError if only some do."""
    flags = {w.decorr is not None for c in cases for w in c.windows}
    if len(flags) > 1:
        raise SelftestError("some windows have f_calc_decorr and some do not")
    return flags == {True}


def render_header(model_id: str, n_cases: int, with_decorr: bool = False) -> str:
    """Contents of selftest_data.h (types and the case table)."""
    return f"""/*
 * {HEADER_NAME} - GENERATED by `python -m src.deploy.export_selftest`. Do not edit.
 * Start-up self-test data: real packets and Python's results for them (see node_selftest.h).
 */
#ifndef SELFTEST_DATA_H
#define SELFTEST_DATA_H

#include <stdint.h>

#include "sr_dsp_consts.h"

/* Model the expected results were made with; must equal SR_MODEL_ID. */
#define NODE_SELFTEST_MODEL_ID "{model_id}"
#define NODE_SELFTEST_N_CASES {n_cases}
/* 1: the model uses a baseline and every window's f_calc_decorr is checked too. */
#define NODE_SELFTEST_HAS_DECORR {int(with_decorr)}

typedef struct {{
    int32_t segment;
    double end_s;
    double features[SR_N_FEATURES];          /* sr_feature_names order */
    double p_occupied;
    int32_t count;                           /* count following presence */
    double decorr;                           /* f_calc_decorr (0 when NODE_SELFTEST_HAS_DECORR is 0) */
}} node_selftest_window_t;

typedef struct {{
    const char *name;
    int32_t n_packets;
    const uint32_t *timestamps;              /* [n_packets] */
    const int8_t (*raw)[SR_N_RAW];           /* [n_packets][SR_N_RAW] */
    int32_t n_windows;
    const node_selftest_window_t *windows;   /* [n_windows] */
}} node_selftest_case_t;

extern const node_selftest_case_t node_selftest_cases[NODE_SELFTEST_N_CASES];

#endif /* SELFTEST_DATA_H */
"""


def _case_c(index: int, case: Case) -> str:
    """C arrays for one case."""
    ts = _wrap([f"{int(t)}u" for t in case.timestamps], 8)
    rows = ",\n".join("    {" + ", ".join(str(int(v)) for v in row) + "}" for row in case.raw)
    windows = []
    for w in case.windows:
        features = ", ".join(c_double(f) for f in w.features)
        decorr = c_double(0.0 if w.decorr is None else w.decorr)
        windows.append(f"    {{{w.segment}, {c_double(w.end_s)},\n     {{{features}}},\n"
                       f"     {c_double(w.p_occupied)}, {w.count}, {decorr}}}")
    return (f"/* {case.name}: {len(case.timestamps)} packets, {len(case.windows)} windows */\n"
            f"static const uint32_t case{index}_timestamps[] = {{\n{ts}\n}};\n"
            f"static const int8_t case{index}_raw[][SR_N_RAW] = {{\n{rows}\n}};\n"
            f"static const node_selftest_window_t case{index}_windows[] = {{\n" + ",\n".join(windows) + "\n};\n")


def render_source(cases: Sequence[Case]) -> str:
    """Contents of selftest_data.c."""
    parts = [f"""/*
 * {SOURCE_NAME} - GENERATED by `python -m src.deploy.export_selftest`. Do not edit.
 */
#include "{HEADER_NAME}"
"""]
    parts += [_case_c(i, c) for i, c in enumerate(cases)]
    entries = [f'    {{"{c.name}", {len(c.timestamps)}, case{i}_timestamps, case{i}_raw, '
               f"{len(c.windows)}, case{i}_windows}}" for i, c in enumerate(cases)]
    parts.append("const node_selftest_case_t node_selftest_cases[NODE_SELFTEST_N_CASES] = {\n"
                 + ",\n".join(entries) + "\n};\n")
    return "\n".join(parts)


def write_c(model_id: str, cases: Sequence[Case], out_dir: Path) -> tuple[Path, Path]:
    """Write selftest_data.h and selftest_data.c into out_dir."""
    if not cases:
        raise SelftestError("no cases")
    out_dir.mkdir(parents=True, exist_ok=True)
    header, source = out_dir / HEADER_NAME, out_dir / SOURCE_NAME
    header.write_text(render_header(model_id, len(cases), has_decorr(cases)), encoding="utf-8", newline="\n")
    source.write_text(render_source(cases), encoding="utf-8", newline="\n")
    return header, source


def run_on_pc(gcc: str, work: Path, data_dir: Path = DEFAULT_OUT_DIR,
              model_data: Path | None = None) -> subprocess.CompletedProcess:
    """Build the board's self-test (node_selftest.c + firmware/tests/test_selftest.c) with gcc and run it.

    data_dir: folder with selftest_data.h/.c (default: the firmware's). node_selftest.c includes
    "selftest_data.h" from its own folder first, so for another folder node_selftest.c/.h are copied
    next to the data. model_data: an export_model output folder to use instead of the component's model.
    SelftestError if it does not build; otherwise the finished process (exit 0 = pass, 1 = fail).
    """
    if data_dir.resolve() != DEFAULT_OUT_DIR.resolve():
        for name in ("node_selftest.c", "node_selftest.h"):
            shutil.copy(DEFAULT_OUT_DIR / name, data_dir / name)
    model_files = sorted(MODEL_COMPONENT.glob("*.c"))
    includes = [data_dir, DSP_DIR / "include", MODEL_COMPONENT / "include"]
    if model_data is not None:
        model_files = [f for f in model_files if f.name != "sr_model_data.c"] + [model_data / "sr_model_data.c"]
        includes.insert(1, model_data / "include")
    sources = [SELFTEST_RUNNER, data_dir / "node_selftest.c", data_dir / SOURCE_NAME,
               *sorted(DSP_DIR.glob("*.c")), *model_files]
    exe = work / "test_selftest.exe"
    cmd = [gcc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off",
           *(f"-I{i}" for i in includes), *map(str, sources), "-lm", "-o", str(exe)]
    build = subprocess.run(cmd, env=_env_for(gcc), capture_output=True, text=True)
    if build.returncode != 0:
        raise SelftestError(f"self-test does not build:\n{build.stderr}")
    return subprocess.run([str(exe)], env=_env_for(gcc), capture_output=True, text=True)


def model_id_from_header() -> str:
    """SR_MODEL_ID of the models exported to the firmware (the C side checks the two are equal)."""
    try:
        return exported_model_id()
    except ExportError as exc:
        raise SelftestError(str(exc)) from exc


def main(argv: Sequence[str] | None = None) -> int:
    """Command line entry point; returns the process exit code."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR,
                        help="model folder; must be the one exported to the firmware")
    parser.add_argument("--cases", nargs="+", default=list(DEFAULT_CASES), help="recordings, relative to data/raw")
    parser.add_argument("--windows", type=int, default=DEFAULT_WINDOWS, help="windows per case")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR, help="output folder")
    args = parser.parse_args(argv)
    try:
        exported = model_id_from_header()
        wanted = load_bundle(args.model_dir).model_id
        if wanted != exported:
            raise SelftestError(f"the firmware holds model {exported}, but {args.model_dir} is {wanted}: "
                                f"run export_model --model-dir {args.model_dir} first")
        model = OccupancyModel(args.model_dir, follows_presence=True)
        cases = [build_case(c, model, args.windows) for c in args.cases]
        header, source = write_c(exported, cases, args.out)
    except (SelftestError, ExportError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    for c in cases:
        summary = ", ".join(f"p={w.p_occupied:.3f} count={w.count}"
                            + ("" if w.decorr is None else f" decorr={w.decorr:.4f}") for w in c.windows)
        print(f"{c.name}: {len(c.timestamps)} packets -> {summary}")
    print(f"wrote {header} and {source}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
