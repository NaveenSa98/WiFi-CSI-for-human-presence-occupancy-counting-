"""Replay recorded CSI files through the real-time pipeline, as if the packets were arriving live."""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score

from src.collect.common import TIMESTAMP_WRAP
from src.realtime.parse import read_recording
from src.realtime.predict import OccupancyModel, Prediction
from src.realtime.stream import CsiStream, Window

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
MANIFEST = RAW_DIR / "manifest.csv"
MODELS_DIR = PROJECT_ROOT / "models" / "roomA"
DEFAULT_OUT = PROJECT_ROOT / "reports" / "tables" / "replay_{models}.csv"
END_TRIM_S = 5.0                                   # signal_processing.ipynb, cell 24
LABEL_COLUMNS = ["session_id", "block", "count", "presence", "activity", "posture", "disturbance"]
MODEL_SETS = ("lodo", "final")


@dataclass(frozen=True)
class WindowResult:
    """Prediction for one window of one recording (times in seconds since its first packet)."""

    file: str
    segment: int
    start_s: float
    end_s: float
    prediction: Prediction


@dataclass(frozen=True)
class RecordingResult:
    """All windows of one recording, plus its end time (for the end trim)."""

    file: str
    windows: list[WindowResult]
    recording_end_s: float | None


class Pacer:
    """Sleep so that packets come out at their recorded times, divided by ``speed``.

    Uses one absolute schedule from the first packet, so sleep errors do not add up.
    sleep: the function that waits (seconds); e.g. ``threading.Event.wait`` so a stop can interrupt it.
    """

    def __init__(self, speed: float, sleep: Callable[[float], object] = time.sleep) -> None:
        if speed <= 0:
            raise ValueError("speed must be > 0")
        self._speed = speed
        self._sleep = sleep
        self._start = 0.0
        self._elapsed_s = 0.0
        self._last_ts: int | None = None

    def wait(self, timestamp_us: int) -> None:
        if self._last_ts is None:
            self._start = time.perf_counter()
        else:
            self._elapsed_s += ((timestamp_us - self._last_ts) % TIMESTAMP_WRAP) / 1e6
        self._last_ts = timestamp_us
        delay = self._start + self._elapsed_s / self._speed - time.perf_counter()
        if delay > 0:
            self._sleep(delay)


def replay_recording(
    path: str | Path,
    model: OccupancyModel,
    speed: float | None = None,
    on_window: Callable[[WindowResult], None] | None = None,
) -> RecordingResult:
    """Push one recorded file through the pipeline, one packet at a time.

    speed:     None = as fast as possible; otherwise pace packets by their time stamps.
    on_window: called with each result as soon as its window is complete (e.g. a dashboard).
    """
    path = Path(path)
    name = f"{path.parent.name}/{path.name}"
    stream = CsiStream()
    pacer = Pacer(speed) if speed is not None else None
    results: list[WindowResult] = []

    def handle(windows: list[Window]) -> None:
        for w in windows:
            result = WindowResult(name, w.segment, w.start_s, w.end_s,
                                  model.predict(model.features_of(w.samples)))
            results.append(result)
            if on_window is not None:
                on_window(result)

    for packet in read_recording(path):
        if pacer is not None:
            pacer.wait(packet.timestamp_us)
        handle(stream.push(packet))
    handle(stream.flush())
    return RecordingResult(name, results, stream.last_sample_s)


def load_manifest(path: str | Path | None = None) -> pd.DataFrame:
    """Recording list with true labels, one row per file, in recording order (default: MANIFEST)."""
    path = MANIFEST if path is None else path
    manifest = pd.read_csv(path, parse_dates=["start"])
    missing = {"file", "start", *LABEL_COLUMNS} - set(manifest.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    if manifest["file"].duplicated().any():
        raise ValueError(f"{path}: duplicate file rows")
    return manifest.sort_values("start").set_index("file")


def model_dir_for(session: str, models: str) -> Path:
    """Folder of the model set used to replay ``session``."""
    if models == "final":
        return MODELS_DIR
    if models == "lodo":
        return MODELS_DIR / "lodo" / session
    raise ValueError(f"models must be one of {MODEL_SETS}, got {models!r}")


def _load_model(session: str, models: str) -> OccupancyModel:
    model_dir = model_dir_for(session, models)
    if not model_dir.is_dir():
        raise FileNotFoundError(f"no {models} model set for {session} ({model_dir}); "
                                "sessions without one can only be replayed with models='final'")
    model = OccupancyModel(model_dir)
    held_out = model.config.get("held_out_day")
    if models == "lodo" and held_out != session:
        raise ValueError(f"{model_dir} holds out {held_out!r}, not {session!r}")
    return model


def replay_files(
    files: Iterable[str],
    manifest: pd.DataFrame,
    models: str = "lodo",
    speed: float | None = None,
    on_window: Callable[[WindowResult], None] | None = None,
    progress: Callable[[str], None] | None = print,
) -> pd.DataFrame:
    """Replay recordings (manifest file names) and return one row per window with true labels."""
    loaded: dict[str, OccupancyModel] = {}
    rows = []
    for file in files:
        labels = manifest.loc[file]
        session = labels["session_id"]
        if session not in loaded:
            loaded[session] = _load_model(session, models)
        model = loaded[session]

        result = replay_recording(RAW_DIR / file, model, speed=speed, on_window=on_window)
        end = result.recording_end_s
        for w in result.windows:
            p = w.prediction
            rows.append({
                "file": file,
                **{f"true_{c}" if c in ("count", "presence") else c: labels[c] for c in LABEL_COLUMNS},
                "model_set": str(model_dir_for(session, models).relative_to(PROJECT_ROOT).as_posix()),
                "segment": w.segment,
                "start_s": w.start_s,
                "end_s": w.end_s,
                "end_trim": end is None or w.end_s > end - END_TRIM_S,
                "p_occupied": p.p_occupied,
                "occupied": int(p.occupied),
                "count": p.count,
                **{f"p_count_{c}": v for c, v in zip(model.count_classes, p.count_proba)},
            })
        if progress is not None:
            progress(f"{file}: {len(result.windows)} windows")
    return pd.DataFrame(rows)


def summarise(table: pd.DataFrame) -> pd.DataFrame:
    """Per-session scores on the windows the notebook uses (end_trim=False)."""
    used = table[~table["end_trim"]]
    rows = {}
    for session, part in used.groupby("session_id", sort=False):
        rows[session] = {
            "windows": len(part),
            "presence_balanced_accuracy": balanced_accuracy_score(part["true_presence"], part["occupied"]),
            "count_macro_f1": f1_score(part["true_count"], part["count"], average="macro"),
        }
    return pd.DataFrame(rows).T


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--models", choices=MODEL_SETS, default="lodo")
    parser.add_argument("--sessions", nargs="+", help="session ids (default: all Room A sessions)")
    parser.add_argument("--files", nargs="+", help="manifest file names, instead of --sessions")
    parser.add_argument("--speed", type=float, help="1 = real time; omit for as fast as possible")
    parser.add_argument("--out", type=Path, help="output CSV (default: reports/tables/replay_<models>.csv)")
    args = parser.parse_args(argv)

    manifest = load_manifest()
    if args.files:
        unknown = sorted(set(args.files) - set(manifest.index))
        if unknown:
            parser.error(f"not in the manifest: {unknown}")
        files = [f for f in manifest.index if f in set(args.files)]
    else:
        sessions = args.sessions or sorted(s for s in manifest["session_id"].unique() if s.startswith("roomA"))
        unknown = sorted(set(sessions) - set(manifest["session_id"]))
        if unknown:
            parser.error(f"unknown sessions: {unknown}")
        files = manifest.index[manifest["session_id"].isin(sessions)].tolist()

    table = replay_files(files, manifest, models=args.models, speed=args.speed)
    out = args.out or Path(str(DEFAULT_OUT).format(models=args.models))
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(f"\nsaved {len(table)} windows to {out}")
    print(summarise(table).round(3).to_string())


if __name__ == "__main__":
    main()