"""Dashboard server: serves ``dashboard/public``, the JSON API and the live WebSocket.

Two live modes: "pc" (a packet source: this PC runs the models, engine.py) and "board" (the
ESP32-S3 runs them and its MQTT messages arrive through board.py). Calibration needs raw packets,
so it is refused in board mode.

Endpoints so far:
    GET /api/state  -> {"model": {"label", "sub", "path", "details": [[name, value], ...]},
                        "mode": "pc" | "board" | None, "source": str | None, "last": window | None,
                        "health": health message + "pps_history" | None,
                        "device": device message (board.py) | None}
    GET /api/history?seconds=600 -> {"threshold": float, "entries": [{"ts", "count", "p_occupied"}, ...],
                                     "device": [{"ts", "state", "device_on"}, ...] (board mode; else [])}
    GET  /api/calibration        -> {"recipe": {"error", "steps": [{"name", "count", "seconds", "baseline"}],
                                                "record_s"}, "session": session | None}
    POST /api/calibration/start  {"place", "room_empty", "overwrite"} -> {"session": session}
    POST /api/calibration/cancel -> {"session": None, "cancelled": bool}   (deletes a trained, unused model)
    POST /api/calibration/step/start {"name"} -> {"session": session}   (also a redo)
    POST /api/calibration/step/stop           -> {"session": session}   (discards the step)
    POST /api/calibration/step/skip  {"name"} -> {"session": session}
         (the step requests act on the training steps, stage "recording")
    POST /api/calibration/finish -> {"session": session}   (stage "training"; "trained" arrives on /ws)
    POST /api/calibration/test/start -> {"session": session}   (runs or reruns the scripted held-out test)
    POST /api/calibration/test/stop  -> {"session": session}   (done parts are kept)
    GET  /api/calibration/comparison -> {"comparison": ...}  (model in use vs trained model on the test
                                        parts done so far, see compare.compare_models; 409 "stage" if none)
    POST /api/calibration/use    -> {"session": session}   (moves the trained model into place, puts it in use)
    POST /api/calibration/keep   -> {"session": session}   (deletes the trained model; nothing changes)
         session = {"place", "overwrite", "started_at", "steps": [step], "test": test | None, "tests": [part],
                    "stage", "finish": {"ok", "problem"}, "decide": {"ok", "problem"}, "train_error",
                    "candidate", "outcome", "result"}
         step = {"name", "count", "baseline", "status", "windows", "expected", "min_windows", "elapsed_s",
                 "seconds", "error"}
         test = {"status", "elapsed_s", "total_s", "lead_in_s", "settle_s", "error"}
         part = {"name", "count", "status", "windows", "expected", "min_windows", "elapsed_s", "seconds",
                 "at_s", "scored_from_s", "error"}  (calibration.Session.to_json)
         refusals: 404/409/422/500/503 with detail {"code", "message"} (calibration.Refused)
    WS  /ws         -> one JSON message per window (engine.py, or board.py in board mode), one health
                       message per second (health.py / board.BoardHealthTracker), in board mode a
                       "device" message after every board message (board.py),
                       and {"type": "calibration", "session": session | None} after every calibration change,
                       and {"type": "model", "model": {...as in /api/state}, "threshold"} when a calibrated
                       model is put in use
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import AsyncGenerator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.dashboard.board import DEFAULT_PORT, DEFAULT_PREFIX, BoardBridge, BoardHealthTracker
from src.dashboard.board_log import BoardLog
from src.dashboard.calibration import CalibrationManager, Refused
from src.dashboard.compare import Contender, compare_models
from src.dashboard.engine import Engine
from src.dashboard.health import TICK_S, HealthTracker
from src.dashboard.history import HISTORY_S
from src.dashboard.hub import Broadcaster
from src.dashboard.sources import PacketSource
from src.realtime.predict import OccupancyModel

log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PUBLIC_DIR = PROJECT_ROOT / "dashboard" / "public"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "roomA"
RECIPE_DIR = PROJECT_ROOT / "models" / "calibration"
PLACES_DIR = PROJECT_ROOT / "models" / "places"
BOARD_LOG_DIR = PROJECT_ROOT / "logs" / "board"

# HTTP status for each Refused code: bad input 422, unknown step 404, clashes with the current
# state 409, a server-side failure 500, missing server-side parts 503.
REFUSED_STATUS = {"name": 422, "empty": 422, "baseline": 422, "step": 404,
                  "exists": 409, "active": 409, "session": 409, "busy": 409, "idle": 409, "stream": 409,
                  "finish": 409, "training": 409, "stage": 409, "use": 500, "recipe": 503, "source": 503}


class StartRequest(BaseModel):
    """Body of POST /api/calibration/start."""

    place: str
    room_empty: bool
    overwrite: bool = False


class StepRequest(BaseModel):
    """Body of POST /api/calibration/step/start and /step/skip."""

    name: str


@dataclass(frozen=True)
class ModelInfo:
    """How the page names a model folder.

    label:   "Room A (base)" for the base models, "Adapted: <place>" for a calibrated place.
    sub:     when it was made and where it is saved.
    path:    the folder, relative to the project when it is inside it.
    details: (name, value) facts from the folder's config, in display order; only facts the
             config holds (an adapted folder has no accuracy estimate, so none is shown).
    """

    label: str
    sub: str
    path: str
    details: list[tuple[str, str]] = field(default_factory=list)


@dataclass(frozen=True)
class BoardSettings:
    """Board mode (--mqtt): where the board's messages come from.

    log_dir:     folder of the session log (board_log.py); None writes no log.
    check_model: compare the board's model id with the id export_model gives the model folder.
    """

    host: str
    port: int = DEFAULT_PORT
    topic_prefix: str = DEFAULT_PREFIX
    log_dir: Path | None = BOARD_LOG_DIR
    check_model: bool = True


def board_model_id(model_dir: Path) -> str | None:
    """The id the board reports when it runs ``model_dir`` (export_model's id), or None if the folder
    cannot be exported (e.g. an adapted model that uses calibration features); then no check is made."""
    from src.deploy.export_model import ExportError, load_bundle    # heavy: only needed in board mode

    try:
        return load_bundle(model_dir).model_id
    except ExportError as exc:
        log.warning("board model check skipped: %s", exc)
        return None


class RevalidatedStaticFiles(StaticFiles):
    """Static files with ``Cache-Control: no-cache``: the browser checks with the server (ETag) every
    time, so after an update it never mixes a new main.js with an old cached module. Unchanged
    files still come back as a cheap 304."""

    def file_response(self, *args: Any, **kwargs: Any) -> Response:
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


def _display_path(path: Path) -> str:
    """Folder path relative to the project (forward slashes), or absolute if outside it."""
    path = path.resolve()
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def model_details(config: dict[str, Any]) -> list[tuple[str, str]]:
    """Facts about the models for the page, read from model_config.json (missing keys are skipped)."""
    details = [
        ("Presence", "LightGBM" ),
        ("Count", "Random forest"),
    ]
    training = config.get("training", {})
    if "room_a_windows" in training and "clip_windows" in training:      # adapted models
        details.append(("Trained on", f"{training['room_a_windows']} Room A + "
                                      f"{training['clip_windows']} clip windows"))
    baseline_windows = config.get("calibration", {}).get("baseline_windows")
    if baseline_windows is not None:
        details.append(("Baseline", f"{baseline_windows} empty-room windows"))
    return details


def describe_model(model_dir: Path, config: dict[str, Any]) -> ModelInfo:
    """Label and details for the page. Adapted folders (from calibration.save_adapted_model) have a "place"."""
    place = config.get("place")
    created = config.get("created", "unknown date")
    path = _display_path(model_dir)
    details = model_details(config)
    if place:
        return ModelInfo(label=f"Adapted: {place}", sub=f"Calibrated {created} · {path}", path=path,
                         details=details)
    return ModelInfo(label="Room A (base)", sub=f"Trained {created} · {path}", path=path, details=details)


def create_app(model_dir: str | Path = DEFAULT_MODEL_DIR, public_dir: Path = PUBLIC_DIR,
               source: PacketSource | None = None, recipe_dir: Path = RECIPE_DIR,
               places_dir: Path = PLACES_DIR, board: BoardSettings | None = None) -> FastAPI:
    """Build the server for one model folder and (optionally) one packet source or one board.

    Without a source or board the page works but no windows arrive, and calibration cannot start.
    With ``board`` (board mode) the windows come from the board over MQTT; calibration is refused,
    and every board message is written to a session log (BoardSettings.log_dir).
    Adapted models of calibrated places are saved under ``places_dir``. The model is loaded with
    follows_presence=True, so the people count is 0 exactly when presence says empty.
    Raises ValueError if both a source and a board are given, ModelConfigError if the models cannot
    be loaded, FileNotFoundError if the page has not been built (run ``npm run build`` in
    ``dashboard/``), and OSError if the session log cannot be created.
    """
    if source is not None and board is not None:
        raise ValueError("give either a packet source or a board, not both")
    model_dir = Path(model_dir)
    model = OccupancyModel(model_dir, follows_presence=True)   # loads and checks the models before serving
    if not (public_dir / "css" / "app.css").is_file():
        raise FileNotFoundError(f"{public_dir / 'css' / 'app.css'} not found; run `npm run build` in dashboard/")

    hub = Broadcaster()
    calibration = CalibrationManager(recipe_dir, places_dir, publish=hub.publish)
    engine = (Engine(model, source, hub.publish, on_window=calibration.on_window)
              if source is not None else None)
    tracker: HealthTracker | BoardHealthTracker | None = (
        HealthTracker(engine, source.expected_pps) if engine is not None and source is not None else None)

    bridge: BoardBridge | None = None
    board_log: BoardLog | None = None
    if board is not None:
        expected = board_model_id(model_dir) if board.check_model else None
        board_log = BoardLog(board.log_dir) if board.log_dir is not None else None
        try:
            bridge = BoardBridge(board.host, board.port, publish=hub.publish, topic_prefix=board.topic_prefix,
                                 expected_model_id=expected,
                                 on_record=board_log.record if board_log is not None else None)
        except ValueError:                               # bad host / port / prefix: do not leave the log open
            if board_log is not None:
                board_log.close()
            raise
        tracker = BoardHealthTracker(bridge)
    runner: Engine | BoardBridge | None = engine if engine is not None else bridge
    mode = "pc" if engine is not None else "board" if bridge is not None else None
    described = (source.describe() if source is not None
                 else bridge.describe() if bridge is not None else None)

    def stream_ok() -> bool:
        """True if the latest health tick says the live input is arriving."""
        return tracker is not None and tracker.latest is not None and tracker.latest["state"] == "ok"

    async def report_health(tracker: HealthTracker | BoardHealthTracker) -> None:
        """Publish a health message every TICK_S seconds; a lost stream fails the step being recorded."""
        while True:
            await asyncio.sleep(TICK_S)
            hub.publish(tracker.tick())
            calibration.check_stream(stream_ok())

    @contextlib.asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncGenerator[None, None]:
        """Start the engine or board bridge and the health reports with the server; stop them before
        the loop closes."""
        hub.bind(asyncio.get_running_loop())
        reporter = None
        if runner is not None and tracker is not None:
            runner.start()
            reporter = asyncio.create_task(report_health(tracker))
        try:
            yield
        finally:
            if reporter is not None:
                reporter.cancel()
                await asyncio.gather(reporter, return_exceptions=True)
            if runner is not None:
                await asyncio.to_thread(runner.stop)       # joining must not block the loop
            if board_log is not None:
                board_log.close()
            hub.unbind()

    app = FastAPI(title="CSI Presence dashboard", lifespan=lifespan)
    app.state.model = model
    app.state.model_info = describe_model(model_dir, model.config)
    app.state.hub = hub
    app.state.engine = engine
    app.state.board = bridge
    app.state.board_log = board_log
    app.state.calibration = calibration

    @app.get("/api/state")
    def get_state() -> dict[str, Any]:
        """Model in use, live mode and source, the latest window (so a reloaded page is filled at
        once), health, and in board mode the board's device state."""
        return {
            "model": asdict(app.state.model_info),
            "mode": mode,
            "source": described,
            "last": runner.last_message if runner is not None else None,
            "health": tracker.snapshot() if tracker is not None else None,
            "device": bridge.device_snapshot() if bridge is not None else None,
        }

    @app.get("/api/history")
    def get_history(seconds: float = Query(HISTORY_S, gt=0, le=HISTORY_S)) -> dict[str, Any]:
        """Window results of the last ``seconds`` (wall clock), oldest first, plus the presence threshold;
        in board mode also the board's device state per state message (FAULT included)."""
        cutoff_ms = (time.time() - seconds) * 1000
        entries = runner.history.entries() if runner is not None else []
        return {
            "threshold": app.state.model.threshold,              # of the model in use (may be calibrated)
            "entries": [{"ts": e.ts_ms, "count": e.count, "p_occupied": e.p_occupied}
                        for e in entries if e.ts_ms >= cutoff_ms],
            "device": ([e for e in bridge.device_entries() if e["ts"] >= cutoff_ms]
                       if bridge is not None else []),
        }

    def refused_reply(refused: Refused) -> HTTPException:
        """HTTP error for a refused calibration request: detail {"code", "message"} for the page."""
        return HTTPException(REFUSED_STATUS[refused.code],
                             detail={"code": refused.code, "message": refused.message})

    @app.get("/api/calibration")
    def get_calibration() -> dict[str, Any]:
        """Recipe steps and the calibration session in progress (so a reloaded page picks it up)."""
        return {"recipe": calibration.recipe_json(), "session": calibration.session_json()}

    @app.post("/api/calibration/start")
    def start_calibration(body: StartRequest) -> dict[str, Any]:
        """Open a calibration session for a place."""
        try:
            if bridge is not None:
                raise Refused("source", "Board mode: calibration records raw CSI, which the board does not "
                                        "send. Start the dashboard with --serial to calibrate.")
            if source is None:
                raise Refused("source", "No packet source: start the dashboard with --serial or --replay.")
            session = calibration.start(body.place, room_empty=body.room_empty, overwrite=body.overwrite)
        except Refused as refused:
            raise refused_reply(refused) from refused
        return {"session": session}

    @app.post("/api/calibration/step/start")
    def start_step(body: StepRequest) -> dict[str, Any]:
        """Start (or redo) a step now: windows from the current stream time on belong to it."""
        try:
            position = engine.stream_position if engine is not None else None
            return {"session": calibration.start_step(body.name, position, stream_ok())}
        except Refused as refused:
            raise refused_reply(refused) from refused

    @app.post("/api/calibration/step/stop")
    def stop_step() -> dict[str, Any]:
        """Stop the step being recorded and discard it."""
        try:
            return {"session": calibration.stop_step()}
        except Refused as refused:
            raise refused_reply(refused) from refused

    @app.post("/api/calibration/step/skip")
    def skip_step(body: StepRequest) -> dict[str, Any]:
        """Skip a step (not the empty-room step)."""
        try:
            return {"session": calibration.skip_step(body.name)}
        except Refused as refused:
            raise refused_reply(refused) from refused

    @app.post("/api/calibration/cancel")
    def cancel_calibration() -> dict[str, Any]:
        """Discard the session in progress, or close a finished one (refused while training)."""
        try:
            return {"session": None, "cancelled": calibration.cancel()}
        except Refused as refused:
            raise refused_reply(refused) from refused

    def load_candidate(staging: Path, final: Path) -> tuple[OccupancyModel, dict[str, Any]]:
        """Training thread: load a trained model from its staging folder and check the engine can run it.

        Returns the model and how the page will name it once it is moved to ``final``.
        """
        model = OccupancyModel(staging, follows_presence=True)
        Engine.check_model(model)
        return model, asdict(describe_model(final, model.config))

    def put_in_use(model: OccupancyModel, folder: Path) -> dict[str, Any]:
        """Switch the live engine to ``model`` (saved in ``folder``) and tell every page."""
        if engine is not None:
            engine.set_model(model)
        info = describe_model(folder, model.config)
        app.state.model, app.state.model_info = model, info
        hub.publish({"type": "model", "model": asdict(info), "threshold": model.threshold})
        return asdict(info)

    @app.post("/api/calibration/finish")
    def finish_calibration() -> dict[str, Any]:
        """Train and save the adapted model in the background; it is not put in use yet."""
        try:
            return {"session": calibration.finish(load_candidate)}
        except Refused as refused:
            raise refused_reply(refused) from refused

    @app.post("/api/calibration/test/start")
    def start_test() -> dict[str, Any]:
        """Run (or rerun) the scripted held-out test from the current stream time."""
        try:
            position = engine.stream_position if engine is not None else None
            return {"session": calibration.start_test(position, stream_ok())}
        except Refused as refused:
            raise refused_reply(refused) from refused

    @app.post("/api/calibration/test/stop")
    def stop_test() -> dict[str, Any]:
        """Stop the running test (the parts already done stay)."""
        try:
            return {"session": calibration.stop_test()}
        except Refused as refused:
            raise refused_reply(refused) from refused

    @app.get("/api/calibration/comparison")
    def get_comparison() -> dict[str, Any]:
        """The model in use vs the trained model on the test parts recorded so far (compare.py)."""
        try:
            candidate, candidate_info, recorded = calibration.test_material()
        except Refused as refused:
            raise refused_reply(refused) from refused
        current = app.state.model                                # one read: the model in use right now
        contenders = [Contender("current", app.state.model_info.label, current),
                      Contender("new", candidate_info.get("label", "New model"), candidate)]
        return {"comparison": compare_models(contenders, recorded)}

    @app.post("/api/calibration/use")
    def use_trained_model() -> dict[str, Any]:
        """Put the trained model in use (saved under models/places/<place>)."""
        try:
            return {"session": calibration.use_candidate(put_in_use)}
        except Refused as refused:
            raise refused_reply(refused) from refused

    @app.post("/api/calibration/keep")
    def keep_current_model() -> dict[str, Any]:
        """Keep the model in use and delete the trained one."""
        try:
            return {"session": calibration.keep_current()}
        except Refused as refused:
            raise refused_reply(refused) from refused

    @app.websocket("/ws")
    async def live(websocket: WebSocket) -> None:
        """Push every engine message to this client until it disconnects."""
        await websocket.accept()
        queue = hub.subscribe()

        async def pump() -> None:
            while True:
                await websocket.send_json(await queue.get())

        sender = asyncio.create_task(pump())
        try:
            while True:                                  # the page sends nothing; this notices the disconnect
                await websocket.receive_text()
        except WebSocketDisconnect:
            pass
        finally:
            sender.cancel()
            await asyncio.gather(sender, return_exceptions=True)   # collect its end (cancelled or send error)
            hub.unsubscribe(queue)

    # Mounted last so /api/... and /ws take priority; html=True serves index.html at "/".
    app.mount("/", RevalidatedStaticFiles(directory=public_dir, html=True), name="page")
    return app
