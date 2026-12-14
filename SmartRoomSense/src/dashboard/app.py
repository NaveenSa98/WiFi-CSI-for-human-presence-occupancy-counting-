"""Dashboard server: serves ``dashboard/public``, the JSON API and the live WebSocket.

Endpoints so far:
    GET /api/state  -> {"model": {"label", "sub", "path"}, "source": str | None, "last": window | None}
    WS  /ws         -> one JSON message per window (see engine.py for the format)
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles

from src.dashboard.engine import Engine
from src.dashboard.hub import Broadcaster
from src.dashboard.sources import PacketSource
from src.realtime.predict import OccupancyModel

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PUBLIC_DIR = PROJECT_ROOT / "dashboard" / "public"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "roomA"


@dataclass(frozen=True)
class ModelInfo:
    """How the page names a model folder.

    label: "Room A (base)" for the base models, "Adapted: <place>" for a calibrated place.
    sub:   when it was made and where it is saved.
    path:  the folder, relative to the project when it is inside it.
    """

    label: str
    sub: str
    path: str


def _display_path(path: Path) -> str:
    """Folder path relative to the project (forward slashes), or absolute if outside it."""
    path = path.resolve()
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def describe_model(model_dir: Path, config: dict[str, Any]) -> ModelInfo:
    """Label for the page. Adapted folders (from calibration.save_adapted_model) have a "place"."""
    place = config.get("place")
    created = config.get("created", "unknown date")
    path = _display_path(model_dir)
    if place:
        return ModelInfo(label=f"Adapted: {place}", sub=f"Calibrated {created} · {path}", path=path)
    return ModelInfo(label="Room A (base)", sub=f"Trained {created} · {path}", path=path)


def create_app(model_dir: str | Path = DEFAULT_MODEL_DIR, public_dir: Path = PUBLIC_DIR,
               source: PacketSource | None = None) -> FastAPI:
    """Build the server for one model folder and (optionally) one packet source.

    Without a source the page works but no windows arrive. The model is loaded with
    follows_presence=True, so the people count is 0 exactly when presence says empty.
    Raises ModelConfigError if the models cannot be loaded, and FileNotFoundError if the page
    has not been built (run ``npm run build`` in ``dashboard/``).
    """
    model_dir = Path(model_dir)
    model = OccupancyModel(model_dir, follows_presence=True)   # loads and checks the models before serving
    if not (public_dir / "css" / "app.css").is_file():
        raise FileNotFoundError(f"{public_dir / 'css' / 'app.css'} not found; run `npm run build` in dashboard/")

    hub = Broadcaster()
    engine = Engine(model, source, hub.publish) if source is not None else None

    @contextlib.asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        """Start the engine with the server; stop it before the loop closes."""
        hub.bind(asyncio.get_running_loop())
        if engine is not None:
            engine.start()
        try:
            yield
        finally:
            if engine is not None:
                await asyncio.to_thread(engine.stop)     # joining must not block the loop
            hub.unbind()

    app = FastAPI(title="CSI Presence dashboard", lifespan=lifespan)
    app.state.model = model
    app.state.model_info = describe_model(model_dir, model.config)
    app.state.hub = hub
    app.state.engine = engine

    @app.get("/api/state")
    def get_state() -> dict[str, Any]:
        """Model in use, packet source, and the latest window (so a reloaded page is filled at once)."""
        return {
            "model": asdict(app.state.model_info),
            "source": source.describe() if source is not None else None,
            "last": engine.last_message if engine is not None else None,
        }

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
    app.mount("/", StaticFiles(directory=public_dir, html=True), name="page")
    return app
