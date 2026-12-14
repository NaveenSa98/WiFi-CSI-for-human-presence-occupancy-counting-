"""Start the dashboard, then open the URL it prints.

    python -m src.dashboard --serial COM4                       live, from the ESP32 receiver
    python -m src.dashboard --replay FILE [FILE ...] [--loop]   recorded files, paced in real time
    python -m src.dashboard                                     page only, no windows

Other options: --model DIR (default models/roomA), --speed X (replay), --baud N, --host, --port.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import uvicorn

from src.dashboard.app import DEFAULT_MODEL_DIR, create_app
from src.dashboard.sources import DEFAULT_BAUD, PacketSource, ReplaySource, SerialSource


def build_source(args: argparse.Namespace) -> PacketSource | None:
    """The packet source chosen on the command line (None if neither --serial nor --replay)."""
    if args.serial:
        return SerialSource(args.serial, baud=args.baud)
    if args.replay:
        return ReplaySource(args.replay, speed=args.speed, loop=args.loop)
    return None


def main(argv: list[str] | None = None) -> None:
    """Parse the options, build the app and serve it until Ctrl+C."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_DIR,
                        help="model folder (default: models/roomA; adapted places are in models/places/<name>)")
    where = parser.add_mutually_exclusive_group()
    where.add_argument("--serial", metavar="PORT", help="read the ESP32 receiver on this port, e.g. COM4")
    where.add_argument("--replay", nargs="+", type=Path, metavar="FILE", help="replay recorded CSV files")
    parser.add_argument("--baud", type=int, default=DEFAULT_BAUD, help=f"serial baud rate (default: {DEFAULT_BAUD})")
    parser.add_argument("--speed", type=float, default=1.0, help="replay speed, 1 = real time (default: 1)")
    parser.add_argument("--loop", action="store_true", help="replay: start again after the last file")
    parser.add_argument("--host", default="127.0.0.1", help="address to listen on (default: this PC only)")
    parser.add_argument("--port", type=int, default=8000, help="HTTP port (default: 8000)")
    args = parser.parse_args(argv)
    if args.speed <= 0:
        parser.error("--speed must be > 0")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        source = build_source(args)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    app = create_app(args.model, source=source)
    print(f"dashboard: http://{args.host}:{args.port}  (model: {app.state.model_info.label}; "
          f"source: {source.describe() if source else 'none'})")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
