"""Where the live engine gets CSI packets from: the ESP32 on a serial port, or recorded files (replay).

A source yields ``CsiPacket`` objects in arrival order, and ``STREAM_BREAK`` (None) where the packets
before and after do not belong to one continuous stream (end of a replayed file, serial port lost).
The engine then finishes the current stream and starts a new one, with a fresh warm-up.
"""

from __future__ import annotations

import csv
import logging
import queue
import threading
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Protocol

import serial

from src.collect.common import FIRMWARE_COLUMNS
from src.collect.logger import Reader, open_port
from src.realtime.parse import CsiPacket, packet_from_serial_line, read_recording
from src.realtime.replay import Pacer

log = logging.getLogger(__name__)

STREAM_BREAK = None              # yielded between packets that are not one continuous stream
DEFAULT_BAUD = 921600            # as the firmware and src.collect.logger
RECONNECT_S = 2.0                # wait between attempts to (re)open the serial port
POLL_S = 0.2                     # how often a waiting source checks for stop / reader errors
NOMINAL_PPS = 100.0              # receiver packet rate (median of the 70 recordings: 100.1 packets/s)


class PacketSource(Protocol):
    """Anything the engine can read packets from."""

    def describe(self) -> str:
        """Short text for the page, e.g. "serial COM4"."""
        ...

    @property
    def expected_pps(self) -> float | None:
        """Packets per second (wall clock) when all is well; None if there is no fixed rate."""
        ...

    def packets(self, stop: threading.Event) -> Iterator[CsiPacket | None]:
        """Yield packets (and STREAM_BREAK) until the source ends or ``stop`` is set."""
        ...


def _check_recording(path: Path) -> None:
    """Fail at start-up (not later in the engine thread) if a file is not a CSI recording.

    Checks the header columns and that there is at least one row; the rows themselves are
    checked by ``read_recording`` while replaying.
    """
    with path.open(newline="") as f:
        reader = csv.reader(f)
        header = next(reader, [])
        missing = sorted(set(FIRMWARE_COLUMNS) - set(header))
        if missing:
            raise ValueError(f"{path.name} is not a CSI recording (missing columns {missing})")
        if next(reader, None) is None:
            raise ValueError(f"{path.name} has no packets")


class ReplaySource:
    """Recorded CSV files played back as if they were arriving live.

    speed: 1.0 = real time, 2.0 = twice as fast, None = as fast as possible.
    loop:  start again from the first file after the last one (for demos).
    """

    def __init__(self, files: Sequence[str | Path], speed: float | None = 1.0, loop: bool = False) -> None:
        self.files = [Path(f) for f in files]
        if not self.files:
            raise ValueError("ReplaySource needs at least one file")
        missing = [str(f) for f in self.files if not f.is_file()]
        if missing:
            raise FileNotFoundError(f"replay files not found: {missing}")
        if speed is not None and speed <= 0:
            raise ValueError("speed must be > 0 (or None for as fast as possible)")
        for path in self.files:
            _check_recording(path)
        self.speed = speed
        self.loop = loop

    def describe(self) -> str:
        """e.g. "replay roomA_d2_s1_S1.csv (+2 files), 1x, looping"."""
        text = f"replay {self.files[0].name}"
        if len(self.files) > 1:
            text += f" (+{len(self.files) - 1} files)"
        text += ", max speed" if self.speed is None else f", {self.speed:g}x"
        return text + (", looping" if self.loop else "")

    @property
    def expected_pps(self) -> float | None:
        """The receiver rate times the replay speed (None when replaying as fast as possible)."""
        return None if self.speed is None else NOMINAL_PPS * self.speed

    def packets(self, stop: threading.Event) -> Iterator[CsiPacket | None]:
        """Each file is its own stream: a STREAM_BREAK follows every file."""
        while not stop.is_set():
            for path in self.files:
                pacer = Pacer(self.speed, sleep=stop.wait) if self.speed is not None else None
                for packet in read_recording(path):
                    if pacer is not None:
                        pacer.wait(packet.timestamp_us)
                    if stop.is_set():
                        return
                    yield packet
                yield STREAM_BREAK
            if not self.loop:
                return


class SerialSource:
    """The ESP32 receiver on a serial port (lines as printed by the firmware).

    The port is read by ``src.collect.logger.Reader`` in its own thread, so slow model work in the
    engine cannot overflow the port's buffer. If the port cannot be opened or is lost (cable pulled),
    a STREAM_BREAK is yielded and the port is opened again every RECONNECT_S seconds.
    """

    def __init__(self, port: str, baud: int = DEFAULT_BAUD) -> None:
        if not port:
            raise ValueError("a serial port name is needed, e.g. COM4")
        self.port = port
        self.baud = baud

    def describe(self) -> str:
        """e.g. "serial COM4"."""
        return f"serial {self.port}"

    @property
    def expected_pps(self) -> float:
        """The receiver's normal rate."""
        return NOMINAL_PPS

    def packets(self, stop: threading.Event) -> Iterator[CsiPacket | None]:
        """Yield packets while the port works; reconnect after errors until ``stop`` is set."""
        while not stop.is_set():
            try:
                ser = open_port(self.port, self.baud)
            except (serial.SerialException, OSError) as exc:
                log.warning("cannot open %s: %s (retrying in %.0f s)", self.port, exc, RECONNECT_S)
                stop.wait(RECONNECT_S)
                continue
            log.info("reading CSI from %s at %d baud", self.port, self.baud)
            reader = Reader(ser)
            reader.start()
            try:
                yield from self._lines_to_packets(reader, stop)
            finally:
                reader.stop_flag.set()
                reader.join(timeout=1.0)
                ser.close()
            if not stop.is_set():
                log.warning("lost %s: %s (reconnecting in %.0f s)", self.port, reader.error, RECONNECT_S)
                yield STREAM_BREAK
                stop.wait(RECONNECT_S)

    @staticmethod
    def _lines_to_packets(reader: Reader, stop: threading.Event) -> Iterator[CsiPacket]:
        """Packets from the reader's line queue until stop, or until the reader thread fails."""
        while not stop.is_set():
            try:
                _, line = reader.lines.get(timeout=POLL_S)
            except queue.Empty:
                if reader.error is not None or not reader.is_alive():
                    return
                continue
            packet = packet_from_serial_line(line)      # None for boot logs and damaged lines
            if packet is not None:
                yield packet
