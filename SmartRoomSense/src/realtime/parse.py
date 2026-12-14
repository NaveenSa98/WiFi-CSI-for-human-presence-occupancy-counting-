"""Parse ESP32 CSI rows into packets: firmware time stamp + 52 subcarrier amplitude values."""

from __future__ import annotations

import csv
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.collect.common import EXPECTED_LEN, FIRMWARE_COLUMNS, KEPT_POSITIONS, parse_csi_line

N_SUBCARRIERS = len(KEPT_POSITIONS)
_KEPT = np.asarray(KEPT_POSITIONS)
_TIMESTAMP_INDEX = FIRMWARE_COLUMNS.index("local_timestamp")
_DATA_INDEX = FIRMWARE_COLUMNS.index("data")


class PacketError(ValueError):
    """A row that cannot be turned into a CSI packet."""


@dataclass(frozen=True)
class CsiPacket:
    """One received CSI packet.

    timestamp_us: firmware ``local_timestamp``, a 32-bit microsecond counter that wraps
                  (it can appear negative in the logs; differences are taken modulo 2**32).
    amplitude:    (52,) float32 amplitude of the kept subcarriers.
    """

    timestamp_us: int
    amplitude: np.ndarray


def amplitude_from_values(values: Sequence[int] | np.ndarray) -> np.ndarray:
    """128 raw CSI integers -> (52,) float32 amplitudes of the kept subcarriers."""
    raw = np.asarray(values)
    if raw.shape != (EXPECTED_LEN,):
        raise PacketError(f"expected {EXPECTED_LEN} CSI values, got shape {raw.shape}")
    csi = np.empty(N_SUBCARRIERS, dtype=np.complex64)
    csi.real = raw[1::2][_KEPT]                          # pairs are (imag, real)
    csi.imag = raw[0::2][_KEPT]
    return np.abs(csi)


def packet_from_fields(fields: Sequence[str]) -> CsiPacket:
    """The 25 firmware fields of one row (without pc_time) -> CsiPacket.

    Raises PacketError when the time stamp or the CSI values cannot be read.
    """
    if len(fields) != len(FIRMWARE_COLUMNS):
        raise PacketError(f"expected {len(FIRMWARE_COLUMNS)} fields, got {len(fields)}")
    try:
        timestamp_us = int(fields[_TIMESTAMP_INDEX])
        values = np.array(fields[_DATA_INDEX].strip().strip("[]").split(","), dtype=np.int64)
    except ValueError as exc:
        raise PacketError(f"unreadable time stamp or CSI values: {exc}") from exc
    return CsiPacket(timestamp_us=timestamp_us, amplitude=amplitude_from_values(values))


def packet_from_serial_line(line: str) -> CsiPacket | None:
    """One line from the serial port -> CsiPacket, or None for log text and damaged lines."""
    status, fields = parse_csi_line(line.strip())
    if status != "ok":
        return None
    try:
        return packet_from_fields(fields)
    except PacketError:
        return None


def read_recording(path: str | Path) -> Iterator[CsiPacket]:
    """Yield the packets of one recorded CSV file (pc_time + 25 firmware columns), in file order.

    Recorded files were already checked when they were logged, so a broken row is an error
    here (PacketError with its row number) rather than something to skip silently.
    """
    path = Path(path)
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        missing = set(FIRMWARE_COLUMNS) - set(reader.fieldnames or [])
        if missing:
            raise PacketError(f"{path.name}: missing columns {sorted(missing)}")
        for row_number, row in enumerate(reader, start=2):    # row 1 is the header
            try:
                yield packet_from_fields([row[c] for c in FIRMWARE_COLUMNS])
            except PacketError as exc:
                raise PacketError(f"{path.name}, row {row_number}: {exc}") from exc


