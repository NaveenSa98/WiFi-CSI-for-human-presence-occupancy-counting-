"""Streaming preprocessing: CSI packets in, 5 s windows of 20 Hz amplitude out."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi

from src.collect.common import TIMESTAMP_WRAP
from src.realtime.parse import N_SUBCARRIERS, CsiPacket


BREAK_MS = 50.0                    # a larger gap between packets starts a new segment
SPIKE_HALF = 3                     # median window of 7 packets (+-3)
SPIKE_LOOKAHEAD = 2 * SPIKE_HALF   # packet i is final once packet i+6 has arrived
N_SIGMA = np.float32(6)
MAD_SCALE = np.float32(1.4826)
MIN_SIGMA_FRACTION = np.float32(0.1)
FS_GRID = 100.0                    # interpolation grid (Hz)
FS_OUT = 20.0                      # output rate (Hz)
GRID_STEP = 1 / FS_GRID
DECIMATE = int(FS_GRID / FS_OUT)   # keep every 5th grid sample
MIN_GRID_SAMPLES = 40              # the notebook drops shorter segments
LOWPASS_SOS = butter(4, 5.0, btype="low", fs=FS_GRID, output="sos")
WINDOW_SAMPLES = 100               # 5 s at 20 Hz
STEP_SAMPLES = 50                  # 2.5 s
WARMUP_S = 5.0                     # samples before this time are not used in windows

@dataclass(frozen=True)
class Window:
    """One 5 s window of 20 Hz amplitude, before normalisation.

    segment: index of the gap-free segment (0, 1, ...) the window lies in.
    start_s: time of the first sample, seconds since the first packet of the stream.
    end_s:   time of the last sample.
    samples: (100, 52) float32.
    """

    segment: int
    start_s: float
    end_s: float
    samples: np.ndarray


class _SpikeFilter:
    """Cell 15 ``remove_packet_spikes``, one packet at a time, for one segment.

    scipy's ``median_filter(mode="nearest")`` repeats the edge packet at both ends of the segment;
    here that is done by clamping packet indices into [0, last]. All arithmetic is float32, as in
    the notebook.
    """

    def __init__(self) -> None:
        self._times: list[float] = []
        self._amps: list[np.ndarray] = []
        self._means: list[np.float32] = []
        self._first = 0      # segment index of self._amps[0] (older packets are dropped)
        self._received = 0
        self._next = 0       # segment index of the next packet to output

    def push(self, t: float, amp: np.ndarray) -> list[tuple[float, np.ndarray]]:
        """Add one packet; return the packets that are now final (usually one)."""
        self._times.append(t)
        self._amps.append(amp)
        self._means.append(amp.mean())
        self._received += 1
        out = []
        while self._next + SPIKE_LOOKAHEAD < self._received:
            out.append(self._emit(last=None))
        self._drop_old()
        return out

    def flush(self) -> list[tuple[float, np.ndarray]]:
        """Segment ended: output the remaining packets, repeating the last one as padding."""
        last = self._received - 1
        return [self._emit(last=last) for _ in range(self._next, self._received)]

    def _emit(self, last: int | None) -> tuple[float, np.ndarray]:
        i = self._next
        upper = self._received - 1 if last is None else last

        def idx(j: int) -> int:      # clamped segment index -> position in the buffers
            return min(max(j, 0), upper) - self._first

        def window_median(j: int) -> np.float32:     # median of the packet means around j
            return sorted(self._means[idx(k)] for k in range(j - SPIKE_HALF, j + SPIKE_HALF + 1))[SPIKE_HALF]

        def deviation(j: int) -> np.float32:
            c = min(max(j, 0), upper)
            return np.abs(self._means[c - self._first] - window_median(c))

        med = window_median(i)
        devs = [deviation(j) for j in range(i - SPIKE_HALF, i + SPIKE_HALF + 1)]
        sigma = MAD_SCALE * sorted(devs)[SPIKE_HALF]
        is_spike = devs[SPIKE_HALF] > N_SIGMA * max(sigma, MIN_SIGMA_FRACTION * med)

        amp = self._amps[idx(i)]
        if is_spike:
            around = np.stack([self._amps[idx(k)] for k in range(i - SPIKE_HALF, i + SPIKE_HALF + 1)])
            amp = np.median(around, axis=0)
        self._next += 1
        return self._times[idx(i)], amp

    def _drop_old(self) -> None:
        keep_from = max(0, self._next - SPIKE_LOOKAHEAD)     # oldest packet still needed
        n_drop = keep_from - self._first
        if n_drop > 0:
            del self._times[:n_drop], self._amps[:n_drop], self._means[:n_drop]
            self._first = keep_from


class _Resampler:
    """Cell 20 linear interpolation onto a 100 Hz grid, for one segment.

    Grid points are generated as ``np.arange`` does: start + k * delta, where start is the first
    packet time rounded up to 0.05 s and delta = (start + 0.01) - start. Values follow the
    ``np.interp`` formula in float64. A grid point is output as soon as the packet after it has
    arrived; ``close`` adds the final points that ``np.arange`` would produce.
    """

    def __init__(self) -> None:
        self._start: float | None = None
        self._delta = 0.0
        self._k = 0                                      # next grid index
        self._prev_t = 0.0
        self._prev_y: np.ndarray | None = None

    def _grid(self, k: int) -> float:
        return self._start + k * self._delta

    def push(self, t: float, amp: np.ndarray) -> list[np.ndarray]:
        """Add one (cleaned) packet; return the 100 Hz samples that are now known."""
        y = amp.astype(np.float64)
        out = []
        if self._start is None:
            self._start = np.ceil(t * FS_OUT) / FS_OUT
            self._delta = (self._start + GRID_STEP) - self._start
            while self._grid(self._k) < t:               # only if rounding put start below t
                out.append(y)
                self._k += 1
        else:
            while (g := self._grid(self._k)) < t:
                if g == self._prev_t:
                    out.append(self._prev_y)
                else:
                    slope = (y - self._prev_y) / (t - self._prev_t)
                    out.append(slope * (g - self._prev_t) + self._prev_y)
                self._k += 1
        self._prev_t, self._prev_y = t, y
        return out

    def close(self) -> list[np.ndarray]:
        """Segment ended: the grid stops before the last packet time (np.arange end is exclusive)."""
        if self._start is None:
            return []
        n_grid = max(0, int(np.ceil((self._prev_t - self._start) / GRID_STEP)))
        out = [self._prev_y] * max(0, n_grid - self._k)  # np.interp returns the last value there
        self._k = max(self._k, n_grid)
        return out

    @property
    def n_grid(self) -> int:
        return self._k

    def grid_time(self, k: int) -> float:
        return self._grid(k)


class _Segment:
    """All per-segment stages: spike filter -> 100 Hz -> low-pass -> 20 Hz -> windows."""

    def __init__(self, index: int, warmup_s: float) -> None:
        self.index = index
        self._warmup_s = warmup_s
        self._spikes = _SpikeFilter()
        self._resampler = _Resampler()
        self._zi: np.ndarray | None = None               # low-pass state, (sections, 2, 52)
        self._k = 0                                      # grid samples low-passed so far
        self._buffer: deque[tuple[float, np.ndarray]] = deque(maxlen=WINDOW_SAMPLES)
        self._kept = 0                                   # 20 Hz samples after the warm-up
        self.last_sample_s: float | None = None          # last 20 Hz sample time

    def push(self, t: float, amp: np.ndarray) -> list[Window]:
        grid = [x for tc, ac in self._spikes.push(t, amp) for x in self._resampler.push(tc, ac)]
        return self._filter(grid)

    def close(self) -> list[Window]:
        grid = [x for tc, ac in self._spikes.flush() for x in self._resampler.push(tc, ac)]
        grid += self._resampler.close()
        return self._filter(grid)

    @property
    def n_grid(self) -> int:
        return self._resampler.n_grid

    def _filter(self, grid: list[np.ndarray]) -> list[Window]:
        if not grid:
            return []
        x = np.stack(grid)                               # (n, 52) float64
        if self._zi is None:                             # start at the first sample's level
            self._zi = sosfilt_zi(LOWPASS_SOS)[:, :, None] * x[0]
        y, self._zi = sosfilt(LOWPASS_SOS, x, axis=0, zi=self._zi)
        windows = []
        for row in y:
            k = self._k
            self._k += 1
            if k % DECIMATE == 0:
                windows += self._add_sample(self._resampler.grid_time(k), row.astype(np.float32))
        return windows

    def _add_sample(self, t: float, sample: np.ndarray) -> list[Window]:
        self.last_sample_s = t
        if t < self._warmup_s:
            return []
        self._buffer.append((t, sample))
        self._kept += 1
        if self._kept < WINDOW_SAMPLES or (self._kept - WINDOW_SAMPLES) % STEP_SAMPLES:
            return []
        return [Window(segment=self.index, start_s=self._buffer[0][0], end_s=t,
                       samples=np.stack([s for _, s in self._buffer]))]


class CsiStream:
    """Turn a stream of CSI packets (in arrival order) into 5 s windows.

    Usage::

        stream = CsiStream()
        for packet in packets:
            for window in stream.push(packet):
                ...
        for window in stream.flush():                    # end of a recording
            ...

    Time is seconds since the first packet, accumulated from time-stamp differences modulo 2**32
    with Kahan summation and rounded to 0.1 ms; this reproduces the notebook's ``time_s`` exactly
    (pandas' ``cumsum`` sums the same way).
    """

    def __init__(self, warmup_s: float = WARMUP_S) -> None:
        if warmup_s < 0:
            raise ValueError("warmup_s must be >= 0")
        self._warmup_s = warmup_s
        self._last_sample_s: float | None = None
        self._reset()

    def _reset(self) -> None:
        self._last_ts: int | None = None
        self._sum_ms = 0.0
        self._carry_ms = 0.0                             # Kahan compensation
        self._segment: _Segment | None = None
        self._n_segments = 0

    @property
    def last_sample_s(self) -> float | None:
        """Time of the last 20 Hz sample from a segment the notebook keeps (>= 40 grid samples).

        After ``flush`` this is the notebook's recording end, used for its last-5-s trim.
        """
        return self._last_sample_s

    @property
    def time_s(self) -> float | None:
        """Stream time of the latest packet (the clock of Window.start_s / end_s); None before the first one."""
        if self._last_ts is None:
            return None
        return float(np.round(self._sum_ms / 1000, 4))

    def push(self, packet: CsiPacket) -> list[Window]:
        """Add one packet; return the windows completed by it (usually none, sometimes one)."""
        if packet.amplitude.shape != (N_SUBCARRIERS,):
            raise ValueError(f"expected {N_SUBCARRIERS} amplitudes, got {packet.amplitude.shape}")
        windows: list[Window] = []
        if self._last_ts is None:                        # first packet of a stream
            new_segment = True
            self._last_sample_s = None
        else:
            gap_ms = ((packet.timestamp_us - self._last_ts) % TIMESTAMP_WRAP) / 1000
            self._add_ms(gap_ms)
            new_segment = gap_ms > BREAK_MS
        self._last_ts = packet.timestamp_us

        if new_segment:
            windows += self._close_segment()
            self._segment = _Segment(self._n_segments, self._warmup_s)
            self._n_segments += 1
        t = float(np.round(self._sum_ms / 1000, 4))
        return windows + self._segment.push(t, packet.amplitude.astype(np.float32, copy=False))

    def flush(self) -> list[Window]:
        """End of the stream: finish the open segment and reset, ready for a new stream."""
        windows = self._close_segment()
        self._reset()
        return windows

    def _add_ms(self, value: float) -> None:
        y = value - self._carry_ms
        total = self._sum_ms + y
        self._carry_ms = (total - self._sum_ms) - y
        self._sum_ms = total

    def _close_segment(self) -> list[Window]:
        if self._segment is None:
            return []
        windows = self._segment.close()
        if self._segment.n_grid >= MIN_GRID_SAMPLES and self._segment.last_sample_s is not None:
            self._last_sample_s = self._segment.last_sample_s
        self._segment = None
        return windows