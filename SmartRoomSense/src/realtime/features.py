"""Window features: one 5 s window of 20 Hz amplitude -> the features used by the models."""

from __future__ import annotations

import numpy as np

from src.realtime.parse import N_SUBCARRIERS
from src.realtime.stream import FS_OUT as RATE_HZ
from src.realtime.stream import WINDOW_SAMPLES

FEATURE_NAMES: tuple[str, ...] = (
    "f_std_mean",
    "f_mad_mean",
    "f_absdiff_50ms_mean",
    "f_absdiff_50ms_max",
    "f_absdiff_500ms_mean",
    "f_rmsdiff_500ms_mean",
    "f_power_0to0p5Hz",
    "f_power_0p5to1Hz",
    "f_power_1to3Hz",
    "f_slow_to_fast",
    "f_spectral_entropy",
    "f_corr_mean",
    "f_active_share",
)

_FREQS = np.fft.rfftfreq(WINDOW_SAMPLES, d=1 / RATE_HZ)
_HANN = np.hanning(WINDOW_SAMPLES)
_BANDS = {
    "f_power_0to0p5Hz": (0.0, 0.5),
    "f_power_0p5to1Hz": (0.5, 1.0),
    "f_power_1to3Hz": (1.0, 3.0),
    "f_power_3to5Hz": (3.0, 5.0),          # only used inside f_slow_to_fast
}

_BAND_MASKS = {name: (_FREQS > 0) & (_FREQS >= lo) & (_FREQS < hi) for name, (lo, hi) in _BANDS.items()}
_EPS_RATIO = 1e-12                          # cell 27
_EPS_STD = 1e-9                             # cell 28
_OFF_DIAGONAL = ~np.eye(N_SUBCARRIERS, dtype=bool)
_ACTIVE_STD = 0.20
_USABLE = (_FREQS > 0) & (_FREQS <= 5.0)


def normalise(samples: np.ndarray) -> np.ndarray:
    """Version A: divide the whole window by its median, so the room's signal level drops out.

    Raises ValueError for a wrong shape, or a median that is not positive (no usable signal).
    """
    if samples.shape != (WINDOW_SAMPLES, N_SUBCARRIERS):
        raise ValueError(f"expected window shape {(WINDOW_SAMPLES, N_SUBCARRIERS)}, got {samples.shape}")
    x = samples.astype(np.float32, copy=False)
    level = np.median(x)
    if not np.isfinite(level) or level <= 0:
        raise ValueError(f"window median must be positive, got {level}")
    return (x / level).astype(np.float32)


def _mean_change(x: np.ndarray, lag: int, squared: bool) -> np.ndarray:
    """Cell 26: per-subcarrier mean |change| (or RMS change) between samples `lag` apart."""
    change = x[:, lag:, :] - x[:, :-lag, :]
    if squared:
        return np.sqrt((change ** 2).mean(axis=1))
    return np.abs(change).mean(axis=1)


def _corr_mean(window: np.ndarray) -> float:
    """Cell 28: mean correlation between all pairs of different subcarriers."""
    centred = window - window.mean(axis=0)
    standardised = centred / (centred.std(axis=0) + _EPS_STD)
    corr = standardised.T @ standardised / window.shape[0]
    return float(corr[_OFF_DIAGONAL].mean())


def window_features(samples: np.ndarray) -> dict[str, float]:
    """(100, 52) raw 20 Hz window (``stream.Window.samples``) -> {feature name: value}.

    The window is normalised here (version A). The arithmetic is the notebook's batch code applied
    to a batch of one window, so values match the notebook (float32 features exactly).
    """
    window = normalise(samples)
    x = window[None]                                         # (1, 100, 52), as in the notebook

    # cell 25: spread of each subcarrier over time
    std = x.std(axis=1)
    mad = np.median(np.abs(x - np.median(x, axis=1, keepdims=True)), axis=1)

    # cell 26: lag 1 sample = 50 ms, lag 10 samples = 500 ms
    absdiff_50 = _mean_change(x, 1, squared=False)
    absdiff_500 = _mean_change(x, 10, squared=False)
    rmsdiff_500 = _mean_change(x, 10, squared=True)

    # cell 27: Hann-windowed power spectrum, averaged over subcarriers
    centred = x - x.mean(axis=1, keepdims=True)
    power = (np.abs(np.fft.rfft(centred * _HANN[None, :, None], axis=1)) ** 2).mean(axis=2)
    band = {name: power[:, mask].sum(axis=1) for name, mask in _BAND_MASKS.items()}
    slow_to_fast = (band["f_power_0to0p5Hz"] + band["f_power_0p5to1Hz"]) / (band["f_power_3to5Hz"] + _EPS_RATIO)

    used = power[:, _USABLE]                                 # 0 = one sharp peak, 1 = flat spectrum
    share = used / (used.sum(axis=1, keepdims=True) + _EPS_RATIO)
    entropy = -(share * np.log2(share + _EPS_RATIO)).sum(axis=1) / np.log2(used.shape[1])

    values = {
        "f_std_mean": std.mean(axis=1),
        "f_mad_mean": mad.mean(axis=1),
        "f_absdiff_50ms_mean": absdiff_50.mean(axis=1),
        "f_absdiff_500ms_mean": absdiff_500.mean(axis=1),
        "f_rmsdiff_500ms_mean": rmsdiff_500.mean(axis=1),
        "f_power_0to0p5Hz": band["f_power_0to0p5Hz"],
        "f_power_0p5to1Hz": band["f_power_0p5to1Hz"],
        "f_power_1to3Hz": band["f_power_1to3Hz"],
        "f_slow_to_fast": slow_to_fast,
        "f_spectral_entropy": entropy,
        "f_active_share": (std > _ACTIVE_STD).mean(axis=1),
        "f_absdiff_50ms_max": absdiff_50.max(axis=1),
    }
    features = {name: float(v[0]) for name, v in values.items()}
    features["f_corr_mean"] = _corr_mean(window)
    return {name: features[name] for name in FEATURE_NAMES}