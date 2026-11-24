"""Small, interpretable EEG features for a course baseline."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.signal import welch

BANDS_HZ = {
    "delta": (0.5, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta": (13, 30),
    "gamma": (30, 45),
}


def eeg_channels(frame: pd.DataFrame) -> list[str]:
    """Keep EEG electrodes; exclude the EKG channel and non-signal columns."""
    excluded = {"EKG", "ECG", "TIME"}
    channels = sorted(
        name for name in frame.select_dtypes(include="number").columns
        if name.upper() not in excluded
    )
    if not channels:
        raise ValueError("No numeric EEG channels found in parquet file")
    return channels


def _band_features(signal: np.ndarray, sample_rate: int, prefix: str) -> dict[str, float]:
    frequencies, density = welch(signal, fs=sample_rate, nperseg=min(1024, len(signal)))
    result = {}
    for band, (low, high) in BANDS_HZ.items():
        selected = (frequencies >= low) & (frequencies < high)
        power = trapezoid(density[selected], frequencies[selected]) if selected.sum() >= 2 else 0.0
        result[f"{prefix}_{band}_logpower"] = float(np.log1p(max(power, 0.0)))
    return result


def extract_segment_features(
    eeg: pd.DataFrame,
    offset_seconds: float,
    *,
    channels: list[str] | None = None,
    sample_rate: int = 200,
    duration_seconds: int = 50,
) -> dict[str, float]:
    """Read a 50-second offset window and summarize full/center spectral power."""
    if not np.isfinite(offset_seconds) or offset_seconds < 0:
        raise ValueError("EEG offset must be finite and non-negative")
    if sample_rate <= 0 or duration_seconds <= 0:
        raise ValueError("Sample rate and duration must be positive")
    channels = eeg_channels(eeg) if channels is None else channels
    missing = set(channels).difference(eeg.columns)
    if missing:
        raise ValueError(f"Missing EEG channels: {sorted(missing)}")
    start = round(offset_seconds * sample_rate)
    length = sample_rate * duration_seconds
    window = eeg.iloc[start : start + length]
    if len(window) != length:
        raise ValueError(f"EEG window has {len(window)} samples, expected {length}")
    center = slice(int(length * 0.4), int(length * 0.6))
    features: dict[str, float] = {}
    for channel in channels:
        raw = pd.to_numeric(window[channel], errors="coerce").to_numpy(dtype=np.float64)
        finite = np.isfinite(raw)
        fill = float(np.median(raw[finite])) if finite.any() else 0.0
        clean = np.where(finite, raw, fill)
        features[f"{channel}_missing_fraction"] = float(1 - finite.mean())
        features[f"{channel}_log_std"] = float(np.log1p(np.std(clean)))
        features.update(_band_features(clean, sample_rate, f"{channel}_full"))
        features.update(_band_features(clean[center], sample_rate, f"{channel}_center"))
    return features
