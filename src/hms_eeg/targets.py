"""Convert HMS vote counts and consensus labels into model targets."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .constants import VOTE_COLUMNS

CONSENSUS_TO_INDEX = {
    "SEIZURE": 0,
    "SZ": 0,
    "LPD": 1,
    "GPD": 2,
    "LRDA": 3,
    "GRDA": 4,
    "OTHER": 5,
}


def normalized_votes(frame: pd.DataFrame) -> np.ndarray:
    missing = set(VOTE_COLUMNS).difference(frame.columns)
    if missing:
        raise ValueError(f"Missing vote columns: {sorted(missing)}")
    votes = frame.loc[:, VOTE_COLUMNS].to_numpy(dtype=np.float64)
    if not np.isfinite(votes).all() or (votes < 0).any():
        raise ValueError("Votes must be finite and non-negative")
    totals = votes.sum(axis=1, keepdims=True)
    if (totals <= 0).any():
        raise ValueError("Each row needs at least one expert vote")
    return votes / totals


def consensus_indices(labels: pd.Series) -> np.ndarray:
    normalized = labels.astype(str).str.strip().str.upper()
    unknown = sorted(set(normalized).difference(CONSENSUS_TO_INDEX))
    if unknown:
        raise ValueError(f"Unknown consensus labels: {unknown}")
    return normalized.map(CONSENSUS_TO_INDEX).to_numpy(dtype=np.int64)
