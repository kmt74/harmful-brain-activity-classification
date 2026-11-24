"""Create reusable patient-disjoint stratified folds from Kaggle train.csv."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def make_folds(csv_path: Path, n_splits: int = 5, seed: int = 42) -> pd.DataFrame:
    frame = pd.read_csv(csv_path)
    required = {"patient_id", "expert_consensus", "eeg_id", "label_id"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")
    if frame.label_id.duplicated().any():
        raise ValueError("label_id must be unique")
    if frame.patient_id.nunique() < n_splits:
        raise ValueError("Too few patients for the requested number of folds")

    fold = np.full(len(frame), -1, dtype=np.int8)
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold_id, (_, validation_idx) in enumerate(
        splitter.split(frame, frame.expert_consensus, groups=frame.patient_id)
    ):
        fold[validation_idx] = fold_id
    if (fold < 0).any():
        raise AssertionError("Some rows have no fold")

    result = frame.loc[:, ["label_id", "patient_id", "eeg_id", "expert_consensus"]].copy()
    result["fold"] = fold
    if result.groupby("patient_id").fold.nunique().max() != 1:
        raise AssertionError("Patient leakage across folds")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = make_folds(args.csv, n_splits=args.folds, seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False)
    print(result.groupby("fold").agg(rows=("label_id", "size"), patients=("patient_id", "nunique")))
    print(f"Saved {len(result)} rows to {args.out}")


if __name__ == "__main__":
    main()
