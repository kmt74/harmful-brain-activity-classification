"""Inspect HMS metadata before downloading or training on signal files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from hms_eeg.constants import VOTE_COLUMNS


def audit(csv_path: Path) -> dict:
    frame = pd.read_csv(csv_path)
    required = {"patient_id", "eeg_id", "expert_consensus", *VOTE_COLUMNS}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")

    votes = frame.loc[:, VOTE_COLUMNS].apply(pd.to_numeric, errors="raise")
    if votes.isna().any().any() or (votes < 0).any().any():
        raise ValueError("Votes must be non-negative and non-missing")
    totals = votes.sum(axis=1)
    if (totals <= 0).any():
        raise ValueError("Every row needs at least one expert vote")
    proportions = votes.div(totals, axis=0).to_numpy(dtype=float)
    entropy = -(proportions * np.log(np.clip(proportions, 1e-12, 1))).sum(axis=1)
    report = {
        "rows": int(len(frame)),
        "patients": int(frame.patient_id.nunique()),
        "eeg_recordings": int(frame.eeg_id.nunique()),
        "consensus_counts": frame.expert_consensus.value_counts().to_dict(),
        "votes_per_row": {
            "min": int(totals.min()),
            "median": float(totals.median()),
            "max": int(totals.max()),
        },
        "rows_with_split_votes": int((votes.gt(0).sum(axis=1) > 1).sum()),
        "mean_vote_entropy": float(entropy.mean()),
        "duplicate_label_ids": int(frame.label_id.duplicated().sum()) if "label_id" in frame else None,
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True, help="Path to Kaggle train.csv")
    parser.add_argument("--out", type=Path, help="Optional JSON report path")
    args = parser.parse_args()
    report = audit(args.csv)
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    print(rendered)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
