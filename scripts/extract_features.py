"""Extract band-power features from HMS train_eegs parquet files."""

from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path

import pandas as pd

from hms_eeg.features import eeg_channels, extract_segment_features


def extract(metadata_path: Path, eeg_dir: Path, max_rows: int | None = None) -> pd.DataFrame:
    metadata = pd.read_csv(metadata_path)
    required = {"label_id", "eeg_id", "eeg_label_offset_seconds"}
    missing = sorted(required.difference(metadata.columns))
    if missing:
        raise ValueError(f"Missing metadata columns: {missing}")
    if metadata.label_id.duplicated().any():
        raise ValueError("label_id must be unique")
    if max_rows is not None:
        if max_rows <= 0:
            raise ValueError("max_rows must be positive")
        metadata = metadata.head(max_rows)
    metadata = metadata.sort_values("eeg_id", kind="stable")

    @lru_cache(maxsize=1)
    def read_eeg(eeg_id: int) -> pd.DataFrame:
        path = eeg_dir / f"{eeg_id}.parquet"
        if not path.exists():
            raise FileNotFoundError(path)
        return pd.read_parquet(path)

    rows = []
    channels = None
    for count, row in enumerate(metadata.itertuples(index=False), start=1):
        eeg = read_eeg(row.eeg_id)
        current_channels = eeg_channels(eeg)
        if channels is None:
            channels = current_channels
        elif current_channels != channels:
            raise ValueError(f"EEG channel schema differs for eeg_id={row.eeg_id}")
        values = extract_segment_features(
            eeg, row.eeg_label_offset_seconds, channels=channels
        )
        rows.append({"label_id": row.label_id, **values})
        if count % 100 == 0:
            print(f"Processed {count}/{len(metadata)} segments", flush=True)
    if not rows:
        raise ValueError("No rows to process")
    return pd.DataFrame.from_records(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Path("data/raw/train.csv"))
    parser.add_argument("--eeg-dir", type=Path, default=Path("data/raw/train_eegs"))
    parser.add_argument("--out", type=Path, default=Path("data/processed/eeg_features.parquet"))
    parser.add_argument("--max-rows", type=int, help="Use only first N rows for a quick pipeline check")
    args = parser.parse_args()
    features = extract(args.csv, args.eeg_dir, args.max_rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    features.to_parquet(args.out, index=False)
    print(f"Saved {len(features)} rows and {len(features.columns) - 1} features to {args.out}")


if __name__ == "__main__":
    main()
