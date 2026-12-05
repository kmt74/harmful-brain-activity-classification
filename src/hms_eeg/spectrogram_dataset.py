
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset, DataLoader
from .targets import normalized_votes, consensus_indices
from .constants import VOTE_COLUMNS


REGIONS = ("LL", "RL", "LP", "RP")

OFFSET_COL = "spectrogram_label_offset_seconds"

TIME_STEP = 2
WINDOW_ROWS = 300


# 1. Crop and padding
def make_raw_tensor(df, offset, window_rows=WINDOW_ROWS):

    if not np.isfinite(offset) or offset < 0:
        raise ValueError("Invalid offset")

    end_time = offset + window_rows * TIME_STEP

    cropped = df[
        (df["time"] >= offset) &
        (df["time"] < end_time)
    ].sort_values("time")

    if cropped.empty:
        raise ValueError("Empty spectrogram window")

    if cropped["time"].duplicated().any():
        raise ValueError("Duplicate timestamps")

    first_time = 1 + TIME_STEP * np.ceil(
        (float(offset) - 1) / TIME_STEP
    )

    expected_times = (
        first_time + np.arange(window_rows) * TIME_STEP
    )

    if not np.isin(
        cropped["time"].to_numpy(),
        expected_times
    ).all():
        raise ValueError("Unexpected timestamps")

    aligned = cropped.set_index("time").reindex(
        expected_times
    )

    channels = []

    for region in REGIONS:

        cols = sorted(
            [
                c for c in aligned.columns
                if c.startswith(region + "_")
            ],
            key=lambda c: float(c.split("_")[1])
        )

        if len(cols) != 100:
            raise ValueError(
                f"Invalid frequency bins for {region}"
            )

        values = aligned[cols].to_numpy(
            dtype=np.float32
        ).T

        channels.append(values)

    return np.stack(channels, axis=0)


# 2. NaN, clipping, log-transform and normalization
def normalize_spectrogram(raw):

    output = np.zeros_like(
        raw, dtype=np.float32
    )

    for c in range(raw.shape[0]):

        channel = raw[c]

        valid = (
            np.isfinite(channel) &
            (channel >= 0)
        )

        if not valid.any():
            continue

        values = np.log1p(channel[valid])

        upper = np.quantile(values, 0.995)

        values = np.clip(values, 0, upper)

        mean = values.mean()
        std = values.std()

        if std > 1e-6:
            output[c][valid] = (
                values - mean
            ) / std

    return output


# 3. Complete preprocessing
def preprocess_spectrogram(
    df, offset, window_rows=WINDOW_ROWS
):

    raw = make_raw_tensor(
        df, offset, window_rows
    )

    return normalize_spectrogram(raw)


# 4. Spectrogram Dataset
class SpectrogramDataset(Dataset):

    def __init__(
        self,
        frame,
        spectrogram_dir,
        window_rows=WINDOW_ROWS
    ):

        self.frame = frame.reset_index(
            drop=True
        ).copy()

        self.spectrogram_dir = Path(
            spectrogram_dir
        )

        if int(window_rows) != window_rows or window_rows <= 0:
            raise ValueError("Invalid window_rows")

        self.window_rows = int(window_rows)

        if self.frame["label_id"].isna().any():
            raise ValueError("Missing label_id")

        if self.frame["label_id"].duplicated().any():
            raise ValueError("Duplicate label_id")

        self.target_probs = normalized_votes(
            self.frame
        ).astype(np.float32)

        self.consensus = consensus_indices(
            self.frame["expert_consensus"]
        )
        self.vote_count = self.frame[list(VOTE_COLUMNS)].sum(axis=1).to_numpy(dtype=np.int64)

    def __len__(self):

        return len(self.frame)

    def __getitem__(self, index):

        row = self.frame.iloc[index]

        spec_id = int(row["spectrogram_id"])
        label_id = int(row["label_id"])
        offset = float(row[OFFSET_COL])

        path = self.spectrogram_dir / f"{spec_id}.parquet"

        if not path.is_file():
            raise FileNotFoundError(path)

        try:
            df = pd.read_parquet(path)

            inputs = preprocess_spectrogram(
                df, offset, self.window_rows
            )

        except Exception as exc:
            raise RuntimeError(
                f"Failed label_id={label_id}, "
                f"spectrogram_id={spec_id}, offset={offset}"
            ) from exc

        return {
            "inputs": torch.from_numpy(inputs),

            "target_probs": torch.tensor(
                self.target_probs[index],
                dtype=torch.float32
            ),

            "consensus": torch.tensor(
                self.consensus[index],
                dtype=torch.long
            ),

            "label_id": torch.tensor(
                label_id,
                dtype=torch.long
            ),
            "vote_count": torch.tensor(self.vote_count[index], dtype=torch.long)
        }


# 5. DataLoader
def make_dataloader(
    dataset,
    batch_size=8,
    shuffle=False,
    num_workers=0,
    seed=42
):

    generator = torch.Generator().manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        generator=generator,
        drop_last=False
    )
