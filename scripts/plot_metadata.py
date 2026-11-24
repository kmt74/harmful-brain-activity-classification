"""Save two first-look figures from HMS train.csv without reading signal files."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hms_eeg.constants import CLASS_NAMES
from hms_eeg.targets import consensus_indices, normalized_votes


def plot_metadata(csv_path: Path, out_dir: Path) -> tuple[Path, Path]:
    frame = pd.read_csv(csv_path)
    target = normalized_votes(frame)
    consensus = consensus_indices(frame.expert_consensus)
    if len(frame) == 0:
        raise ValueError("Metadata is empty")
    out_dir.mkdir(parents=True, exist_ok=True)

    counts = np.bincount(consensus, minlength=len(CLASS_NAMES))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(CLASS_NAMES, counts, color="#3976a8")
    ax.set(xlabel="EEG pattern", ylabel="Annotated segments", title="HMS consensus labels")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    distribution_path = out_dir / "consensus_distribution.png"
    fig.savefig(distribution_path, dpi=160)
    plt.close(fig)

    entropy = -(target * np.log(np.clip(target, 1e-12, 1))).sum(axis=1) / np.log(len(CLASS_NAMES))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(entropy, bins=np.linspace(0, 1, 31), color="#c97744", edgecolor="white")
    ax.set(xlabel="Normalized expert-vote entropy (0 = agreement)", ylabel="Annotated segments", title="Expert disagreement in HMS")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    entropy_path = out_dir / "vote_entropy.png"
    fig.savefig(entropy_path, dpi=160)
    plt.close(fig)
    return distribution_path, entropy_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Path("data/raw/train.csv"))
    parser.add_argument("--out", type=Path, default=Path("reports/figures"))
    args = parser.parse_args()
    paths = plot_metadata(args.csv, args.out)
    print("Saved:", *paths, sep="\n")


if __name__ == "__main__":
    main()
