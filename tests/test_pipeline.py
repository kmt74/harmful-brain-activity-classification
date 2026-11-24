"""Synthetic checks for the data boundaries and probability contract."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hms_eeg.constants import VOTE_COLUMNS
from hms_eeg.evaluation import classification_metrics, mean_kl_divergence
from hms_eeg.features import extract_segment_features
from hms_eeg.targets import normalized_votes
from scripts.extract_features import extract
from scripts.make_folds import make_folds
from scripts.plot_metadata import plot_metadata
from scripts.train_baseline import load_dataset, run_baseline


def test_vote_distribution_and_kl(tmp_path) -> None:
    frame = pd.DataFrame({name: [0, 0] for name in VOTE_COLUMNS})
    frame.loc[0, "seizure_vote"] = 3
    frame.loc[0, "lpd_vote"] = 1
    frame.loc[1, "other_vote"] = 2
    target = normalized_votes(frame)
    assert np.allclose(target.sum(axis=1), 1)
    assert mean_kl_divergence(target, target) == pytest.approx(0, abs=1e-10)
    assert mean_kl_divergence(target, np.full((2, 6), 1 / 6)) > 0
    assert classification_metrics(target, target, np.array([0, 5]))["macro_f1"] == pytest.approx(2 / 6)
    frame["expert_consensus"] = ["Seizure", "Other"]
    plot_path = tmp_path / "train.csv"
    frame.to_csv(plot_path, index=False)
    assert all(path.stat().st_size > 0 for path in plot_metadata(plot_path, tmp_path / "figures"))
    frame.loc[1, "other_vote"] = -1
    with pytest.raises(ValueError, match="non-negative"):
        normalized_votes(frame)


def test_spectral_feature_detects_alpha_and_offset() -> None:
    sample_rate = 200
    time = np.arange(10200) / sample_rate
    signal = np.sin(2 * np.pi * 10 * time)
    eeg = pd.DataFrame({"Fp1": signal, "EKG": np.zeros(len(signal))})
    first = extract_segment_features(eeg, 0)
    second = extract_segment_features(eeg, 1)
    assert first["Fp1_full_alpha_logpower"] > first["Fp1_full_beta_logpower"]
    assert first["Fp1_missing_fraction"] == 0
    assert set(first) == set(second)
    assert not any(name.startswith("EKG_") for name in first)


def test_extraction_fold_and_training_contract(tmp_path) -> None:
    metadata_rows = []
    feature_rows = []
    for patient in range(60):
        label = patient + 100
        class_index = patient % 6
        row = {
            "label_id": label,
            "eeg_id": patient + 1000,
            "patient_id": patient,
            "expert_consensus": ("Seizure", "LPD", "GPD", "LRDA", "GRDA", "Other")[class_index],
        }
        row.update({name: int(index == class_index) * 3 for index, name in enumerate(VOTE_COLUMNS)})
        metadata_rows.append(row)
        feature_rows.append({"label_id": label, "alpha": float(class_index), "beta": float(class_index % 2)})
    metadata = pd.DataFrame(metadata_rows)
    metadata_path = tmp_path / "train.csv"
    folds_path = tmp_path / "folds.csv"
    features_path = tmp_path / "features.parquet"
    metadata.to_csv(metadata_path, index=False)
    folds = make_folds(metadata_path)
    assert folds.groupby("patient_id").fold.nunique().eq(1).all()
    # An explicit balanced fixture keeps every class in every split for the model check.
    folds["fold"] = folds.patient_id % 5
    folds.to_csv(folds_path, index=False)
    pd.DataFrame(feature_rows).to_parquet(features_path, index=False)
    joined, columns = load_dataset(metadata_path, folds_path, features_path)
    _, predictions, metrics = run_baseline(joined, columns, "val")
    assert len(predictions) == 12
    assert np.allclose(predictions.loc[:, VOTE_COLUMNS].sum(axis=1), 1)
    assert metrics["baseline"]["mean_kl"] >= 0
    assert metrics["train_patients"] == 36


def test_parquet_extraction_uses_each_metadata_offset(tmp_path) -> None:
    sample_rate = 200
    time = np.arange(10200) / sample_rate
    signal = np.sin(2 * np.pi * 10 * time)
    signal[-200:] = 0
    eeg_dir = tmp_path / "train_eegs"
    eeg_dir.mkdir()
    pd.DataFrame({"Fp1": signal, "F3": signal / 2, "EKG": signal}).to_parquet(eeg_dir / "1.parquet")
    metadata_path = tmp_path / "train.csv"
    pd.DataFrame({
        "label_id": [11, 12], "eeg_id": [1, 1], "eeg_label_offset_seconds": [0.0, 1.0]
    }).to_csv(metadata_path, index=False)
    features = extract(metadata_path, eeg_dir)
    assert features.label_id.tolist() == [11, 12]
    assert len(features.columns) == 25  # 2 EEG channels x 12 features + label_id
    assert not features.drop(columns="label_id").isna().any().any()
    assert features.loc[0, "Fp1_log_std"] > features.loc[1, "Fp1_log_std"]
