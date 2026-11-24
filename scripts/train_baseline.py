"""Train an interpretable EEG baseline and evaluate on a patient-disjoint fold."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from hms_eeg.constants import VOTE_COLUMNS
from hms_eeg.evaluation import classification_metrics
from hms_eeg.targets import consensus_indices, normalized_votes


def load_dataset(metadata_path: Path, folds_path: Path, features_path: Path) -> tuple[pd.DataFrame, list[str]]:
    metadata = pd.read_csv(metadata_path)
    folds = pd.read_csv(folds_path)
    features = pd.read_parquet(features_path)
    for name, frame, required in (
        ("metadata", metadata, {"label_id", "eeg_id", "patient_id", "expert_consensus", *VOTE_COLUMNS}),
        ("folds", folds, {"label_id", "patient_id", "fold"}),
        ("features", features, {"label_id"}),
    ):
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"{name} missing columns: {sorted(missing)}")
        if frame.label_id.duplicated().any():
            raise ValueError(f"{name} has duplicate label_id values")
    feature_columns = [name for name in features.columns if name != "label_id"]
    if not feature_columns or any(not pd.api.types.is_numeric_dtype(features[name]) for name in feature_columns):
        raise ValueError("Features must contain numeric columns besides label_id")
    joined = metadata.merge(
        folds.loc[:, ["label_id", "patient_id", "fold"]],
        on=["label_id", "patient_id"], validate="one_to_one",
    )
    if len(joined) != len(metadata) or len(joined) != len(folds):
        raise ValueError("Metadata and folds do not match by label_id/patient_id")
    joined = joined.merge(features, on="label_id", validate="one_to_one")
    if joined.empty:
        raise ValueError("No metadata rows matched extracted features")
    if not joined.fold.isin(range(5)).all():
        raise ValueError("Expected folds 0..4 from make_folds.py")
    if joined.groupby("patient_id").fold.nunique().max() != 1:
        raise ValueError("Patient leakage across folds")
    return joined, feature_columns


def run_baseline(frame: pd.DataFrame, feature_columns: list[str], split: str) -> tuple[object, pd.DataFrame, dict]:
    eval_fold = 1 if split == "val" else 0
    train_folds = [2, 3, 4] if split == "val" else [1, 2, 3, 4]
    training = frame.loc[frame.fold.isin(train_folds)]
    evaluation = frame.loc[frame.fold.eq(eval_fold)]
    if training.empty or evaluation.empty:
        raise ValueError("Training or evaluation fold is empty; extract more rows")
    x_train = training.loc[:, feature_columns].replace([np.inf, -np.inf], np.nan)
    x_eval = evaluation.loc[:, feature_columns].replace([np.inf, -np.inf], np.nan)
    y_train = consensus_indices(training.expert_consensus)
    if len(np.unique(y_train)) < 2:
        raise ValueError("Training needs at least two consensus classes")
    model = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True, add_indicator=True),
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=42),
    )
    model.fit(x_train, y_train)
    raw = model.predict_proba(x_eval)
    probabilities = np.full((len(evaluation), len(VOTE_COLUMNS)), 1e-9, dtype=float)
    probabilities[:, model[-1].classes_.astype(int)] = raw
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    target = normalized_votes(evaluation)
    consensus = consensus_indices(evaluation.expert_consensus)
    prior = normalized_votes(training).mean(axis=0)
    prior_predictions = np.tile(prior, (len(evaluation), 1))
    metrics = {
        "split": split,
        "train_folds": train_folds,
        "evaluation_fold": eval_fold,
        "train_rows": int(len(training)),
        "train_patients": int(training.patient_id.nunique()),
        "evaluation_patients": int(evaluation.patient_id.nunique()),
        "baseline": classification_metrics(target, probabilities, consensus),
        "vote_prior": classification_metrics(target, prior_predictions, consensus),
    }
    predictions = evaluation.loc[:, ["label_id", "eeg_id"]].reset_index(drop=True)
    for index, name in enumerate(VOTE_COLUMNS):
        predictions[name] = probabilities[:, index]
    return model, predictions, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Path("data/raw/train.csv"))
    parser.add_argument("--folds", type=Path, default=Path("data/processed/train_folds.csv"))
    parser.add_argument("--features", type=Path, default=Path("data/processed/eeg_features.parquet"))
    parser.add_argument("--out", type=Path, default=Path("runs/baseline"))
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--unlock-test", action="store_true", help="Explicitly evaluate fold 0 after model selection")
    args = parser.parse_args()
    if args.split == "test" and not args.unlock_test:
        parser.error("Test fold is locked; pass --unlock-test after choosing the model on validation")
    frame, feature_columns = load_dataset(args.csv, args.folds, args.features)
    model, predictions, metrics = run_baseline(frame, feature_columns, args.split)
    args.out.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": feature_columns}, args.out / f"model_{args.split}.joblib")
    predictions.to_csv(args.out / f"predictions_{args.split}.csv", index=False)
    (args.out / f"metrics_{args.split}.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"split": args.split, "baseline": metrics["baseline"], "vote_prior": metrics["vote_prior"]["mean_kl"]}, indent=2))


if __name__ == "__main__":
    main()
