"""Check the frozen HMS split and data pipeline WITHOUT constructing/training a model.

Uses all metadata and the previously extracted full-dataset signal/hash cache.
Freshly rereads a bounded train/validation sample to check actual Dataset output.
Does not change folds, fit a classifier, run a backbone, or evaluate test predictions.
"""
import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hms_eeg.constants import CLASS_NAMES, VOTE_COLUMNS
from hms_eeg.shared_protocol import file_sha256, freeze_or_load_split, kl_loss
from hms_eeg.split_design_v5 import pairwise_distribution_audit
from hms_eeg.spectrogram_dataset import SpectrogramDataset
from hms_eeg.targets import normalized_votes, consensus_indices

SPLIT_SHA = "097411c9163abb124ac8257d9955e3c895ba97d469c08ade2f1d84f6f082eb0c"


def signal_distances(frame, columns):
    """Descriptive SMDs, including within-class and patient-median comparisons.

    No model, tuning or significance claim. Patient aggregation avoids relying
    exclusively on correlated windows as if they were independent observations.
    """
    output = []
    for cls in ("ALL", *CLASS_NAMES):
        sub = frame if cls == "ALL" else frame[frame.class_index.eq(CLASS_NAMES.index(cls))]
        for unit in ("segment", "patient_median"):
            values = sub if unit == "segment" else sub.groupby(["split", "patient_id"])[columns].median().reset_index()
            for left, right in combinations(("train", "val", "test"), 2):
                a = values[values.split.eq(left)][columns]
                b = values[values.split.eq(right)][columns]
                scale = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
                gap = a.mean() - b.mean()
                # Identical constant features have distance zero. A one-sided
                # constant shift has an undefined SMD; fail rather than hide it.
                if ((scale == 0) & (gap != 0)).any():
                    raise ValueError("Undefined SMD: shifted constant feature")
                distances = gap / scale.mask(scale.eq(0), 1)
                for feature in columns:
                    output.append({"class": cls, "unit": unit, "comparison": f"{left}_vs_{right}",
                                   "feature": feature, "smd": float(distances[feature]),
                                   "left_units": len(a), "right_units": len(b)})
    return pd.DataFrame(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--feature-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a new output directory to preserve previous checks")
    args.output.mkdir(parents=True)
    metadata = pd.read_csv(args.data_root / "train.csv")
    frame, manifest = freeze_or_load_split(metadata, ROOT / "artifacts/hms_shared_split_v5",
                                          expected_sha256=SPLIT_SHA)
    status = json.loads((args.feature_cache.parent / "feature_status.json").read_text(encoding="utf-8"))
    assert status["metadata_sha256"] == manifest["metadata_sha256"]
    assert file_sha256(args.feature_cache) == status["feature_file_sha256"]
    features = pd.read_parquet(args.feature_cache)
    assert features.label_id.is_unique and set(features.label_id) == set(frame.label_id)
    columns = [c for c in features if c not in ("label_id", "raw_sha256", "normalized_sha256")]
    assert np.isfinite(features[columns].to_numpy()).all()
    joined = frame.merge(features, on="label_id", validate="one_to_one")
    joined["class_index"] = consensus_indices(joined.expert_consensus)
    overlaps = []
    for left, right in combinations(("train", "val", "test"), 2):
        for key in ("label_id", "patient_id", "eeg_id", "spectrogram_id"):
            count = len(set(frame.loc[frame.split.eq(left), key]) & set(frame.loc[frame.split.eq(right), key]))
            assert count == 0, (left, right, key, count)
            overlaps.append({"comparison": f"{left}_vs_{right}", "key": key, "overlap": count})
    duplicates = {}
    for key in ("raw_sha256", "normalized_sha256"):
        cross = joined.groupby(key).split.nunique()
        duplicates[key] = int((cross > 1).sum())
        assert duplicates[key] == 0
    acceptance = pairwise_distribution_audit(frame)
    assert acceptance.within_design_tolerance.all()
    acceptance.to_csv(args.output / "metadata_pairwise_checks.csv", index=False)
    pd.DataFrame(overlaps).to_csv(args.output / "id_overlap_checks.csv", index=False)
    distances = signal_distances(joined, columns)
    distances.to_csv(args.output / "signal_distances.csv", index=False)
    distributions = []
    for split in ("train", "val", "test"):
        part = frame[frame.split.eq(split)]
        q = normalized_votes(part)
        hard = np.bincount(consensus_indices(part.expert_consensus), minlength=6) / len(part)
        for cls, name in enumerate(CLASS_NAMES):
            distributions.append({"split": split, "class": name, "rows": len(part),
                                  "patients": int(part.patient_id.nunique()),
                                  "hard_fraction": float(hard[cls]), "soft_mean": float(q[:, cls].mean())})
    pd.DataFrame(distributions).to_csv(args.output / "class_distributions.csv", index=False)
    # Freshly check real windows, but never instantiate or call a model.
    reference = joined.set_index("label_id")
    fresh = []
    for split in ("train", "val"):
        selected = frame[frame.split.eq(split)].sample(n=32, random_state=42).reset_index(drop=True)
        dataset = SpectrogramDataset(selected, args.data_root / "train_spectrograms")
        for i in range(len(dataset)):
            item = dataset[i]
            label_id = int(item["label_id"])
            assert label_id == int(selected.iloc[i].label_id)
            x, q = item["inputs"].numpy(), item["target_probs"].numpy()
            assert x.shape == (4, 100, 300) and np.isfinite(x).all()
            assert hashlib.sha256(x.astype("<f4").tobytes()).hexdigest() == reference.loc[label_id, "normalized_sha256"]
            votes = reference.loc[label_id, list(VOTE_COLUMNS)].to_numpy(dtype=float)
            np.testing.assert_allclose(q, votes / votes.sum(), atol=1e-7)
            fresh.append({"split": split, "label_id": label_id, "hash_and_target_match": True})
    # Literal logits only: verify loss algebra without a model or backward pass.
    q = torch.tensor(normalized_votes(frame.iloc[:16]), dtype=torch.float32)
    logits = torch.arange(96, dtype=torch.float32).reshape(16, 6) / 17
    with torch.inference_mode():
        actual = float(kl_loss(logits, q))
        p = logits.softmax(1).numpy().astype(float)
    qn = q.numpy().astype(float)
    expected = float(np.where(qn > 0, qn * (np.log(np.maximum(qn, 1e-12)) - np.log(p)), 0).sum(1).mean())
    assert abs(actual - expected) < 1e-6
    pd.DataFrame(fresh).to_csv(args.output / "fresh_window_checks.csv", index=False)
    summary = {"mode": "checks_only_no_model_no_training", "rows": len(frame),
               "split_sha256": SPLIT_SHA, "metadata_sha256": manifest["metadata_sha256"],
               "feature_cache_sha256": status["feature_file_sha256"], "checker_sha256": file_sha256(__file__),
               "id_overlap_checks_passed": len(overlaps), "cross_split_exact_hash_duplicates": duplicates,
               "metadata_criteria_passed": int(acceptance.within_design_tolerance.sum()),
               "metadata_max_gaps_pp": acceptance.groupby("statistic").max_gap_pp.max().to_dict(),
               "signal_feature_count": len(columns), "signal_comparisons": len(distances),
               "signal_abs_smd_median": float(distances.smd.abs().median()),
               "signal_abs_smd_max": float(distances.smd.abs().max()),
               "signal_abs_smd_above_point2": int(distances.smd.abs().gt(.2).sum()),
               "fresh_train_val_windows_checked": len(fresh), "loss_formula_absolute_error": abs(actual - expected),
               "model_constructed": False, "optimizer_created": False, "model_test_evaluated": False,
               "caveat": "Metadata tolerances pass; residual signal differences remain. This does not prove identical joint distributions or diagnose the cause of a training curve."}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
