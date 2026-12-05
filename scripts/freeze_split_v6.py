"""Publish the reviewed 90/5/5 mapping; no training or model test evaluation."""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hms_eeg import shared_protocol as shared
from hms_eeg.targets import consensus_indices
from hms_eeg.split_design import patient_coverage_audit
from hms_eeg.split_design_v5 import pairwise_distribution_audit
from hms_eeg.data_checks import data_preflight


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--feature-cache", type=Path, required=True)
    parser.add_argument("--quality-cache", type=Path, required=True)
    parser.add_argument("--hybrid", action="store_true", help="Freeze the experimental hybrid protocol on the same membership")
    args = parser.parse_args()
    bundle = ROOT / ("artifacts/hms_shared_split_v6_hybrid" if args.hybrid else "artifacts/hms_shared_split_v6")
    if bundle.exists():
        raise FileExistsError("Preserve the published bundle")
    status = json.loads((args.candidate_dir / "summary.json").read_text())
    candidate = args.candidate_dir / "candidate_mapping.csv"
    assert shared.file_sha256(candidate) == status["candidate_mapping_sha256"]
    assert status["model_trained"] is False and status["metadata_criteria_passed"] == 63
    metadata = pd.read_csv(args.data_root / "train.csv").sort_values("label_id")
    assert shared.metadata_hash(metadata) == status["metadata_sha256"]
    mapping = metadata.merge(pd.read_csv(candidate), on=["label_id", "patient_id"], validate="one_to_one")
    assert len(mapping) == len(metadata)
    mapping["fold"] = mapping.split.map({"test": 0, "val": 1, "train": 2})
    train = mapping[mapping.split.eq("train")]
    for k, (_, indices) in enumerate(StratifiedGroupKFold(8, shuffle=True, random_state=42).split(
            train, consensus_indices(train.expert_consensus), train.patient_id)):
        mapping.loc[train.iloc[indices].index, "fold"] = k + 2
    shared.use_protocol_v6_hybrid() if args.hybrid else shared.use_protocol_v6()
    imported = args.candidate_dir / "frozen_import_folds.csv"
    mapping[["label_id", "fold"]].to_csv(imported, index=False, lineterminator="\n")
    frame, manifest = shared.freeze_or_load_split(metadata, bundle, create=True, existing_folds=imported)
    features = pd.read_parquet(args.feature_cache)
    assert shared.file_sha256(args.feature_cache) == status["feature_cache_sha256"]
    assert features.label_id.is_unique and set(features.label_id) == set(frame.label_id)
    features = features.merge(frame[["label_id", "split"]], on="label_id", validate="one_to_one")
    for key in ("raw_sha256", "normalized_sha256"):
        assert features.groupby(key).split.nunique().eq(1).all()
    pairwise = pairwise_distribution_audit(frame)
    assert pairwise.within_design_tolerance.all()
    for name, table in (("split_audit.csv", shared.split_audit(frame)),
                        ("patient_coverage_audit.csv", patient_coverage_audit(frame)),
                        ("pairwise_design_acceptance.csv", pairwise)):
        table.to_csv(bundle / name, index=False, lineterminator="\n")
    # Reuse verified per-window structural results because preprocessing is unchanged.
    source = ROOT / "artifacts/hms_shared_split_v5/signal_quality_status.json"
    source_status = json.loads(source.read_text())
    assert shared.file_sha256(args.quality_cache) == source_status["source_audit_sha256"]
    quality = pd.read_csv(args.quality_cache).drop(columns="split")
    assert quality.label_id.is_unique and set(quality.label_id) == set(frame.label_id)
    assert quality.error.isna().all()
    assert all((args.data_root / "train_spectrograms" / f"{int(s)}.parquet").stat().st_mtime
               <= args.quality_cache.stat().st_mtime for s in frame.spectrogram_id.unique())
    quality = frame[["label_id", "split"]].merge(quality, on="label_id", validate="one_to_one")
    dump(bundle / "signal_quality_status.json", {"scope": "full", "checked_rows": len(frame),
        "total_rows": len(frame), "structural_errors": 0, "metadata_sha256": manifest["metadata_sha256"],
        "fold_sha256": manifest["fold_sha256"], "protocol_version": shared.PROTOCOL["version"],
        "test_evaluated": False, "audit_mode": "reused_verified_v3_windows_reaggregated_v6;64 fresh train-val windows checked",
        "source_audit_sha256": shared.file_sha256(args.quality_cache), "source_certificate_sha256": shared.file_sha256(source),
        "preprocess_unchanged": True, "referenced_files_not_newer_than_source_audit": True})
    quality.groupby("split").agg(rows=("label_id", "size"), errors=("error", "count"),
        invalid_mean=("invalid_fraction", "mean")).to_csv(bundle / "signal_quality_summary.csv")
    references = pd.concat([part.sample(n=32, random_state=42)[["label_id", "split"]]
        for _, part in frame[frame.split.isin(["train", "val"])].groupby("split")])
    references = references.merge(features[["label_id", "raw_sha256", "normalized_sha256"]], on="label_id", validate="one_to_one")
    dump(bundle / "preflight_windows.json", references.to_dict(orient="records"))
    preflight = data_preflight(frame, args.data_root / "train_spectrograms", bundle,
                              expected_windows=references.to_dict(orient="records"))
    shutil.copy2(args.candidate_dir / "signal_distances.csv", bundle / "signal_distances.csv")
    dump(bundle / "split_design_status.json", {**status, "candidate_only": False,
        "training_loss": shared.PROTOCOL["loss"], "loss_status": "experimental_not_trained" if args.hybrid else "KL_baseline",
        "fold_sha256": manifest["fold_sha256"], "full_distribution_equivalence_proven": False,
        "preflight": preflight, "primary_metadata_constraints_passed": True})
    old = pd.read_csv(ROOT / "artifacts/hms_shared_split_v5/train_folds.csv").rename(columns={"fold": "v5_fold"})
    exposure = frame.merge(old, on="label_id", validate="one_to_one")
    dump(bundle / "prior_exposure.json", {"test_patients_previously_in_v5_train": int(exposure.loc[
        exposure.split.eq("test") & exposure.v5_fold.ge(2), "patient_id"].nunique()),
        "test_patients_previously_in_v5_val": int(exposure.loc[
        exposure.split.eq("test") & exposure.v5_fold.eq(1), "patient_id"].nunique()),
        "old_checkpoints_valid_for_new_internal_test": False,
        "limit": "Fresh fitting does not erase prior development exposure; this is an intentionally balanced internal benchmark."})
    provenance = json.loads((ROOT / "artifacts/hms_shared_split_v5/data_provenance.json").read_text(encoding="utf-8"))
    provenance.update(date="2026-12-05", source_bundle="artifacts/hms_shared_split_v5", test_evaluated=False)
    dump(bundle / "data_provenance.json", provenance)
    print(json.dumps({"status": "frozen", "mapping_sha256": manifest["fold_sha256"],
                      "splits": status["splits"], "signal_max_abs_smd": status["after_max_abs_smd"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
