"""Freeze v7 development 90/10; every labeled row belongs to the later full fit."""
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hms_eeg import shared_protocol as shared
from hms_eeg.competition_support import stage_rows


def main():
    bundle = ROOT / "artifacts/hms_competition_v7"
    if bundle.exists():
        raise FileExistsError("Preserve the frozen development mapping")
    shared.use_protocol_v7()
    metadata = pd.read_csv("D:/Datasets/hms-harmful-brain-activity-classification/train.csv")
    frame, manifest = shared.freeze_or_load_split(metadata, bundle, create=True,
        existing_folds=ROOT / "artifacts/hms_shared_split_v5/train_folds.csv")
    train, val = stage_rows(frame, "development")
    full, no_val = stage_rows(frame, "final")
    assert len(full) == len(metadata) == 106800 and no_val is None
    assert set(train.patient_id).isdisjoint(val.patient_id)
    shared.split_audit(frame).to_csv(bundle / "development_audit.csv", index=False, lineterminator="\n")
    summary = {"date": "2026-12-06", "protocol": shared.PROTOCOL["version"],
        "mapping_sha256": manifest["fold_sha256"], "metadata_sha256": manifest["metadata_sha256"],
        "development": {"train_rows": len(train), "train_patients": int(train.patient_id.nunique()),
                        "val_rows": len(val), "val_patients": int(val.patient_id.nunique())},
        "full_fit": {"rows": len(full), "patients": int(full.patient_id.nunique()), "validation_early_stopping": False},
        "internal_test_reserved": False, "hidden_test_labels_available": False,
        "scope": "All labeled rows in final training; EEG raw is not a separate network input in this 2D recipe.",
        "previous_role_change": "V5 internal-test patients are development-train now; Kaggle hidden test remains unseen.",
        "model_trained": False}
    (bundle / "design.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
