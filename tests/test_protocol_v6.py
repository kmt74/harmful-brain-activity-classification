"""V6 metadata/version boundaries and early-stopping decisions; no model training."""
import copy
import json

import numpy as np
import pandas as pd
import pytest

from hms_eeg import shared_protocol as shared
from hms_eeg.constants import VOTE_COLUMNS


@pytest.fixture
def active_v6(monkeypatch):
    monkeypatch.setattr(shared, "PROTOCOL", copy.deepcopy(shared.LEGACY_PROTOCOL_V5))
    shared.use_protocol_v6()
    return shared.PROTOCOL


def metadata_and_folds():
    rows = []
    for patient in range(200):
        for cls, label in enumerate(("Seizure", "LPD", "GPD", "LRDA", "GRDA", "Other")):
            votes = np.zeros(6, dtype=int); votes[cls] = 6; votes[(cls + 1) % 6] = 2
            rows.append({"label_id": patient * 6 + cls, "patient_id": patient,
                         "eeg_id": patient + 1000, "spectrogram_id": patient + 2000,
                         "spectrogram_label_offset_seconds": cls * 2, "expert_consensus": label,
                         **dict(zip(VOTE_COLUMNS, votes.tolist()))})
    frame = pd.DataFrame(rows)
    mapping = frame[["label_id"]].assign(fold=np.where(frame.patient_id < 10, 0,
        np.where(frame.patient_id < 20, 1, (frame.patient_id - 20) % 8 + 2)))
    return frame, mapping


def test_v6_freeze_and_reuse_is_90_5_5(active_v6, tmp_path):
    frame, mapping = metadata_and_folds()
    source = tmp_path / "mapping.csv"; mapping.to_csv(source, index=False)
    joined, manifest = shared.freeze_or_load_split(frame, tmp_path / "split", create=True, existing_folds=source)
    assert joined.split.value_counts().to_dict() == {"train": 1080, "test": 60, "val": 60}
    assert manifest["protocol"]["early_stopping"]["monitor"] == "val_kl"
    assert manifest["protocol"]["patience"] == 4
    loaded, _ = shared.freeze_or_load_split(frame.sample(frac=1, random_state=8), tmp_path / "split",
                                           expected_sha256=manifest["fold_sha256"])
    pd.testing.assert_frame_equal(joined, loaded)
    with pytest.raises(ValueError, match="frozen coordinator"):
        shared.balanced_patient_folds(frame)


def test_v6_rejects_missing_class_or_patient_leakage(active_v6):
    frame, mapping = metadata_and_folds()
    frame["fold"] = mapping.fold
    bad = frame.copy(); bad.loc[0, "fold"] = 1
    with pytest.raises(ValueError, match="Leakage"):
        shared.assert_split_integrity(bad)
    bad = frame.copy(); bad.loc[bad.fold.eq(0), "expert_consensus"] = "Other"
    with pytest.raises(ValueError, match="lacks"):
        shared.assert_split_integrity(bad)


def test_v5_checkpoint_protocol_cannot_be_used_for_v6(active_v6, tmp_path):
    frame, mapping = metadata_and_folds()
    source = tmp_path / "mapping.csv"; mapping.to_csv(source, index=False)
    _, manifest = shared.freeze_or_load_split(frame, tmp_path / "split", create=True, existing_folds=source)
    manifest["protocol_sha256"] = shared.json_hash(shared.LEGACY_PROTOCOL_V5)
    (tmp_path / "split/split_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Protocol changed"):
        shared.freeze_or_load_split(frame, tmp_path / "split", expected_sha256=manifest["fold_sha256"])


def test_early_stopping_four_failures_restore_best_selection():
    best, bad, best_epoch = float("inf"), 0, None
    stopped = None
    for epoch, loss in enumerate([1., .9, .95, .96, .97, .98, .8], 1):
        best, bad, improved = shared.early_stopping_update(loss, best, bad)
        if improved:
            best_epoch = epoch
        if bad >= 4:
            stopped = epoch; break
    assert (best, best_epoch, stopped) == (.9, 2, 6)
    assert shared.early_stopping_update(.8, .9, 3) == (.8, 0, True)
    assert shared.early_stopping_update(.9, .9, 0) == (.9, 1, False)
    with pytest.raises(ValueError, match="finite"):
        shared.early_stopping_update(float("nan"), .9, 0)
