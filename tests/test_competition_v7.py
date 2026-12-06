"""V7 boundary/feature/submission tests. No backbone construction or training."""
import copy
import ast
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from hms_eeg import shared_protocol as shared
from hms_eeg.competition_support import (stage_rows, mask_spectrogram, competition_input,
                                         check_submission, mean_submission, V7SpectrogramDataset)
from hms_eeg.constants import VOTE_COLUMNS
from hms_eeg import competition_support as support


@pytest.fixture
def v7(monkeypatch):
    monkeypatch.setattr(shared, "PROTOCOL", copy.deepcopy(shared.LEGACY_PROTOCOL_V5))
    shared.use_protocol_v7()
    return shared.PROTOCOL


def tiny_metadata():
    rows = []
    for patient in range(30):
        for cls, name in enumerate(("Seizure", "LPD", "GPD", "LRDA", "GRDA", "Other")):
            votes = np.zeros(6, dtype=int); votes[cls] = 8; votes[(cls + 1) % 6] = 2
            rows.append({"label_id": patient * 6 + cls, "patient_id": patient, "eeg_id": patient + 10,
                "spectrogram_id": patient + 1000, "spectrogram_label_offset_seconds": cls * 2,
                "expert_consensus": name, **dict(zip(VOTE_COLUMNS, votes.tolist()))})
    frame = pd.DataFrame(rows)
    mapping = frame[["label_id"]].assign(fold=np.repeat(np.arange(30) % 10, 6))
    return frame, mapping


def test_full_scope_uses_every_label_and_development_keeps_patients_apart(v7, tmp_path):
    metadata, mapping = tiny_metadata()
    source = tmp_path / "map.csv"; mapping.to_csv(source, index=False)
    frame, manifest = shared.freeze_or_load_split(metadata, tmp_path / "split", create=True, existing_folds=source)
    assert set(frame.split) == {"train", "val"} and "test" not in set(frame.split)
    train, val = stage_rows(frame, "development")
    full, nothing = stage_rows(frame, "final")
    assert len(train) == 162 and len(val) == 18 and len(full) == 180 and nothing is None
    assert set(train.patient_id).isdisjoint(val.patient_id)
    assert set(full.label_id) == set(metadata.label_id)
    assert set(frame.loc[frame.fold.eq(0), "label_id"]).issubset(train.label_id)
    assert manifest["protocol"]["final_fit_scope"].startswith("all_labeled_rows")
    with pytest.raises(ValueError, match="no internal test"):
        shared.evaluate_test_once(None, frame, tmp_path, tmp_path, unlock=True)


def fake_spectrogram():
    rng = np.random.default_rng(3)
    data = {"time": np.arange(1, 601, 2)}
    for region in ("LL", "RL", "LP", "RP"):
        for hz in np.linspace(.59, 19.92, 100):
            data[f"{region}_{hz:.2f}"] = rng.lognormal(size=300).astype(np.float32)
    return pd.DataFrame(data)


def test_multiscale_is_finite_preserves_full_view_and_can_be_four_channels():
    spec = fake_spectrogram()
    spec.iloc[148:151, 1:] = np.nan
    a = competition_input(spec, 0, "full")
    b = competition_input(spec, 0, "full_plus_center")
    assert a.shape == (4, 100, 300) and b.shape == (8, 100, 300)
    assert torch.equal(a, b[:4]) and torch.isfinite(b).all()
    with pytest.raises(ValueError, match="representation"):
        competition_input(spec, 0, "typo")


def test_mask_does_not_mutate_input_and_zero_probability_is_identity():
    x = torch.ones(8, 100, 300)
    assert torch.equal(mask_spectrogram(x, probability=0), x)
    torch.manual_seed(4)
    y = mask_spectrogram(x, probability=1)
    assert (y == 0).any() and torch.equal(x, torch.ones_like(x))
    assert torch.equal(y[0], y[7])


def test_validation_and_competition_have_identical_unaugmented_views(v7, tmp_path):
    fake_spectrogram().to_parquet(tmp_path / "1000.parquet", index=False)
    metadata, _ = tiny_metadata(); row = metadata.iloc[:1]
    ds = V7SpectrogramDataset(row, tmp_path, protocol=v7, training=False)
    test = row[["eeg_id", "spectrogram_id"]].copy()
    held = V7SpectrogramDataset(test, tmp_path, protocol=v7, training=False, competition=True)
    assert torch.equal(ds[0]["inputs"], held[0]["inputs"])
    assert torch.equal(ds[0]["inputs"], ds[0]["inputs"])


def probability_frame(ids, p):
    result = pd.DataFrame(p, columns=VOTE_COLUMNS)
    result.insert(0, "eeg_id", ids)
    return result


def test_submission_aligns_by_id_and_ensemble_uses_probabilities():
    a = probability_frame([9, 7], np.array([[.5, .1, .1, .1, .1, .1], [.1, .5, .1, .1, .1, .1]]))
    b = probability_frame([7, 9], np.full((2, 6), 1 / 6))
    result = mean_submission([a, b], [7, 9], weights=[.75, .25])
    assert result.eeg_id.tolist() == [7, 9]
    np.testing.assert_allclose(result.iloc[0, 1:].to_numpy(dtype=float), .75 * a.iloc[1, 1:].to_numpy(dtype=float) + .25 / 6)
    with pytest.raises(ValueError, match="Missing/extra"):
        check_submission(a, [7, 9, 12])
    bad = a.copy(); bad.loc[0, VOTE_COLUMNS[0]] = np.nan
    with pytest.raises(ValueError, match="probabilities"):
        check_submission(bad, [7, 9])
    with pytest.raises(ValueError, match="weights"):
        mean_submission([a], [7, 9], weights=[-1])


def test_full_loader_has_no_validation_and_drops_no_rows(v7, tmp_path):
    metadata, mapping = tiny_metadata()
    frame = metadata.assign(fold=mapping.fold)
    full, val = shared.create_loaders(frame, tmp_path, stage="final", num_workers=0)
    assert len(full.dataset) == len(frame) and val is None and full.drop_last is False
    dev, val = shared.create_loaders(frame, tmp_path, stage="development", num_workers=0)
    assert len(dev.dataset) + len(val.dataset) == len(frame)
    assert dev.dataset.training and not val.dataset.training


def test_hidden_submit_uses_current_metadata_not_one_row_public_template(v7, tmp_path, monkeypatch):
    """Fixed logits test plumbing, not a trained/instantiated neural network."""
    class LiteralLogits:
        def __str__(self): return "software-fixture-literal-logits-only"
        def to(self, _): return self
        def eval(self): return self
        def load_state_dict(self, _, strict=True): return None
        def __call__(self, x): return torch.arange(6, dtype=torch.float32).repeat(len(x), 1)

    called = []
    def literal_factory(name, protocol, *, pretrained):
        called.append(pretrained)
        return LiteralLogits()
    monkeypatch.setattr(support, "build_competition_model", literal_factory)
    monkeypatch.setattr(support, "v7_loader", lambda *a, **k: [
        {"inputs": torch.zeros(2, 8, 2, 2), "eeg_id": torch.tensor([9, 7])},
        {"inputs": torch.zeros(1, 8, 2, 2), "eeg_id": torch.tensor([11])}])
    run = tmp_path / "full"; run.mkdir()
    cfg = {"stage": "final", "completed": True, "training_scope": "all_labeled_rows",
        "train_rows": 106800, "labeled_rows": 106800, "model_name": "small_cnn", "protocol": v7,
        "model_signature": hashlib.sha256(str(LiteralLogits()).encode()).hexdigest(), "best_epoch": 2,
        "software_test_only": True}
    (run / "config.json").write_text(json.dumps(cfg))
    torch.save({}, run / "final.pt")  # Empty software-fixture state, not model weights.
    (run / "artifact_manifest.json").write_text(json.dumps({"files": {name: {
        "sha256": shared.file_sha256(run / name)} for name in ("config.json", "final.pt")}}))
    data = tmp_path / "input"; data.mkdir()
    pd.DataFrame({"eeg_id": [7, 11, 9], "spectrogram_id": [1, 2, 3]}).to_csv(data / "test.csv", index=False)
    probability_frame([9], np.full((1, 6), 1 / 6)).to_csv(data / "sample_submission.csv", index=False)
    out = tmp_path / "output"; out.mkdir()
    source = (Path(__file__).resolve().parents[1] / "scripts/build_competition_notebooks.py").read_text(encoding="utf-8")
    workflow = ast.literal_eval(next(n.value for n in ast.parse(source).body
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "WORKFLOW" for t in n.targets)))
    monkeypatch.setenv("HF_HUB_OFFLINE", "0"); monkeypatch.setenv("TRANSFORMERS_OFFLINE", "0")
    env = {"MODE": "submit", "DATA_ROOT": data, "OUT_DIR": out, "MODEL_NAME": "small_cnn",
        "FULL_RUN_DIRS": [run], "REQUIRE_GPU": False, "NUM_WORKERS": 0, "ENSEMBLE_WEIGHTS": None,
        "OFFLINE_WHEEL_DIR": None, "SUBMISSION_PATH": tmp_path / "submission.csv", "Path": Path,
        "pd": pd, "np": np, "torch": torch, "json": json, "os": os,
        "submit_full_runs": support.submit_full_runs, "check_submission": check_submission,
        "atomic_json": shared.atomic_json, "file_sha256": shared.file_sha256, "display": lambda *a: None}
    exec(compile(workflow, "submit-workflow-fixture", "exec"), env)
    result = pd.read_csv(tmp_path / "submission.csv")
    assert result.eeg_id.tolist() == [7, 11, 9] and len(result) == 3
    assert called == [False]  # Submission never requests pretrained downloads.
    record = json.loads((out / "submission_manifest.json").read_text())
    assert not record["test_labels_used"] and not record["pretrained_downloaded"]
    assert record["submission_sha256"] == shared.file_sha256(tmp_path / "submission.csv")
    assert (out / "submission.csv").read_bytes() == (tmp_path / "submission.csv").read_bytes()
