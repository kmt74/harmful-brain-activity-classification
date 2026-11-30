"""Boundary checks for the common five-person experiment, using synthetic data only."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from hms_eeg import shared_protocol as s
torch.set_num_threads(1)


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    root = s.make_demo_data(tmp_path_factory.mktemp("shared-demo"))
    return root, pd.read_csv(root/"train.csv")


def test_patient_split_reuse_and_freeze(demo, tmp_path):
    _, metadata = demo
    frame, manifest = s.freeze_or_load_split(metadata, tmp_path, create=True)
    assert len(frame)==len(metadata)
    assert set(frame.split)=={"train","val","test"}
    fractions=frame.split.value_counts(normalize=True)
    assert fractions["test"]==pytest.approx(.1)
    assert fractions["val"]==pytest.approx(.1)
    assert fractions["train"]==pytest.approx(.8)
    assert set(frame.fold)==set(range(10))
    for group in ("patient_id","eeg_id","spectrogram_id"):
        assert frame.groupby(group).fold.nunique().eq(1).all()
    again, _ = s.freeze_or_load_split(metadata.sample(frac=1,random_state=1), tmp_path,
                                    expected_sha256=manifest["fold_sha256"])
    pd.testing.assert_frame_equal(frame,again)
    assert len(s.split_audit(frame))==3
    with pytest.raises(ValueError,match="EXPECTED_SPLIT_SHA256"):
        s.freeze_or_load_split(metadata,tmp_path)
    with pytest.raises(ValueError,match="coordinator"):
        s.freeze_or_load_split(metadata,tmp_path,expected_sha256="wrong")
    changed = metadata.copy()
    changed.loc[0,"other_vote"] += 1
    with pytest.raises(ValueError,match="Metadata changed"):
        s.freeze_or_load_split(changed,tmp_path,create=True)
    with (tmp_path/"train_folds.csv").open("a") as f:
        f.write("999999,0\n")
    with pytest.raises(ValueError,match="checksum"):
        s.freeze_or_load_split(metadata,tmp_path,create=True)


@pytest.mark.parametrize("mutation",["patient","offset","votes","duplicate","class"])
def test_bad_metadata_fails(demo,mutation):
    _,metadata=demo
    bad=metadata.copy()
    if mutation=="patient": bad.loc[0,"patient_id"] = 999
    if mutation=="offset": bad.loc[0,"spectrogram_label_offset_seconds"] = -1
    if mutation=="votes": bad.loc[0,"seizure_vote"] = -1
    if mutation=="duplicate": bad.loc[0,"label_id"] = bad.loc[1,"label_id"]
    if mutation=="class": bad.loc[0,"expert_consensus"] = "unknown"
    with pytest.raises(ValueError): s.validate_shared_metadata(bad)


def test_import_existing_split_and_reject_leak(demo,tmp_path):
    _,metadata=demo
    good,_=s.freeze_or_load_split(metadata,tmp_path/"original",create=True)
    imported,manifest=s.freeze_or_load_split(metadata,tmp_path/"imported",create=True,
                                             existing_folds=tmp_path/"original"/"train_folds.csv")
    assert manifest["source"]=="imported"
    assert imported.fold.tolist()==good.fold.tolist()
    mapping=good[["label_id","fold"]].copy()
    mapping.loc[0,"fold"]=(mapping.loc[0,"fold"]+1)%10
    mapping.to_csv(tmp_path/"bad.csv",index=False)
    with pytest.raises(ValueError,match="Leakage"):
        s.freeze_or_load_split(metadata,tmp_path/"bad",create=True,existing_folds=tmp_path/"bad.csv")


def test_loss_and_label_alignment(demo,tmp_path):
    root,metadata=demo
    frame,_=s.freeze_or_load_split(metadata,tmp_path,create=True)
    train,val=s.create_loaders(frame,root/"train_spectrograms",batch_size=3)
    batch=next(iter(train))
    assert batch["inputs"].shape==(3,4,100,300)
    lookup=frame.set_index("label_id")
    q=s.normalized_votes(lookup.loc[batch["label_id"].tolist()])
    assert np.allclose(q,batch["target_probs"].numpy())
    assert s.loss_smoke_test()["same_gradient"]
    logits=torch.randn(3,6,requires_grad=True)
    loss=s.kl_loss(logits,batch["target_probs"])
    loss.backward()
    assert torch.isfinite(logits.grad).all()
    assert set(train.dataset.frame.patient_id).isdisjoint(val.dataset.frame.patient_id)
    with pytest.raises(ValueError): s.kl_loss(logits,torch.ones(3,6))


def test_train_and_final_test_boundary(demo,tmp_path,monkeypatch):
    root,metadata=demo
    monkeypatch.setitem(s.PROTOCOL,"epochs",1)
    frame,manifest=s.freeze_or_load_split(metadata,tmp_path/"split",create=True)
    def factory():
        return nn.Sequential(nn.AdaptiveAvgPool2d((1,1)),nn.Flatten(),nn.Linear(4,6))
    # Test signal/labels never enter training or validation; perturbations cannot change its predictions.
    model,config=s.train_common(factory,frame,root/"train_spectrograms",tmp_path/"dev",manifest,model_name="test_linear")
    assert config["best_epoch"]==1
    assert not (tmp_path/"dev"/"predictions_test.csv").exists()
    report=s.export_run_evaluation(frame,tmp_path/"dev")
    assert report["split"]=="val" and report["protocol_version"]==s.PROTOCOL["version"]
    per_class=pd.read_csv(tmp_path/"dev/evaluation/per_class.csv")
    assert len(per_class)==6 and per_class.support.sum()==int(frame.fold.eq(1).sum())
    with pytest.raises(PermissionError):
        s.evaluate_test_once(None,None,None,None)
    with pytest.raises(ValueError,match="fresh final fit"):
        s.evaluate_test_once(model,frame,root/"train_spectrograms",tmp_path/"dev",unlock=True)
    with pytest.raises(ValueError,match="epoch count"):
        s.train_common(factory,frame,root/"train_spectrograms",tmp_path/"bad_final",manifest,model_name="x",stage="final")
    mutated=frame.copy()
    mutated.loc[mutated.fold.eq(0),"other_vote"]+=3
    mutated_manifest=dict(manifest,metadata_sha256=s.metadata_hash(mutated))
    model2,_=s.train_common(factory,mutated,root/"train_spectrograms",tmp_path/"dev2",mutated_manifest,model_name="test_linear")
    a=pd.read_csv(tmp_path/"dev"/"predictions_val.csv")
    b=pd.read_csv(tmp_path/"dev2"/"predictions_val.csv")
    pd.testing.assert_frame_equal(a,b)
    final,_=s.train_common(factory,frame,root/"train_spectrograms",tmp_path/"final",manifest,
                            model_name="test_linear",stage="final",final_epochs=1)
    stats=s.evaluate_test_once(final,frame,root/"train_spectrograms",tmp_path/"final",unlock=True)
    assert stats["rows"]==int(frame.fold.eq(0).sum())
    report=s.export_run_evaluation(frame,tmp_path/"final")
    assert report["split"]=="test" and report["rows"]==stats["rows"]
    for name in ("summary.csv","per_class.csv","confusion_matrix.csv","confusion_matrix_normalized.csv",
                 "confusion_matrix.png","learning_curve.png","metrics.json"):
        assert (tmp_path/"final/evaluation"/name).is_file()
    with pytest.raises(FileExistsError):
        s.evaluate_test_once(final,frame,root/"train_spectrograms",tmp_path/"final",unlock=True)
    with pytest.raises(ValueError,match="manifest"):
        s.train_common(factory,mutated,root/"train_spectrograms",tmp_path/"changed",manifest,model_name="x")


def test_prediction_ids_and_quality_scope(demo,tmp_path):
    root,metadata=demo
    frame,_=s.freeze_or_load_split(metadata,tmp_path,create=True)
    val=frame[frame.fold.eq(1)]
    q=s.normalized_votes(val)
    preds=pd.DataFrame(q,columns=s.VOTE_COLUMNS)
    preds.insert(0,"label_id",val.label_id.to_numpy())
    assert abs(s.evaluate_predictions(val,preds.sample(frac=1,random_state=1))["mean_kl"])<1e-10
    with pytest.raises(ValueError): s.evaluate_predictions(val,preds.iloc[:-1])
    quality=s.signal_quality_audit(frame.head(2),root/"train_spectrograms")
    assert quality.error.isna().all() and (quality.invalid_fraction>0).all()
    with pytest.raises(FileNotFoundError): s.check_spec_files(frame,tmp_path/"missing")


def test_embedded_split_restore(demo,tmp_path):
    import base64,zlib
    _,metadata=demo
    _,manifest=s.freeze_or_load_split(metadata,tmp_path/"source",create=True)
    payload=base64.b64encode(zlib.compress((tmp_path/"source/train_folds.csv").read_bytes())).decode()
    s.restore_official_split(tmp_path/"restored",payload,manifest,manifest["fold_sha256"])
    s.freeze_or_load_split(metadata,tmp_path/"restored",expected_sha256=manifest["fold_sha256"])
    s.restore_official_split(tmp_path/"restored",payload,manifest,manifest["fold_sha256"])
    with pytest.raises(ValueError,match="checksum"):
        s.restore_official_split(tmp_path/"bad",payload,manifest,"wrong")
