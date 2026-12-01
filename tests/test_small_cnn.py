"""Small CNN forward/backward and epoch-level resume, without opening HMS test."""
import json

import numpy as np
import pandas as pd
import pytest
import torch

from hms_eeg.small_cnn import SmallCNN
from hms_eeg import shared_protocol as s

torch.set_num_threads(1)


@pytest.mark.parametrize("batch_size",[1,3])
def test_small_cnn_probabilistic_contract(batch_size):
    model=SmallCNN()
    logits=model(torch.randn(batch_size,4,100,300))
    assert logits.shape==(batch_size,6) and torch.isfinite(logits).all()
    q=torch.full((batch_size,6),1/6)
    s.kl_loss(logits,q).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert model.features[0].weight.grad.abs().sum()>0
    with pytest.raises(ValueError):model(torch.randn(2,3,100,300))


def test_small_cnn_state_roundtrip():
    model=SmallCNN().eval()
    inputs=torch.randn(2,4,100,300)
    fresh=SmallCNN().eval()
    fresh.load_state_dict(model.state_dict())
    with torch.no_grad():
        assert torch.equal(model(inputs),fresh(inputs))


def test_resume_matches_uninterrupted_training(tmp_path,monkeypatch):
    monkeypatch.setitem(s.PROTOCOL,"epochs",2)
    root=s.make_demo_data(tmp_path/"data")
    frame,manifest=s.freeze_or_load_split(pd.read_csv(root/"train.csv"),tmp_path/"split",create=True)
    kwargs={"model_name":"small_cnn","seed":42}
    full,config=s.train_common(SmallCNN,frame,root/"train_spectrograms",tmp_path/"full",manifest,**kwargs)
    original=s.kl_loss
    steps=int(np.ceil(frame.fold.isin(s.PROTOCOL["train_folds"]).sum()/16))
    calls=0
    def interrupted_loss(logits,q):
        nonlocal calls
        calls+=1
        if calls>steps:raise RuntimeError("Simulated session interruption")
        return original(logits,q)
    monkeypatch.setattr(s,"kl_loss",interrupted_loss)
    with pytest.raises(RuntimeError,match="interruption"):
        s.train_common(SmallCNN,frame,root/"train_spectrograms",tmp_path/"resumed",manifest,**kwargs)
    assert (tmp_path/"resumed/last.pt").is_file()
    assert json.loads((tmp_path/"resumed/run_status.json").read_text())["status"]=="failed"
    assert "Simulated session interruption" in (tmp_path/"resumed/run.log").read_text()
    # A failed epoch may have partially overwritten exports after last.pt was committed.
    (tmp_path/"resumed/best.pt").write_bytes(b"incomplete later export")
    (tmp_path/"resumed/history.csv").write_text("incomplete later export")
    monkeypatch.setattr(s,"kl_loss",original)
    resumed,resumed_config=s.train_common(SmallCNN,frame,root/"train_spectrograms",tmp_path/"resumed",manifest,
                                          resume=True,**kwargs)
    for key,value in full.state_dict().items():
        assert torch.equal(value,resumed.state_dict()[key]),key
    volatile=["epoch_seconds","validation_seconds"]
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path/"full/history.csv").drop(columns=volatile),
                                  pd.read_csv(tmp_path/"resumed/history.csv").drop(columns=volatile))
    assert config["best_epoch"]==resumed_config["best_epoch"]
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path/"full/predictions_val.csv"),
                                  pd.read_csv(tmp_path/"resumed/predictions_val.csv"))
    before=s.file_sha256(tmp_path/"resumed/last.pt")
    s.train_common(SmallCNN,frame,root/"train_spectrograms",tmp_path/"resumed",manifest,resume=True,**kwargs)
    assert s.file_sha256(tmp_path/"resumed/last.pt")==before
    # Simulate a hard stop between committing last.pt and refreshing its separate manifest.
    s.atomic_json(tmp_path/"resumed/run_status.json",{"status":"running"})
    stale=json.loads((tmp_path/"resumed/artifact_manifest.json").read_text())
    stale["files"]["last.pt"]["sha256"]="stale previous epoch hash"
    s.atomic_json(tmp_path/"resumed/artifact_manifest.json",stale)
    s.train_common(SmallCNN,frame,root/"train_spectrograms",tmp_path/"resumed",manifest,resume=True,**kwargs)
    assert s.file_sha256(tmp_path/"resumed/last.pt")==before
    with pytest.raises(ValueError,match="seed"):
        s.train_common(SmallCNN,frame,root/"train_spectrograms",tmp_path/"resumed",manifest,
                       model_name="small_cnn",seed=43,resume=True)
    assert not list(tmp_path.rglob("predictions_test.csv"))
    report=s.export_run_evaluation(frame,tmp_path/"resumed")
    assert report["split"]=="val" and report["rows"]==int(frame.fold.eq(1).sum())
    loaded,_,verification=s.verify_validation_reload(SmallCNN,frame,root/"train_spectrograms",tmp_path/"resumed")
    assert verification["status"]=="PASS" and verification["max_abs_probability_error"]<1e-7
    assert not loaded.training
    for key,value in resumed.state_dict().items():
        assert torch.equal(value,loaded.state_dict()[key])
    events=[json.loads(line) for line in (tmp_path/"resumed/events.jsonl").read_text().splitlines()]
    assert {"session_start","session_error","resume","epoch_complete","session_complete","weights_reload_verified","unclean_session_recovery"}.issubset({r["event"] for r in events})
    hashes=json.loads((tmp_path/"resumed/artifact_manifest.json").read_text())["files"]
    for name in ("run.log","events.jsonl","run_status.json","last.pt","best.pt","config.json","reload_verification.json","evaluation/summary.csv"):
        assert hashes[name]["sha256"]==s.file_sha256(tmp_path/"resumed"/name)
    # A damaged download must be rejected before weights are deserialized.
    (tmp_path/"resumed/best.pt").write_bytes(b"damaged download")
    with pytest.raises(ValueError,match="checksum"):
        s.load_trained_model(SmallCNN,tmp_path/"resumed")
