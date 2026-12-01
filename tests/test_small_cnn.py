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
    monkeypatch.setattr(s,"kl_loss",original)
    resumed,resumed_config=s.train_common(SmallCNN,frame,root/"train_spectrograms",tmp_path/"resumed",manifest,
                                          resume=True,**kwargs)
    for key,value in full.state_dict().items():
        assert torch.equal(value,resumed.state_dict()[key]),key
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path/"full/history.csv"),pd.read_csv(tmp_path/"resumed/history.csv"))
    assert config["best_epoch"]==resumed_config["best_epoch"]
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path/"full/predictions_val.csv"),
                                  pd.read_csv(tmp_path/"resumed/predictions_val.csv"))
    before=s.file_sha256(tmp_path/"resumed/last.pt")
    s.train_common(SmallCNN,frame,root/"train_spectrograms",tmp_path/"resumed",manifest,resume=True,**kwargs)
    assert s.file_sha256(tmp_path/"resumed/last.pt")==before
    with pytest.raises(ValueError,match="seed"):
        s.train_common(SmallCNN,frame,root/"train_spectrograms",tmp_path/"resumed",manifest,
                       model_name="small_cnn",seed=43,resume=True)
    assert not list(tmp_path.rglob("predictions_test.csv"))
    report=s.export_run_evaluation(frame,tmp_path/"resumed")
    assert report["split"]=="val" and report["rows"]==int(frame.fold.eq(1).sum())
