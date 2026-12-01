import copy
import hashlib
import json

import numpy as np
import pandas as pd
import pytest
import torch

from hms_eeg.small_cnn import SmallCNN
from hms_eeg import shared_protocol as s
from hms_eeg.kaggle_inference import CompetitionSpectrogramDataset,create_competition_submission,load_competition_model

torch.set_num_threads(1)


def test_label_free_submission_preserves_ids_and_portable_v3_v4_weights(tmp_path):
    root=s.make_demo_data(tmp_path/"data")
    meta=pd.read_csv(root/"train.csv").drop_duplicates("eeg_id")[["eeg_id","spectrogram_id"]].head(3).iloc[::-1]
    model=SmallCNN().eval()
    run=tmp_path/"run";run.mkdir()
    torch.save(model.state_dict(),run/"best.pt")
    cfg={"model_name":"small_cnn","stage":"development","completed":True,"protocol":copy.deepcopy(s.PROTOCOL),
         "model_signature":hashlib.sha256(str(model).encode()).hexdigest()}
    for version in (s.PROTOCOL["version"],"hms-shared-v3-balanced-test10"):
        cfg["protocol"]["version"]=version
        (run/"config.json").write_text(json.dumps(cfg))
        fresh,_,_=load_competition_model(run)
        result=create_competition_submission(fresh,meta,root/"train_spectrograms",tmp_path/"submission.csv")
        assert result.eeg_id.tolist()==meta.eeg_id.tolist()
        assert list(result)==["eeg_id",*s.VOTE_COLUMNS]
        assert np.allclose(result[list(s.VOTE_COLUMNS)].sum(1),1.)
        assert np.isfinite(result[list(s.VOTE_COLUMNS)].to_numpy()).all()
    with pytest.raises(ValueError,match="one row"):
        CompetitionSpectrogramDataset(pd.concat([meta,meta]),root/"train_spectrograms")
    cfg["protocol"]["class_order"]=list(reversed(s.VOTE_COLUMNS))
    (run/"config.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError,match="incompatible"):
        load_competition_model(run)
