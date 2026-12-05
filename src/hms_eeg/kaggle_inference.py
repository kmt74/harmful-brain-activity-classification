"""Label-free HMS competition inference for Tien's saved Small CNN (v3/v4/v5/v6/v6-hybrid with compatible preprocessing)."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .constants import VOTE_COLUMNS
from .spectrogram_dataset import preprocess_spectrogram, make_dataloader
from .small_cnn import SmallCNN


def inference_file_hash(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def load_competition_model(run_dir, *, device="cpu"):
    """Use a completed saved model without changing its train split or weights."""
    run_dir=Path(run_dir)
    config=json.loads((run_dir/"config.json").read_text(encoding="utf-8"))
    if config.get("model_name")!="small_cnn" or not config.get("completed"):
        raise ValueError("Select a completed Small CNN run with config.json and saved weights")
    protocol=config["protocol"]
    expected_preprocess="time-grid-odd-2s;600s;LL,RL,LP,RP;log1p;q995;window-channel-zscore;invalid=0"
    if (protocol["preprocess"]!=expected_preprocess or protocol["input_shape"]!=[4,100,300]
            or protocol["class_order"]!=list(VOTE_COLUMNS)):
        raise ValueError("Saved preprocessing/input/class order is incompatible with this inference notebook")
    if config["stage"] not in {"development","final"}:
        raise ValueError("Unknown saved run stage")
    checkpoint="best.pt" if config["stage"]=="development" else "final.pt"
    if (run_dir/"artifact_manifest.json").is_file():
        entries=json.loads((run_dir/"artifact_manifest.json").read_text(encoding="utf-8"))["files"]
        for name in ("config.json",checkpoint):
            if name not in entries or inference_file_hash(run_dir/name)!=entries[name]["sha256"]:
                raise ValueError(f"Artifact checksum mismatch: {name}")
    model=SmallCNN().to(device)
    if hashlib.sha256(str(model).encode()).hexdigest()!=config["model_signature"]:
        raise ValueError("Saved model architecture differs from Small CNN")
    model.load_state_dict(torch.load(run_dir/checkpoint,map_location=device,weights_only=True),strict=True)
    return model.eval(),config,run_dir/checkpoint


class CompetitionSpectrogramDataset(Dataset):
    """One prediction per EEG; competition windows start at zero unless an offset is supplied."""
    def __init__(self,metadata,spec_dir):
        if metadata.empty or not {"eeg_id","spectrogram_id"}.issubset(metadata):
            raise ValueError("Competition test.csv requires nonempty eeg_id and spectrogram_id")
        if metadata.eeg_id.duplicated().any():
            raise ValueError("Competition inference requires one row per eeg_id")
        self.frame=metadata.reset_index(drop=True).copy()
        self.spec_dir=Path(spec_dir)
        for key in ("eeg_id","spectrogram_id"):
            values=pd.to_numeric(self.frame[key],errors="raise").to_numpy(float)
            if not np.isfinite(values).all() or (values<0).any() or (values!=np.floor(values)).any():
                raise ValueError(f"Invalid integer IDs: {key}")
    def __len__(self):
        return len(self.frame)
    def __getitem__(self,index):
        row=self.frame.iloc[index]
        spec=pd.read_parquet(self.spec_dir/f"{int(row.spectrogram_id)}.parquet")
        offset=float(row.get("spectrogram_label_offset_seconds",0.))
        inputs=preprocess_spectrogram(spec,offset)
        return {"inputs":torch.from_numpy(inputs),"eeg_id":int(row.eeg_id)}


@torch.no_grad()
def create_competition_submission(model,metadata,spec_dir,output,*,num_workers=0,batch_size=16):
    dataset=CompetitionSpectrogramDataset(metadata,spec_dir)
    loader=make_dataloader(dataset,batch_size=batch_size,num_workers=num_workers,shuffle=False)
    model.eval()
    device=next(model.parameters()).device
    ids,probabilities=[],[]
    for batch in loader:
        logits=model(batch["inputs"].to(device))
        if logits.shape!=(len(batch["eeg_id"]),6) or not torch.isfinite(logits).all():
            raise ValueError("Expected finite six-class logits")
        ids.extend(batch["eeg_id"].tolist())
        probabilities.append(logits.softmax(1).cpu().numpy())
    result=pd.DataFrame(np.concatenate(probabilities),columns=VOTE_COLUMNS)
    result.insert(0,"eeg_id",ids)
    result=metadata[["eeg_id"]].merge(result,on="eeg_id",validate="one_to_one",sort=False)
    p=result[list(VOTE_COLUMNS)].to_numpy()
    if not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(1),1.,atol=1e-5):
        raise ValueError("Invalid submission probabilities")
    output=Path(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    result.to_csv(output,index=False)
    return result
