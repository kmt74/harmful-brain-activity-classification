"""Extract descriptive input features and exact-window hashes for every HMS label.

These are audit features, not a replacement for the shared model input. All per-row
signals/features stay under runs/. Test labels are never used to fit a predictor.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from hms_eeg.shared_protocol import file_sha256,metadata_hash
from hms_eeg.spectrogram_dataset import make_raw_tensor,normalize_spectrogram,REGIONS

BANDS=(("delta",.5,4.),("theta",4.,8.),("alpha",8.,13.),("beta_low",13.,20.01))


def extract_file(task):
    path,rows=task
    table=pd.read_parquet(path)
    columns=sorted([c for c in table if c.startswith("LL_")],key=lambda c:float(c.split("_")[1]))
    freqs=np.array([float(c.split("_")[1]) for c in columns])
    results=[]
    for row in rows:
        raw=make_raw_tensor(table,row["spectrogram_label_offset_seconds"])
        valid=np.isfinite(raw)&(raw>=0)
        x=normalize_spectrogram(raw)
        item={"label_id":row["label_id"],"normalized_sha256":hashlib.sha256(x.astype("<f4").tobytes()).hexdigest(),
              "raw_sha256":hashlib.sha256(np.where(valid,raw,np.float32(-1)).astype("<f4").tobytes()).hexdigest()}
        for c,region in enumerate(REGIONS):
            values=np.log1p(raw[c][valid[c]])
            item.update({f"{region}_missing":float(1-valid[c].mean()),
                         f"{region}_raw_log_mean":float(values.mean()) if len(values) else 0.,
                         f"{region}_raw_log_std":float(values.std()) if len(values) else 0.,
                         f"{region}_temporal_change":float(np.abs(np.diff(x[c],axis=1)).mean())})
            for band,lo,hi in BANDS:
                band_values=x[c,(freqs>=lo)&(freqs<hi)]
                item[f"{region}_{band}_mean"]=float(band_values.mean())
                item[f"{region}_{band}_std"]=float(band_values.std())
        results.append(item)
    return results


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--data-root",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    destination=args.output/"window_features.parquet"
    if destination.exists():
        raise FileExistsError("Preserve the previous audit cache; choose a new --output")
    frame=pd.read_csv(args.data_root/"train.csv").sort_values("label_id")
    tasks=((str(args.data_root/"train_spectrograms"/f"{int(spec_id)}.parquet"),
            group[["label_id","spectrogram_label_offset_seconds"]].to_dict("records"))
           for spec_id,group in frame.groupby("spectrogram_id",sort=True))
    start=time.monotonic();results=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for n,batch in enumerate(pool.map(extract_file,tasks,chunksize=4),1):
            results.extend(batch)
            if n%500==0:
                print(json.dumps({"files":n,"windows":len(results),"seconds":round(time.monotonic()-start)}),flush=True)
    features=pd.DataFrame(results).sort_values("label_id")
    assert len(features)==len(frame) and set(features.label_id)==set(frame.label_id) and not features.label_id.duplicated().any()
    assert np.isfinite(features.drop(columns=["label_id","raw_sha256","normalized_sha256"]).to_numpy()).all()
    features.to_parquet(destination,index=False)
    status={"scope":"all_windows","rows":len(features),"files":int(frame.spectrogram_id.nunique()),
            "metadata_sha256":metadata_hash(frame),"feature_file_sha256":file_sha256(destination),
            "extractor_sha256":file_sha256(__file__),"seconds":round(time.monotonic()-start,2),
            "preprocess":"shared v4 unchanged","bands_hz":BANDS,"workers":args.workers,
            "feature_dimensions":len(features.columns)-3,"test_model_evaluated":False}
    (args.output/"feature_status.json").write_text(json.dumps(status,indent=2),encoding="utf-8")
    print(json.dumps(status,indent=2),flush=True)


if __name__=="__main__":
    main()
