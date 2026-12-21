"""Coordinator only: metadata-based CV mapping, never train/reroll by scores."""
import argparse
import base64
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import zlib

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from hms_eeg.phase2_support import nested_patient_mapping
from hms_eeg.shared_protocol import metadata_hash
import pandas as pd


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--csv",required=True)
    args=parser.parse_args()
    frame=pd.read_csv(args.csv)
    mapping=nested_patient_mapping(frame)
    patients=mapping.drop(columns=["label_id","eeg_id","spectrogram_id"]).drop_duplicates().sort_values("patient_id")
    payload=patients.to_csv(index=False,lineterminator="\n").encode()
    root=ROOT/"artifacts/hms_phase2";root.mkdir(exist_ok=True)
    target=root/"nested_patient_folds.csv"
    if target.exists() and target.read_bytes().replace(b"\r\n",b"\n")!=payload:
        raise ValueError("A different mapping is already frozen. Do not overwrite it.")
    target.write_bytes(payload)
    manifest={"metadata_sha256":metadata_hash(frame),"patient_mapping_sha256":hashlib.sha256(payload).hexdigest(),
        "row_mapping_sha256":hashlib.sha256(mapping.to_csv(index=False,lineterminator="\n").encode()).hexdigest(),
        "patients":len(patients),"rows":len(frame),"seed":42,"outer_folds":5,"inner_folds_per_outer":10,
        "sklearn_version":importlib.metadata.version("scikit-learn"),"selection":"metadata only; no model scores; no reroll"}
    (root/"nested_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    source='# Frozen metadata-only CV mapping; generated once, never by model scores.\n'
    source+='FROZEN_CV_MANIFEST = '+repr(manifest)+'\n'
    source+='FROZEN_CV_ZLIB = '+repr(base64.b64encode(zlib.compress(payload,9)).decode())+'\n'
    (ROOT/"src/hms_eeg/phase2_cv.py").write_text(source,encoding="utf-8")
    print(json.dumps(manifest,indent=2))


if __name__=="__main__":main()
