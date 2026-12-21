"""Actual metadata/EEG checks and EDA; forbids model/optimizer construction."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
os.environ.setdefault("MPLBACKEND","Agg")
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
import pandas as pd
import torch
from hms_eeg import shared_protocol as shared
from hms_eeg import phase2_support as p2
from hms_eeg.phase2_cv import FROZEN_CV_MANIFEST


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--data-root",required=True)
    parser.add_argument("--output",default="reports/phase2_release/data_audit")
    parser.add_argument("--raw-samples",type=int,default=200)
    args=parser.parse_args();root=Path(args.data_root);output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    def forbid(*a,**k):raise AssertionError("No neural model or optimizer in this audit")
    torch.nn.Module.__init__=forbid;torch.optim.AdamW.__init__=forbid
    metadata=pd.read_csv(root/"train.csv")
    mapping=pd.read_csv(ROOT/"artifacts/hms_competition_v7/train_folds.csv")
    frame=metadata.merge(mapping,on="label_id",validate="one_to_one")
    frame["split"]=frame.fold.eq(1).map({True:"val",False:"train"})
    p2.configure_phase2("b3_kl_control")
    shared.assert_split_integrity(frame)
    p2.phase2_eda(frame,root,output,scan_raw=True,max_raw_windows=args.raw_samples)
    nested=p2.nested_patient_mapping(metadata)
    rows=[]
    for fold in range(5):
        joined=metadata.merge(nested[["label_id","outer_fold",f"inner_for_outer_{fold}"]],on="label_id",validate="one_to_one")
        fit=joined[joined.outer_fold.ne(fold)].copy();holdout=joined[joined.outer_fold.eq(fold)]
        fit["fold"]=fit[f"inner_for_outer_{fold}"]
        shared.assert_split_integrity(fit)
        overlap=len(set(fit.patient_id)&set(holdout.patient_id))
        if overlap:raise ValueError("Outer leakage")
        rows.append({"outer_fold":fold,"outer_rows":len(holdout),"outer_patients":holdout.patient_id.nunique(),
            "outer_train_rows":len(fit),"inner_train_rows":int(fit.fold.ne(1).sum()),
            "inner_val_rows":int(fit.fold.eq(1).sum()),"patient_overlap":overlap,
            "outer_consensus_classes":holdout.expert_consensus.nunique(),
            "inner_val_consensus_classes":fit.loc[fit.fold.eq(1),"expert_consensus"].nunique()})
    pd.DataFrame(rows).to_csv(output/"nested_cv_audit.csv",index=False)
    evidence={"status":"PASS","metadata_rows":len(metadata),"patients":int(metadata.patient_id.nunique()),
        "metadata_sha256":shared.metadata_hash(metadata),"development_split_sha256":shared.fold_mapping_hash(frame),
        "nested_cv":FROZEN_CV_MANIFEST,"raw_windows_checked":args.raw_samples,
        "full_raw_quality_scan":False,"neural_model_construction_forbidden":True,"neural_training_run":False}
    (output/"verification.json").write_text(json.dumps(evidence,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(evidence,indent=2))


if __name__=="__main__":main()
