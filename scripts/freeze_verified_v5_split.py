"""Freeze an independently validated v5 candidate; never overwrite an existing bundle."""
import argparse
import json
from pathlib import Path
import sys

import pandas as pd

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from hms_eeg.shared_protocol import freeze_or_load_split,file_sha256,split_audit,patient_coverage_audit
from hms_eeg.split_design_v5 import pairwise_distribution_audit


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--data-root",type=Path,required=True)
    parser.add_argument("--candidate",type=Path,required=True)
    parser.add_argument("--candidate-status",type=Path,required=True)
    parser.add_argument("--warmstart",type=Path,required=True)
    parser.add_argument("--bundle-out",type=Path,default=ROOT/"artifacts/hms_shared_split_v5")
    args=parser.parse_args()
    if args.bundle_out.exists():raise FileExistsError("Preserve the frozen bundle; select a new version centrally")
    status=json.loads(args.candidate_status.read_text())
    if status["status"]!="feasible" or file_sha256(args.candidate)!=status["fold_sha256"]:
        raise ValueError("Candidate is not a verified feasible mapping")
    frame,manifest=freeze_or_load_split(pd.read_csv(args.data_root/"train.csv"),args.bundle_out,create=True,existing_folds=args.candidate)
    pairwise=pairwise_distribution_audit(frame)
    if not pairwise.within_design_tolerance.all():raise ValueError("Pairwise metadata acceptance failed")
    for name,table in (("split_audit.csv",split_audit(frame)),("patient_coverage_audit.csv",patient_coverage_audit(frame)),
                       ("pairwise_design_acceptance.csv",pairwise)):
        table.to_csv(args.bundle_out/name,index=False,lineterminator="\n")
    status.update(candidate_only=False,metadata_constraints_passed=True,joint_distribution_equality_proven=False)
    (args.bundle_out/"split_design_status.json").write_text(json.dumps(status,indent=2),encoding="utf-8")
    (args.bundle_out/"design_warmstart_folds.csv").write_bytes(args.warmstart.read_bytes())
    (args.bundle_out/"metadata_audit.json").write_bytes((ROOT/"artifacts/hms_shared_split_v4/metadata_audit.json").read_bytes())
    print(json.dumps({"status":"frozen_metadata_constraints_passed","rows":len(frame),"mapping_sha256":manifest["fold_sha256"]},indent=2))


if __name__=="__main__":main()
