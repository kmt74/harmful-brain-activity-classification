"""Reaggregate checksum-verified v3 per-window checks onto v4 without rereading signals."""
import argparse
import json
from pathlib import Path
import sys
import time

import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from hms_eeg.shared_protocol import PROTOCOL,file_sha256,freeze_or_load_split,metadata_hash


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--data-root",type=Path,required=True)
    parser.add_argument("--source-audit",type=Path,required=True)
    parser.add_argument("--source-bundle",type=Path,default=ROOT/"artifacts/hms_shared_split_v3")
    parser.add_argument("--bundle-out",type=Path,default=ROOT/"artifacts/hms_shared_split_v4")
    parser.add_argument("--reports",type=Path,required=True)
    args=parser.parse_args();start=time.monotonic()
    old=json.loads((args.source_bundle/"signal_quality_status.json").read_text())
    old_manifest=json.loads((args.source_bundle/"split_manifest.json").read_text())
    provenance=json.loads((args.source_bundle/"data_provenance.json").read_text())
    if old["scope"]!="full" or old["structural_errors"]!=0 or file_sha256(args.source_audit)!=old["per_window_audit_sha256"]:
        raise ValueError("The cached window audit is incomplete, failed, or has a different checksum")
    if old_manifest["protocol"]["preprocess"]!=PROTOCOL["preprocess"]:
        raise ValueError("Changed preprocessing requires a fresh signal audit")
    if file_sha256(args.data_root/"train.csv")!=provenance["metadata_file_sha256"]:
        raise ValueError("Raw metadata changed since the source audit")
    metadata=pd.read_csv(args.data_root/"train.csv")
    if metadata_hash(metadata)!=old["metadata_sha256"]:
        raise ValueError("Cached audit uses different metadata")
    timestamp=args.source_audit.stat().st_mtime
    for spec_id in metadata.spectrogram_id.unique():
        path=args.data_root/"train_spectrograms"/f"{int(spec_id)}.parquet"
        if not path.is_file() or path.stat().st_mtime>timestamp:
            raise ValueError("A referenced spectrogram is missing or modified; run the full signal audit again")
    current=json.loads((args.bundle_out/"split_manifest.json").read_text())
    frame,manifest=freeze_or_load_split(metadata,args.bundle_out,expected_sha256=current["fold_sha256"])
    cached=pd.read_csv(args.source_audit)
    if cached.label_id.duplicated().any() or set(cached.label_id)!=set(frame.label_id) or cached.error.notna().any():
        raise ValueError("Cached windows do not cover all current label IDs exactly once")
    quality=cached.drop(columns="split").merge(frame[["label_id","split"]],on="label_id",validate="one_to_one")
    args.reports.mkdir(parents=True,exist_ok=True)
    path=args.reports/"signal_quality.csv"
    quality.to_csv(path,index=False,lineterminator="\n")
    quality.groupby("split").agg(rows=("label_id","size"),structural_errors=("error","count"),
        invalid_fraction_mean=("invalid_fraction","mean"),invalid_fraction_max=("invalid_fraction","max"),
        windows_with_empty_channel=("empty_channels",lambda x:int((x>0).sum())),
        windows_with_constant_channel=("constant_channels",lambda x:int((x>0).sum()))).to_csv(args.bundle_out/"signal_quality_summary.csv",lineterminator="\n")
    quality.assign(high_missing=quality.invalid_fraction.gt(.5),very_high_missing=quality.invalid_fraction.gt(.9)).groupby("split").agg(
        rows=("label_id","size"),over_50_percent_missing=("high_missing","sum"),over_90_percent_missing=("very_high_missing","sum")).to_csv(args.bundle_out/"missingness_audit.csv",lineterminator="\n")
    status={"scope":"full","checked_rows":len(quality),"total_rows":len(frame),"structural_errors":0,
        "metadata_sha256":metadata_hash(frame),"fold_sha256":manifest["fold_sha256"],"protocol_version":PROTOCOL["version"],
        "per_window_audit_sha256":file_sha256(path),"elapsed_seconds":round(time.monotonic()-start,2),"test_evaluated":False,
        "audit_mode":"reused_frozen_window_results_reaggregated_for_v4",
        "source_audit_sha256":old["per_window_audit_sha256"],"source_certificate_sha256":file_sha256(args.source_bundle/"signal_quality_status.json"),
        "source_protocol_version":old["protocol_version"],"source_audit_elapsed_seconds":old["elapsed_seconds"],
        "preprocess_unchanged":True,"referenced_files_not_newer_than_source_audit":True}
    (args.bundle_out/"signal_quality_status.json").write_text(json.dumps(status,indent=2),encoding="utf-8")
    provenance.update(date="2026-12-01",source="Same extracted competition data as v3; verified raw metadata and cached audit",
                      source_bundle="artifacts/hms_shared_split_v3",source_provenance_sha256=file_sha256(args.source_bundle/"data_provenance.json"))
    (args.bundle_out/"data_provenance.json").write_text(json.dumps(provenance,indent=2),encoding="utf-8")
    print(json.dumps(status,indent=2))


if __name__=="__main__":
    main()
