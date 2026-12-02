"""Prepare the real HMS split and inspect every spectrogram window without training.

Raw data and the large per-window audit stay outside Git. The shared bundle contains
only the ID-to-fold map, manifest, aggregate audits and provenance.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hms_eeg.shared_protocol import (PROTOCOL, file_sha256, freeze_or_load_split,
    metadata_hash, check_spec_files, split_audit, make_raw_tensor, normalize_spectrogram, patient_coverage_audit)


def audit_file(task):
    path, rows = task
    result = []
    try:
        spec = pd.read_parquet(path)
        file_error = None
    except Exception as exc:
        file_error = repr(exc)
    for row in rows:
        item = {"label_id": int(row["label_id"]), "split": row["split"], "error": file_error}
        if file_error is None:
            try:
                raw = make_raw_tensor(spec, float(row["spectrogram_label_offset_seconds"]))
                valid = np.isfinite(raw) & (raw >= 0)
                x = normalize_spectrogram(raw)
                item.update(invalid_fraction=float(1-valid.mean()),
                    empty_channels=int((valid.sum(axis=(1,2))==0).sum()),
                    constant_channels=int((x.std(axis=(1,2)) < 1e-6).sum()))
            except Exception as exc:
                item["error"] = repr(exc)
        result.append(item)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root",type=Path,required=True)
    parser.add_argument("--bundle-out",type=Path,default=ROOT/"artifacts/hms_shared_split_v5")
    parser.add_argument("--reports",type=Path,required=True)
    parser.add_argument("--archive",type=Path)
    parser.add_argument("--workers",type=int,default=4)
    args = parser.parse_args()
    args.reports.mkdir(parents=True,exist_ok=True)
    frame = pd.read_csv(args.data_root/"train.csv")
    check_spec_files(frame,args.data_root/"train_spectrograms")
    frame, manifest = freeze_or_load_split(frame,args.bundle_out,create=True)
    summary = split_audit(frame)
    summary.to_csv(args.bundle_out/"split_audit.csv",index=False)
    patient_coverage_audit(frame).to_csv(args.bundle_out/"patient_coverage_audit.csv",index=False)
    votes = frame[["seizure_vote","lpd_vote","gpd_vote","lrda_vote","grda_vote","other_vote"]].to_numpy(float)
    q = votes/votes.sum(axis=1,keepdims=True)
    metadata_audit = {"rows":len(frame),"patients":int(frame.patient_id.nunique()),
        "eeg_ids":int(frame.eeg_id.nunique()),"spectrogram_ids":int(frame.spectrogram_id.nunique()),
        "missing_metadata_cells":int(frame.drop(columns=["fold","split"]).isna().sum().sum()),
        "duplicate_label_ids":int(frame.label_id.duplicated().sum()),
        "rows_sharing_spec_and_offset":int(frame.duplicated(["spectrogram_id","spectrogram_label_offset_seconds"],keep=False).sum()),
        "consensus_counts":{str(k):int(v) for k,v in frame.expert_consensus.value_counts().items()},
        "votes_per_row_quantiles":{str(k):float(v) for k,v in pd.Series(votes.sum(axis=1)).quantile([0,.25,.5,.75,.9,.99,1]).items()},
        "agreement_max_q_quantiles":{str(k):float(v) for k,v in pd.Series(q.max(axis=1)).quantile([0,.25,.5,.75,.9,.99,1]).items()},
        "segments_per_patient":{str(k):float(v) for k,v in frame.groupby("patient_id").size().describe().items()},
        "test_evaluated":False}
    (args.bundle_out/"metadata_audit.json").write_text(json.dumps(metadata_audit,indent=2),encoding="utf-8")
    print(summary[["split","rows","patients","row_fraction","hard_max_abs_gap","soft_max_abs_gap"]].to_string(index=False),flush=True)
    for split, folds in (("train",range(2,10)),("val",[1]),("test",[0]),("train_pool",range(1,10))):
        frame.loc[frame.fold.isin(folds),["label_id","patient_id","eeg_id","spectrogram_id","fold"]].to_csv(
            args.reports/f"{split}_ids.csv",index=False)
    tasks = ((str(args.data_root/"train_spectrograms"/f"{int(spec_id)}.parquet"),
              group[["label_id","spectrogram_label_offset_seconds","split"]].to_dict("records"))
             for spec_id,group in frame.groupby("spectrogram_id",sort=True))
    start = time.monotonic()
    audit_path = args.reports/"signal_quality.csv"
    results, count = [], 0
    # Limit BLAS threads in spawned readers; this is CPU preprocessing, not GPU training.
    os.environ["OMP_NUM_THREADS"]="1"
    os.environ["MKL_NUM_THREADS"]="1"
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for n, batch in enumerate(pool.map(audit_file,tasks,chunksize=4),1):
            results.extend(batch)
            count += len(batch)
            if n % 500 == 0:
                print(json.dumps({"audited_spectrograms":n,"audited_windows":count,
                                  "elapsed_seconds":round(time.monotonic()-start)}),flush=True)
    quality = pd.DataFrame(results)
    quality.to_csv(audit_path,index=False)
    errors = int(quality.error.notna().sum())
    grouped = quality.groupby("split").agg(rows=("label_id","size"),structural_errors=("error","count"),
        invalid_fraction_mean=("invalid_fraction","mean"),invalid_fraction_max=("invalid_fraction","max"),
        windows_with_empty_channel=("empty_channels",lambda x:int((x>0).sum())),
        windows_with_constant_channel=("constant_channels",lambda x:int((x>0).sum())))
    grouped.to_csv(args.bundle_out/"signal_quality_summary.csv")
    quality.assign(high_missing=quality.invalid_fraction.gt(.5),very_high_missing=quality.invalid_fraction.gt(.9)).groupby("split").agg(
        rows=("label_id","size"),over_50_percent_missing=("high_missing","sum"),
        over_90_percent_missing=("very_high_missing","sum")).to_csv(args.bundle_out/"missingness_audit.csv")
    status = {"scope":"full","checked_rows":len(quality),"total_rows":len(frame),
              "structural_errors":errors,"metadata_sha256":metadata_hash(frame),
              "fold_sha256":manifest["fold_sha256"],"protocol_version":PROTOCOL["version"],
              "per_window_audit_sha256":file_sha256(audit_path),
              "elapsed_seconds":round(time.monotonic()-start,2),"test_evaluated":False}
    (args.bundle_out/"signal_quality_status.json").write_text(json.dumps(status,indent=2),encoding="utf-8")
    provenance = {"date":"2026-12-01","source":"Previously extracted HMS competition ZIP supplied in Downloads",
                  "metadata_file_sha256":file_sha256(args.data_root/"train.csv"),
                  "rows":len(frame),"patients":int(frame.patient_id.nunique()),
                  "eeg_ids":int(frame.eeg_id.nunique()),"spectrogram_ids":int(frame.spectrogram_id.nunique()),
                  "test_evaluated":False,"raw_data_committed":False}
    eeg_files={int(p.stem) for p in (args.data_root/"train_eegs").glob("*.parquet")}
    referenced_eegs=set(frame.eeg_id)
    provenance.update(eeg_files=len(eeg_files),unreferenced_eeg_files=len(eeg_files-referenced_eegs),
                      missing_referenced_eeg_files=len(referenced_eegs-eeg_files))
    if args.archive:
        with ZipFile(args.archive) as archive:
            entries=archive.infolist()
            provenance.update(archive_name=args.archive.name,archive_bytes=args.archive.stat().st_size,
                uncompressed_bytes=sum(i.file_size for i in entries),
                archive_top_dirs=dict(Counter(i.filename.split('/')[0] for i in entries)))
        print("Hashing original archive",flush=True)
        provenance["archive_sha256"]=file_sha256(args.archive)
    (args.bundle_out/"data_provenance.json").write_text(json.dumps(provenance,indent=2),encoding="utf-8")
    print(json.dumps(status,indent=2),flush=True)
    if len(quality)!=len(frame) or errors:
        raise RuntimeError("Full audit failed; inspect signal_quality.csv before releasing the shared split")


if __name__=="__main__":
    main()
