"""Regression checks for patient coverage, concentration and the old frozen mapping."""
import hashlib
from pathlib import Path

import pandas as pd
import pytest

from hms_eeg import shared_protocol as s
from hms_eeg.split_design import validate_holdout_design


def test_v4_rejects_concentration_even_with_matching_class_histograms(tmp_path):
    root=s.make_demo_data(tmp_path/"data")
    metadata=pd.read_csv(root/"train.csv")
    metadata=pd.concat([metadata.assign(label_id=metadata.label_id+i*len(metadata)) for i in range(3)],ignore_index=True)
    frame,_=s.freeze_or_load_split(metadata,tmp_path/"split",create=True)
    validate_holdout_design(frame)
    a,b,c=frame[frame.fold.eq(1)].patient_id.unique()
    # Move four GPD annotations onto one patient's segments, preserving holdout hard/soft
    # class marginals, patient-class presence, row counts, votes and agreement strata.
    source=list(frame.index[frame.fold.eq(1)&frame.patient_id.eq(b)&frame.expert_consensus.eq("GPD")][:2])
    source+=list(frame.index[frame.fold.eq(1)&frame.patient_id.eq(c)&frame.expert_consensus.eq("GPD")][:2])
    target=list(frame.index[frame.fold.eq(1)&frame.patient_id.eq(a)&frame.expert_consensus.eq("Seizure")][:2])
    target+=list(frame.index[frame.fold.eq(1)&frame.patient_id.eq(a)&frame.expert_consensus.eq("LPD")][:2])
    columns=["expert_consensus",*s.VOTE_COLUMNS]
    bad=frame.copy()
    for i,j in zip(source,target):
        bad.loc[[i,j],columns]=bad.loc[[j,i],columns].to_numpy()
    assert frame[frame.fold.eq(1)].expert_consensus.value_counts().sort_index().equals(bad[bad.fold.eq(1)].expert_consensus.value_counts().sort_index())
    audit=s.patient_coverage_audit(bad).set_index(["split","class"])
    assert audit.loc[("val","GPD"),"patients"]==3
    assert audit.loc[("val","GPD"),"largest_patient_share"]==pytest.approx(7/9)
    with pytest.raises(ValueError,match="dominated"):
        validate_holdout_design(bad)


def test_v4_split_is_order_independent_and_v3_artifact_stays_frozen(tmp_path):
    root=s.make_demo_data(tmp_path/"data")
    metadata=pd.read_csv(root/"train.csv")
    one,manifest=s.freeze_or_load_split(metadata,tmp_path/"one",create=True)
    two,second=s.freeze_or_load_split(metadata.sample(frac=1,random_state=91),tmp_path/"two",create=True)
    pd.testing.assert_frame_equal(one,two)
    assert manifest["fold_sha256"]==second["fold_sha256"]
    old=Path(__file__).resolve().parents[1]/"artifacts/hms_shared_split_v3/train_folds.csv"
    assert hashlib.sha256(old.read_bytes()).hexdigest()=="e07d3d907e5780b82e65096f855a94a9573b9aa2d6e9a6e56bce8a37ddf10fd5"
