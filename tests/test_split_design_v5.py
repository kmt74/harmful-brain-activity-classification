"""V5 constraints must catch conditional annotation shifts missed by class balance."""
import numpy as np
import pandas as pd
import pytest

from hms_eeg.split_design_v5 import constrained_v5_folds,validate_v5,design_system
from hms_eeg.constants import VOTE_COLUMNS


def fixture_metadata():
    rows=[]
    classes=("Seizure","LPD","GPD","LRDA","GRDA","Other")
    for patient in range(100):
        for k,name in enumerate(classes):
            votes=[0]*6;votes[k]=12 if patient%2 else 3
            rows.append(dict(label_id=len(rows),patient_id=patient,expert_consensus=name,
                             **dict(zip(VOTE_COLUMNS,votes))))
    return pd.DataFrame(rows)


def test_v5_patient_independence_and_class_conditional_votes():
    frame=fixture_metadata();frame["fold"]=constrained_v5_folds(frame)
    validate_v5(frame)
    assert frame.groupby("patient_id").fold.nunique().max()==1
    assert frame[frame.fold.eq(1)].patient_id.nunique()==10
    # Preserve all class counts, global high-vote frequency and patient memberships,
    # but shift high-vote labels from GPD to LPD within validation.
    bad=frame.copy();val=bad.fold.eq(1)
    high_gpd=bad.index[val&bad.expert_consensus.eq("GPD")&bad.gpd_vote.eq(12)][:3]
    low_lpd=bad.index[val&bad.expert_consensus.eq("LPD")&bad.lpd_vote.eq(3)][:3]
    bad.loc[high_gpd,"gpd_vote"]=3;bad.loc[low_lpd,"lpd_vote"]=12
    assert (bad[list(VOTE_COLUMNS)].sum(axis=1)>=10).sum()==(frame[list(VOTE_COLUMNS)].sum(axis=1)>=10).sum()
    with pytest.raises(ValueError,match="annotation"):
        validate_v5(bad)


def test_v5_metadata_system_is_order_independent_and_length_strata_exist():
    frame=fixture_metadata()
    one=design_system(frame);two=design_system(frame.sample(frac=1,random_state=9))
    assert np.array_equal(one[0],two[0])
    assert np.allclose(one[2],two[2])
    assert any(name.startswith("patients_rows_") for name in one[-1])
    assert any("squared_patient_mass" in name for name in one[-1])
