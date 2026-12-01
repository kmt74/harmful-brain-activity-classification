"""Patient-level metadata constraints for the v4 train/validation/test design."""
import numpy as np
import pandas as pd

from .constants import CLASS_NAMES
from .targets import normalized_votes, consensus_indices


SPLIT_DESIGN = {"holdout_fraction": .1, "class_mass_relative_tolerance": .05,
                "class_patient_relative_tolerance": .2, "max_patient_class_share": .35,
                "solver_time_limit_seconds": 60}


def patient_design_features(frame):
    patients, group = np.unique(frame.patient_id.to_numpy(), return_inverse=True)
    hard = np.zeros((len(patients), 6))
    np.add.at(hard, group, np.eye(6)[consensus_indices(frame.expert_consensus)])
    q = normalized_votes(frame)
    agreement = q.max(axis=1)
    auxiliary = np.column_stack([q, frame.filter(regex="_vote$").sum(axis=1).to_numpy() >= 10,
                                 agreement < .6, (agreement >= .6) & (agreement < .9), agreement >= .9])
    summed = np.zeros((len(patients), auxiliary.shape[1]))
    np.add.at(summed, group, auxiliary)
    # rows, patients, hard class counts, patient-class presence, soft mass, vote/agreement strata
    features = np.column_stack([hard.sum(axis=1), np.ones(len(patients)), hard, hard > 0, summed])
    return patients, group, hard, features


def holdout_bounds(features, design):
    totals = features.sum(axis=0)
    target = totals * design["holdout_fraction"]
    low, high = target.copy(), target.copy()
    for j in range(len(target)):
        if j < 2:
            low[j], high[j] = np.floor(target[j]), np.ceil(target[j])
        else:
            tolerance = design["class_patient_relative_tolerance"] if 8 <= j < 14 else design["class_mass_relative_tolerance"]
            low[j], high[j] = target[j]*(1-tolerance), target[j]*(1+tolerance)
    # Integer rounding matters for small fixtures with three patients per holdout.
    class_floor = np.ceil(low[2:8]-1e-9)
    return low, high, design["max_patient_class_share"] * class_floor


def constrained_patient_folds(frame, *, seed=42, design=None):
    """Find a feasible design once; do not search by model/validation/test performance.

    Patients with too many segments in one class cannot satisfy the concentration cap
    in either holdout. They remain in training; this is an explicit selection limitation.
    Folds 2..9 are storage groups inside train, not eight extra validation results.
    """
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix
    from sklearn.model_selection import StratifiedGroupKFold

    design = dict(SPLIT_DESIGN if design is None else design)
    patients, group, hard, features = patient_design_features(frame)
    order = np.random.default_rng(seed).permutation(len(patients))
    patients, hard, features = patients[order], hard[order], features[order]
    low, high, cap = holdout_bounds(features, design)
    n = len(patients)
    rr, cc, vv, lower, upper = [], [], [], [], []

    def add(indices, values, lo, hi):
        row = len(lower)
        rr.extend([row]*len(indices)); cc.extend(indices); vv.extend(values)
        lower.append(lo); upper.append(hi)

    for i in range(n):
        add([i, n+i], [1., 1.], 0., 1.)
    for role in range(2):
        for j in range(features.shape[1]):
            ix = np.flatnonzero(features[:,j])
            add((ix+role*n).tolist(), features[ix,j].tolist(), low[j], high[j])
    allowed = (hard <= cap[None,:]+1e-9).all(axis=1)
    matrix = coo_matrix((vv,(rr,cc)),shape=(len(lower),2*n)).tocsc()
    result = milp(np.zeros(2*n), integrality=np.ones(2*n),
        bounds=Bounds(np.zeros(2*n),np.tile(allowed.astype(float),2)),
        constraints=LinearConstraint(matrix,np.array(lower),np.array(upper)),
        options={"time_limit": design["solver_time_limit_seconds"]})
    if result.x is None:
        raise ValueError("No feasible v4 split found within the fixed budget; review constraints centrally, never relax them per model")
    z = np.rint(result.x).astype(int)
    values = matrix @ z
    if (np.abs(result.x-z).max()>1e-5 or (values<np.array(lower)-1e-4).any()
            or (values>np.array(upper)+1e-4).any()):
        raise ValueError("Solver returned a split outside the declared constraints")
    roles = np.where(z[:n]>0,0,np.where(z[n:]>0,1,2))
    folds = frame.patient_id.map(dict(zip(patients,roles))).to_numpy()
    train_ix = np.flatnonzero(folds==2)
    train = frame.iloc[train_ix]
    splitter = StratifiedGroupKFold(8,shuffle=True,random_state=seed)
    for k,(_,ix) in enumerate(splitter.split(train,consensus_indices(train.expert_consensus),train.patient_id)):
        folds[train_ix[ix]] = k+2
    validate_holdout_design(frame.assign(fold=folds),design=design)
    return folds


def validate_holdout_design(frame, *, design=None):
    design = SPLIT_DESIGN if design is None else design
    patients, _, hard, features = patient_design_features(frame)
    low, high, _ = holdout_bounds(features, design)
    patient_fold = frame.groupby("patient_id").fold.agg(["first","nunique"]).reindex(patients)
    if patient_fold["nunique"].gt(1).any():
        raise ValueError("Patient leakage in split design")
    for role in (0,1):
        selected = patient_fold["first"].eq(role).to_numpy()
        actual = features[selected].sum(axis=0)
        if (actual < low-1e-4).any() or (actual > high+1e-4).any():
            raise ValueError(f"Holdout {role} violates v4 metadata balance constraints")
        if not selected.any() or (hard[selected].max(axis=0) > design["max_patient_class_share"]*actual[2:8]+1e-6).any():
            raise ValueError(f"Holdout {role} is dominated by one patient's class segments")


def patient_coverage_audit(frame):
    rows = []
    y = consensus_indices(frame.expert_consensus)
    for split, subset in frame.assign(class_index=y).groupby("split"):
        for k, name in enumerate(CLASS_NAMES):
            counts = subset[subset.class_index.eq(k)].groupby("patient_id").size().sort_values(ascending=False)
            total = int(counts.sum())
            rows.append({"split":split,"class":name,"rows":total,"patients":len(counts),
                "largest_patient_rows":int(counts.max()) if total else 0,
                "largest_patient_share":float(counts.max()/total) if total else 0.,
                "top3_patient_share":float(counts.head(3).sum()/total) if total else 0.,
                "effective_patients_by_segment_weight":float(total**2/(counts.astype(float)**2).sum()) if total else 0.})
    return pd.DataFrame(rows)
