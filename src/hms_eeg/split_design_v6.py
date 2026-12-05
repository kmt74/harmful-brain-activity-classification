"""V6 90/5/5 metadata validator; membership is frozen centrally after signal balancing."""
import numpy as np
import pandas as pd
from .constants import VOTE_COLUMNS
from .targets import normalized_votes, consensus_indices
from .split_design import patient_design_features, holdout_bounds
from .split_design_v5 import DESIGN_V5

DESIGN_V6 = dict(DESIGN_V5, holdout_fraction=.05, class_patient_relative_tolerance=.6,
                patient_stratum_relative_tolerance=.5, solver_time_limit_seconds=120,
                solver_strategy="frozen-metadata-feasible;bounded-signal-balance;no-model-scores")

def design_system_v6(frame, design=None):
    design = dict(DESIGN_V6 if design is None else design)
    fraction = design["holdout_fraction"]
    patients, group, hard, features = patient_design_features(frame)
    low, high, cap = holdout_bounds(features, design)
    target = len(frame) * fraction
    low[0], high[0] = target * .995, target * 1.005
    matrices, lower, upper = [features], list(low), list(high)
    names = [f"marginal_{i}" for i in range(features.shape[1])]

    def add(vector, lo, hi, name):
        matrices.append(vector[:, None])
        lower.append(lo)
        upper.append(hi)
        names.append(name)

    q, y = normalized_votes(frame), consensus_indices(frame.expert_consensus)
    agreement = q.max(1)
    votes = frame[list(VOTE_COLUMNS)].sum(axis=1).to_numpy()
    annotation = np.column_stack([votes >= 10, agreement < .6,
                                  (agreement >= .6) & (agreement < .9), agreement >= .9, q])
    joint = np.zeros((len(patients), 6, annotation.shape[1]))
    np.add.at(joint, (group, y), annotation)
    summed = np.bincount(group, weights=agreement, minlength=len(patients))
    add(summed - (agreement.mean() - .005) * features[:, 0], 0, np.inf, "mean_agreement_lower")
    add(summed - (agreement.mean() + .005) * features[:, 0], -np.inf, 0, "mean_agreement_upper")
    for lo, hi in zip(design["patient_length_bins"][:-1], design["patient_length_bins"][1:]):
        vector = ((features[:, 0] > lo) & (features[:, 0] <= hi)).astype(float)
        goal = vector.sum() * fraction
        tolerance = design["patient_stratum_relative_tolerance"]
        add(vector, max(0, np.floor(goal * (1 - tolerance))), np.ceil(goal * (1 + tolerance)), f"patient_length_{lo}_{hi}")
    for cls in range(6):
        for col in range(annotation.shape[1]):
            proportion = joint[:, cls, col].sum() / hard[:, cls].sum()
            tolerance = .02 if col < 4 else .025
            add(joint[:, cls, col] - (proportion - tolerance) * hard[:, cls], 0, np.inf,
                f"class_{cls}_annotation_{col}_lower")
            add(joint[:, cls, col] - (proportion + tolerance) * hard[:, cls], -np.inf, 0,
                f"class_{cls}_annotation_{col}_upper")
        # Fixed effective-patient target 10 for real HMS, not scaled down at 5%.
        minimum_class_rows = np.ceil(low[2 + cls] - 1e-9)
        add(hard[:, cls] ** 2, 0, minimum_class_rows ** 2 / 10, f"class_{cls}_effective_patients")
    return patients, hard, np.column_stack(matrices), np.array(lower), np.array(upper), cap, names, design


def validate_v6(frame, *, design=None):
    patients, _, features, lower, upper, cap, names, _ = design_system_v6(frame, design)
    grouped = frame.groupby("patient_id").fold.agg(["first", "nunique"]).reindex(patients)
    if grouped["nunique"].gt(1).any():
        raise ValueError("Patient leakage")
    for holdout in (0, 1):
        actual = features[grouped["first"].eq(holdout).to_numpy()].sum(0)
        failures = (actual < lower - 1e-4) | (actual > upper + 1e-4)
        if failures.any():
            raise ValueError(f"V6 holdout {holdout} violates {np.array(names)[failures].tolist()}")
