"""Metadata-only feasibility experiment for ONE 5% holdout; no official split changes.

Try a subset of the still-unseen v5 test first. If that is not solved, try the
whole dataset and clearly flag that old checkpoints must not be used on it.
All criteria are fixed before solving; no model scores select a membership.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import highspy
import numpy as np
import pandas as pd
from scipy.sparse import csc_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hms_eeg.constants import CLASS_NAMES, VOTE_COLUMNS
from hms_eeg.targets import normalized_votes, consensus_indices
from hms_eeg.shared_protocol import freeze_or_load_split, file_sha256
from hms_eeg.split_design import patient_design_features, holdout_bounds
from hms_eeg.split_design_v5 import DESIGN_V5

SHA = "097411c9163abb124ac8257d9955e3c895ba97d469c08ade2f1d84f6f082eb0c"


def system(frame, design_override=None):
    design = dict(DESIGN_V5, holdout_fraction=.05)
    if design_override:
        design.update(design_override)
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


def solve(frame, output, budget, pool):
    patients, hard, matrix, lower, upper, cap, names, design = system(frame)
    candidates = (hard <= cap[None, :] + 1e-9).all(axis=1)
    if pool == "existing_v5_test":
        candidates &= np.isin(patients, frame.loc[frame.fold.eq(0), "patient_id"].unique())
    scales = np.maximum(abs(matrix).max(axis=0), 1.)
    sparse = csc_matrix((matrix / scales).T)
    h = highspy.Highs()
    for key, value in (("time_limit", budget), ("threads", 4), ("random_seed", 42),
                       ("log_to_console", False), ("mip_max_improving_sols", 1)):
        h.setOptionValue(key, value)
    h.setOptionValue("log_file", str(output / f"{pool}.log"))
    lp = highspy.HighsLp()
    lp.num_col_, lp.num_row_ = len(patients), matrix.shape[1]
    lp.col_cost_ = np.zeros(len(patients))
    lp.col_lower_, lp.col_upper_ = np.zeros(len(patients)), candidates.astype(float)
    lp.row_lower_, lp.row_upper_ = lower / scales, upper / scales
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = sparse.indptr.astype(np.int32)
    lp.a_matrix_.index_, lp.a_matrix_.value_ = sparse.indices.astype(np.int32), sparse.data
    lp.integrality_ = [highspy.HighsVarType.kInteger] * len(patients)
    h.passModel(lp)
    print(json.dumps({"phase": "solve", "pool": pool, "eligible_patients": int(candidates.sum()),
                      "constraints": matrix.shape[1], "seconds_budget": budget}), flush=True)
    start = time.monotonic()
    h.run()
    status = {"pool": pool, "solver_status": h.modelStatusToString(h.getModelStatus()),
              "seconds": time.monotonic() - start, "design": design, "constraints": matrix.shape[1],
              "official_mapping_changed": False, "model_trained": False}
    if h.getInfo().primal_solution_status != highspy.kSolutionStatusFeasible:
        status["feasible_found"] = False
        status["infeasibility_proven"] = h.getModelStatus() == highspy.HighsModelStatus.kInfeasible
        return status
    values = np.asarray(h.getSolution().col_value)
    membership = np.rint(values).astype(int)
    assert np.abs(values - membership).max() < 1e-5
    totals = matrix[membership == 1].sum(0)
    assert (totals >= lower - 1e-4).all() and (totals <= upper + 1e-4).all()
    checked = pd.DataFrame({"constraint": names, "value": totals, "lower": lower, "upper": upper})
    checked.to_csv(output / f"{pool}_constraint_checks.csv", index=False)
    selected = frame.patient_id.isin(patients[membership == 1])
    candidate = frame[["label_id", "patient_id"]].assign(split=np.where(selected, "test", "development"))
    candidate.to_csv(output / f"{pool}_candidate.csv", index=False)
    assert candidate.groupby("patient_id").split.nunique().eq(1).all()
    for key in ("eeg_id", "spectrogram_id"):
        assert not (set(frame.loc[selected, key]) & set(frame.loc[~selected, key]))
    q, y = normalized_votes(frame), consensus_indices(frame.expert_consensus)
    coverage = []
    for cls, name in enumerate(CLASS_NAMES):
        sub = frame[selected & (y == cls)]
        counts = sub.groupby("patient_id").size()
        coverage.append({"class": name, "rows": len(sub), "patients": len(counts),
                         "effective_patients": float(counts.sum() ** 2 / (counts.astype(float) ** 2).sum()),
                         "largest_patient_share": float(counts.max() / counts.sum())})
    pd.DataFrame(coverage).to_csv(output / f"{pool}_coverage.csv", index=False)
    fraction_test = np.bincount(y[selected], minlength=6) / selected.sum()
    fraction_dev = np.bincount(y[~selected], minlength=6) / (~selected).sum()
    status.update(feasible_found=True, test_rows=int(selected.sum()), test_patients=int(frame.loc[selected, "patient_id"].nunique()),
                  development_rows=int((~selected).sum()), development_patients=int(frame.loc[~selected, "patient_id"].nunique()),
                  test_fraction=float(selected.mean()), class_coverage=coverage,
                  max_hard_gap_test_vs_development_pp=float(abs(fraction_test - fraction_dev).max() * 100),
                  max_soft_gap_test_vs_development_pp=float(abs(q[selected].mean(0) - q[~selected].mean(0)).max() * 100),
                  old_v5_training_patients_in_candidate_test=int(frame.loc[selected & frame.fold.ne(0), "patient_id"].nunique()),
                  metadata_only_candidate=True, joint_distribution_equality_proven=False)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds-per-pool", type=float, default=120)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Preserve previous feasibility experiments")
    args.output.mkdir(parents=True)
    frame, _ = freeze_or_load_split(pd.read_csv(args.data_root / "train.csv"), ROOT / "artifacts/hms_shared_split_v5",
                                   expected_sha256=SHA)
    results = []
    for pool in ("existing_v5_test", "all_patients"):
        status = solve(frame, args.output, args.seconds_per_pool, pool)
        results.append(status)
        (args.output / "feasibility.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(json.dumps(status), flush=True)
        if status["feasible_found"]:
            break


if __name__ == "__main__":
    main()
