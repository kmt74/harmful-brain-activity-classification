"""Check a 90/5/5 patient split, retaining the previously selected 5% test.

Candidate only: no model, no notebook/protocol mutation, no production split freeze.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import highspy
import numpy as np
import pandas as pd
from scipy.sparse import csc_matrix, block_diag, vstack, hstack, eye

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from check_test5_feasibility import system, SHA
from check_data_pipeline import signal_distances
from hms_eeg.shared_protocol import freeze_or_load_split, file_sha256
from hms_eeg.split_design_v5 import pairwise_distribution_audit
from hms_eeg.targets import consensus_indices
from hms_eeg.constants import CLASS_NAMES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--test-candidate", type=Path, required=True)
    parser.add_argument("--feature-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=120)
    parser.add_argument("--joint", action="store_true", help="Select both holdouts simultaneously using metadata only")
    parser.add_argument("--relax-auxiliary", action="store_true", help="Sensitivity: patient-class counts +/-60%%; record-length strata +/-50%%; primary label/annotation and effective-patient constraints unchanged")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a new output; preserve prior experiments")
    args.output.mkdir(parents=True)
    frame, manifest = freeze_or_load_split(pd.read_csv(args.data_root / "train.csv"),
        ROOT / "artifacts/hms_shared_split_v5", expected_sha256=SHA)
    candidate = pd.read_csv(args.test_candidate)
    assert candidate.label_id.is_unique and set(candidate.label_id) == set(frame.label_id)
    assert len(frame[["label_id", "patient_id"]].merge(candidate, on=["label_id", "patient_id"], validate="one_to_one")) == len(frame)
    assert candidate.groupby("patient_id").split.nunique().eq(1).all()
    test_ids = set(candidate.loc[candidate.split.eq("test"), "patient_id"])
    overrides = {"class_patient_relative_tolerance": .6, "patient_stratum_relative_tolerance": .5} if args.relax_auxiliary else None
    patients, hard, matrix, lower, upper, cap, names, design = system(frame, overrides)
    test_mask = np.isin(patients, list(test_ids))
    test_totals = matrix[test_mask].sum(0)
    assert (test_totals >= lower - 1e-4).all() and (test_totals <= upper + 1e-4).all()
    allowed = ((np.ones(len(patients), dtype=bool) if args.joint else ~test_mask)
               & (hard <= cap[None, :] + 1e-9).all(axis=1))
    scales = np.maximum(abs(matrix).max(0), 1.)
    sparse = csc_matrix((matrix / scales).T)
    solver_lower, solver_upper = lower / scales, upper / scales
    if args.joint:
        sparse = vstack([block_diag([sparse, sparse]), hstack([eye(len(patients)), eye(len(patients))])], format="csc")
        solver_lower = np.r_[solver_lower, solver_lower, np.zeros(len(patients))]
        solver_upper = np.r_[solver_upper, solver_upper, np.ones(len(patients))]
        allowed = np.tile(allowed, 2)
    h = highspy.Highs()
    for name, value in (("time_limit", args.seconds), ("threads", 4), ("random_seed", 42),
                        ("log_to_console", False), ("mip_max_improving_sols", 1)):
        h.setOptionValue(name, value)
    h.setOptionValue("log_file", str(args.output / "validation_solver.log"))
    lp = highspy.HighsLp()
    lp.num_col_, lp.num_row_ = sparse.shape[1], sparse.shape[0]
    lp.col_cost_, lp.col_lower_, lp.col_upper_ = np.zeros(len(allowed)), np.zeros(len(allowed)), allowed.astype(float)
    lp.row_lower_, lp.row_upper_ = solver_lower, solver_upper
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = sparse.indptr.astype(np.int32)
    lp.a_matrix_.index_, lp.a_matrix_.value_ = sparse.indices.astype(np.int32), sparse.data
    lp.integrality_ = [highspy.HighsVarType.kInteger] * len(allowed)
    h.passModel(lp)
    print(json.dumps({"phase": "metadata_solver", "training": False, "joint": args.joint,
                      "test_patients_locked": 0 if args.joint else len(test_ids),
                      "eligible_validation_patients": int(allowed.sum()), "seconds_budget": args.seconds}), flush=True)
    start = time.monotonic()
    h.run()
    summary = {"mode": "checks_only_no_model_training", "solver_status": h.modelStatusToString(h.getModelStatus()),
               "solver_seconds": time.monotonic() - start, "feasible_found": False,
               "official_v5_mapping_changed": False, "test_candidate_sha256": file_sha256(args.test_candidate),
               "metadata_sha256": manifest["metadata_sha256"], "solver_version": h.version(),
               "criteria": design, "constraints_per_holdout": len(lower)}
    summary.update(joint_selection=args.joint, actual_solver_budget_seconds=args.seconds,
                   relaxed_auxiliary_patient_counts=args.relax_auxiliary)
    if h.getInfo().primal_solution_status == highspy.kSolutionStatusFeasible:
        values = np.asarray(h.getSolution().col_value)
        z = np.rint(values).astype(int)
        assert np.max(abs(z - values)) < 1e-5
        if args.joint:
            assert not ((z[:len(patients)] == 1) & (z[len(patients):] == 1)).any()
            test_mask, z = z[:len(patients)] == 1, z[len(patients):]
            test_totals = matrix[test_mask].sum(0)
            assert (test_totals >= lower - 1e-4).all() and (test_totals <= upper + 1e-4).all()
            values = values[len(patients):]
        assert np.max(abs(z - values)) < 1e-5 and not (test_mask & (z == 1)).any()
        val_totals = matrix[z == 1].sum(0)
        assert (val_totals >= lower - 1e-4).all() and (val_totals <= upper + 1e-4).all()
        pd.DataFrame({"constraint": names, "test_value": test_totals, "val_value": val_totals,
                      "lower": lower, "upper": upper}).to_csv(args.output / "constraint_checks.csv", index=False)
        membership = np.where(test_mask, 0, np.where(z == 1, 1, 2))
        frame["fold"] = frame.patient_id.map(dict(zip(patients, membership)))
        frame["split"] = frame.fold.map({0: "test", 1: "val", 2: "train"})
        for key in ("patient_id", "eeg_id", "spectrogram_id"):
            assert frame.groupby(key).split.nunique().eq(1).all()
        mapping = frame[["label_id", "patient_id", "split"]].sort_values("label_id")
        mapping.to_csv(args.output / "candidate_mapping.csv", index=False, lineterminator="\n")
        pairwise = pairwise_distribution_audit(frame)
        pairwise.to_csv(args.output / "pairwise_checks.csv", index=False)
        assert pairwise.within_design_tolerance.all()
        coverage = []
        frame["class_index"] = consensus_indices(frame.expert_consensus)
        for split, part in frame.groupby("split"):
            for cls, name in enumerate(CLASS_NAMES):
                sub = part[part.class_index.eq(cls)]
                counts = sub.groupby("patient_id").size()
                assert len(sub) > 0
                coverage.append({"split": split, "class": name, "rows": len(sub), "patients": len(counts),
                                 "largest_patient_share": float(counts.max() / counts.sum()),
                                 "effective_patients_by_segment_weight": float(counts.sum() ** 2 / (counts.astype(float) ** 2).sum())})
        pd.DataFrame(coverage).to_csv(args.output / "class_coverage.csv", index=False)
        status = json.loads((args.feature_cache.parent / "feature_status.json").read_text(encoding="utf-8"))
        assert status["metadata_sha256"] == manifest["metadata_sha256"]
        assert file_sha256(args.feature_cache) == status["feature_file_sha256"]
        features = pd.read_parquet(args.feature_cache)
        assert features.label_id.is_unique and set(features.label_id) == set(frame.label_id)
        joined = frame.merge(features, on="label_id", validate="one_to_one")
        duplicates = {}
        for key in ("raw_sha256", "normalized_sha256"):
            duplicates[key] = int(joined.groupby(key).split.nunique().gt(1).sum())
            assert duplicates[key] == 0
        columns = [c for c in features if c not in ("label_id", "raw_sha256", "normalized_sha256")]
        distances = signal_distances(joined, columns)
        distances.to_csv(args.output / "signal_distances.csv", index=False)
        v5 = pd.read_csv(ROOT / "artifacts/hms_shared_split_v5/train_folds.csv")
        exposure = mapping.merge(v5, on="label_id", validate="one_to_one")
        exposure = exposure[exposure.split.eq("test")]
        summary.update(feasible_found=True, candidate_only=True,
            candidate_mapping_sha256=file_sha256(args.output / "candidate_mapping.csv"),
            splits={s: {"rows": len(d), "patients": int(d.patient_id.nunique()), "fraction": len(d) / len(frame)}
                    for s, d in frame.groupby("split")},
            metadata_pairwise_criteria_passed=int(pairwise.within_design_tolerance.sum()),
            max_hard_gap_pp=float(pairwise.loc[pairwise.statistic.eq("hard"), "max_gap_pp"].max()),
            max_soft_gap_pp=float(pairwise.loc[pairwise.statistic.eq("soft"), "max_gap_pp"].max()),
            cross_split_exact_hash_duplicates=duplicates,
            signal_comparisons=len(distances), signal_abs_smd_median=float(distances.smd.abs().median()),
            signal_abs_smd_max=float(distances.smd.abs().max()),
            signal_abs_smd_above_point2=int(distances.smd.abs().gt(.2).sum()),
            candidate_test_patients_previously_in_v5_train=int(exposure.loc[exposure.fold.ge(2), "patient_id"].nunique()),
            candidate_test_patients_previously_in_v5_val=int(exposure.loc[exposure.fold.eq(1), "patient_id"].nunique()),
            joint_distribution_equality_proven=False, overfitting_prevented=False)
    else:
        summary["infeasibility_proven"] = h.getModelStatus() == highspy.HighsModelStatus.kInfeasible
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
