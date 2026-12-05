"""Bounded patient swaps: keep 90/5/5 metadata constraints, reduce signal imbalance.

Selection uses declared signal descriptors, never model predictions or test scores.
This creates an intentionally balanced internal split, not an external validation set.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from check_test5_feasibility import system
from check_data_pipeline import signal_distances
from hms_eeg.shared_protocol import file_sha256, metadata_hash
from hms_eeg.targets import consensus_indices
from hms_eeg.split_design_v5 import pairwise_distribution_audit


def moments(frame, patients, columns):
    """Per-patient sums, squared sums, counts for segment and patient-median units."""
    sums, squares, counts = [], [], []
    for unit in ("segment", "patient_median"):
        for cls in range(-1, 6):
            part = frame if cls == -1 else frame[frame.class_index.eq(cls)]
            values = part[["patient_id", *columns]] if unit == "segment" else part.groupby("patient_id")[columns].median().reset_index()
            grouped = values.groupby("patient_id")
            s = grouped[columns].sum().reindex(patients, fill_value=0).to_numpy()
            sq = values.copy()
            sq[columns] = sq[columns] ** 2
            sq = sq.groupby("patient_id")[columns].sum().reindex(patients, fill_value=0).to_numpy()
            n = grouped.size().reindex(patients, fill_value=0).to_numpy()
            sums.append(s); squares.append(sq); counts.append(np.repeat(n[:, None], len(columns), axis=1))
    return np.concatenate(sums, axis=1), np.concatenate(squares, axis=1), np.concatenate(counts, axis=1)


def distances(s, sq, n):
    mean = s / np.maximum(n, 1)
    var = np.maximum((sq - s * mean) / np.maximum(n - 1, 1), 0)
    out = []
    for a, b in ((0, 1), (0, 2), (1, 2)):
        scale = np.sqrt((var[..., a, :] + var[..., b, :]) / 2)
        gap = abs(mean[..., a, :] - mean[..., b, :])
        out.append(gap / np.maximum(scale, 1e-9))
    return np.concatenate(out, axis=-1)


def objective(d):
    # Fixed in advance: prioritize the worst discrepancy while also penalizing
    # the mean squared excess over the descriptive target .2.
    return d.max(axis=-1) + 2 * np.square(np.maximum(d - .2, 0)).mean(axis=-1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--initial", type=Path, required=True)
    p.add_argument("--feature-cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seconds", type=float, default=120)
    p.add_argument("--swap-size", type=int, choices=(1, 2), default=1)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError("Preserve prior experiments")
    args.output.mkdir(parents=True)
    frame = pd.read_csv(args.data_root / "train.csv").sort_values("label_id").reset_index(drop=True)
    cache_status = json.loads((args.feature_cache.parent / "feature_status.json").read_text())
    assert cache_status["metadata_sha256"] == metadata_hash(frame)
    assert cache_status["feature_file_sha256"] == file_sha256(args.feature_cache)
    features = pd.read_parquet(args.feature_cache)
    columns = [c for c in features if c not in ("label_id", "raw_sha256", "normalized_sha256")]
    initial = pd.read_csv(args.initial)
    assert set(initial.label_id) == set(frame.label_id) and initial.label_id.is_unique
    frame = frame.merge(initial, on=["label_id", "patient_id"], validate="one_to_one")
    assert len(frame) == 106800
    frame = frame.merge(features, on="label_id", validate="one_to_one")
    frame["class_index"] = consensus_indices(frame.expert_consensus)
    patients, hard, x, lo, hi, cap, names, design = system(frame,
        {"class_patient_relative_tolerance": .6, "patient_stratum_relative_tolerance": .5})
    membership = frame.groupby("patient_id").split.first().reindex(patients).map({"test": 0, "val": 1, "train": 2}).to_numpy()
    assert frame.groupby("patient_id").split.nunique().eq(1).all()
    selected = [np.flatnonzero(membership == k) for k in range(3)]
    meta = np.array([x[ix].sum(0) for ix in selected])
    assert (meta[:2] >= lo - 1e-4).all() and (meta[:2] <= hi + 1e-4).all()
    allowed = (hard <= cap + 1e-9).all(axis=1)
    s, sq, n = moments(frame, patients, columns)
    totals = [np.array([v[ix].sum(0) for ix in selected]) for v in (s, sq, n)]
    original = distances(*totals)
    current = float(objective(original))
    rng = np.random.default_rng(42)
    start = time.monotonic(); accepted = 0; history = []
    for step in range(100000):
        if time.monotonic() - start > args.seconds:
            break
        a, b = ((0, 2), (1, 2), (0, 1))[step % 3]
        left, right = selected[a], selected[b]
        # Candidate rows are metadata-filtered before computing signal costs.
        li, ri = rng.integers(len(left), size=(4096, args.swap_size)), rng.integers(len(right), size=(4096, args.swap_size))
        pa, pb = left[li], right[ri]
        delta = x[pb].sum(1) - x[pa].sum(1)
        am = meta[a] + delta
        valid = allowed[pb].all(1) & (am >= lo - 1e-4).all(1) & (am <= hi + 1e-4).all(1)
        if args.swap_size == 2:
            valid &= (li[:, 0] != li[:, 1]) & (ri[:, 0] != ri[:, 1])
        if b < 2:
            bm = meta[b] - delta
            valid &= allowed[pa].all(1) & (bm >= lo - 1e-4).all(1) & (bm <= hi + 1e-4).all(1)
        ix = np.flatnonzero(valid)
        if not len(ix):
            continue
        candidates = []
        for values, total in zip((s, sq, n), totals):
            candidate = np.broadcast_to(total, (len(ix), *total.shape)).copy()
            change = values[pb[ix]].sum(1) - values[pa[ix]].sum(1)
            candidate[:, a] += change
            candidate[:, b] -= change
            candidates.append(candidate)
        costs = objective(distances(*candidates))
        best = int(np.argmin(costs))
        if costs[best] < current - 1e-10:
            chosen = ix[best]
            pa, pb = pa[chosen], pb[chosen]
            for j, values in enumerate((s, sq, n)):
                change = values[pb].sum(0) - values[pa].sum(0)
                totals[j][a] += change; totals[j][b] -= change
            meta[a] += delta[chosen]; meta[b] -= delta[chosen]
            selected[a][li[chosen]], selected[b][ri[chosen]] = pb, pa
            membership[pa], membership[pb] = b, a
            current = float(costs[best]); accepted += 1
            if accepted % 10 == 0:
                d = distances(*totals)
                event = {"seconds": time.monotonic() - start, "accepted_swaps": accepted,
                         "max_abs_smd": float(d.max()), "objective": current}
                history.append(event); print(json.dumps(event), flush=True)
    frame["fold"] = frame.patient_id.map(dict(zip(patients, membership)))
    frame["split"] = frame.fold.map({0: "test", 1: "val", 2: "train"})
    actual_meta = np.array([x[membership == k].sum(0) for k in (0, 1)])
    assert (actual_meta >= lo - 1e-4).all() and (actual_meta <= hi + 1e-4).all()
    for k in ("patient_id", "eeg_id", "spectrogram_id", "raw_sha256", "normalized_sha256"):
        assert frame.groupby(k).split.nunique().eq(1).all()
    pairwise = pairwise_distribution_audit(frame)
    assert pairwise.within_design_tolerance.all()
    audit = signal_distances(frame, columns)
    np.testing.assert_allclose(np.sort(audit.smd.abs().to_numpy()), np.sort(distances(*totals)), atol=1e-5)
    frame[["label_id", "patient_id", "split"]].sort_values("label_id").to_csv(args.output / "candidate_mapping.csv", index=False, lineterminator="\n")
    audit.to_csv(args.output / "signal_distances.csv", index=False)
    pairwise.to_csv(args.output / "pairwise_checks.csv", index=False)
    summary = {"model_trained": False, "selection": "metadata-feasible greedy patient swaps; fixed 48-signal-descriptor objective",
               "seed": 42, "budget_seconds": args.seconds, "seconds": time.monotonic() - start,
               "swap_size_patients_per_side": args.swap_size,
               "initial_mapping_sha256": file_sha256(args.initial), "feature_cache_sha256": file_sha256(args.feature_cache),
               "metadata_sha256": metadata_hash(frame), "design": design, "accepted_swaps": accepted,
               "before_max_abs_smd": float(original.max()), "after_max_abs_smd": float(audit.smd.abs().max()),
               "after_median_abs_smd": float(audit.smd.abs().median()), "after_above_point2": int(audit.smd.abs().gt(.2).sum()),
               "metadata_criteria_passed": int(pairwise.within_design_tolerance.sum()),
               "candidate_mapping_sha256": file_sha256(args.output / "candidate_mapping.csv"), "history": history,
               "splits": {name: {"rows": len(d), "patients": int(d.patient_id.nunique())} for name, d in frame.groupby("split")},
               "full_distribution_equivalence_proven": False, "signal_used_to_design_split": True}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
