"""Read-only notebook preflight: no backbone, optimizer, fitting or test predictions."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .constants import VOTE_COLUMNS
from .targets import normalized_votes, consensus_indices
from .spectrogram_dataset import SpectrogramDataset, make_raw_tensor
from .split_design_v5 import pairwise_distribution_audit
from .shared_protocol import kl_loss


def data_preflight(frame, spec_dir, output_dir, *, expected_windows=None):
    """Verify metadata, 64 pinned train/val windows and KL algebra without a model.

    Raw hashes are hard checks. Normalized hashes are descriptive only: floating
    point implementations may differ across CPUs/NumPy versions. Synthetic QA
    uses an unpinned bounded sample and is explicitly marked as such.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    overlaps = []
    for key in ("label_id", "patient_id", "eeg_id", "spectrogram_id"):
        leaking = int(frame.groupby(key).split.nunique().gt(1).sum())
        if leaking:
            raise ValueError(f"Cross-split {key}: {leaking}")
        overlaps.append({"key": key, "cross_split_groups": leaking})
    pairwise = pairwise_distribution_audit(frame)
    if not pairwise.within_design_tolerance.all():
        raise ValueError("Metadata distribution constraints failed; do not train")
    reference = frame.set_index("label_id", verify_integrity=True)
    q_all = normalized_votes(frame)
    assert np.isfinite(q_all).all() and np.allclose(q_all.sum(1), 1)
    if expected_windows is not None:
        selected = pd.DataFrame(expected_windows)
        if not selected.label_id.is_unique or not selected.split.isin(["train", "val"]).all():
            raise ValueError("Invalid published preflight window references")
        if not reference.loc[selected.label_id, "split"].reset_index(drop=True).equals(selected.split):
            raise ValueError("Published windows do not match the frozen split")
        sample = reference.loc[selected.label_id].reset_index()
    else:
        sample = pd.concat([part.sample(n=min(32, len(part)), random_state=42)
                            for _, part in frame[frame.split.isin(["train", "val"])].groupby("split")])
        selected = None
    sample = sample.reset_index(drop=True)
    dataset = SpectrogramDataset(sample, spec_dir)
    checked = []
    for i in range(len(dataset)):
        item, row = dataset[i], sample.iloc[i]
        label_id = int(item["label_id"])
        assert label_id == int(row.label_id) and row.split in ("train", "val")
        x, q = item["inputs"].numpy(), item["target_probs"].numpy()
        assert x.shape == (4, 100, 300) and x.dtype == np.float32 and np.isfinite(x).all()
        votes = reference.loc[label_id, list(VOTE_COLUMNS)].to_numpy(dtype=float)
        np.testing.assert_allclose(q, votes / votes.sum(), atol=1e-7)
        assert int(item["vote_count"]) == int(votes.sum())
        assert int(item["consensus"]) == int(consensus_indices(pd.Series([row.expert_consensus]))[0])
        raw = make_raw_tensor(pd.read_parquet(Path(spec_dir) / f"{int(row.spectrogram_id)}.parquet"),
                              float(row.spectrogram_label_offset_seconds))
        valid = np.isfinite(raw) & (raw >= 0)
        assert np.all(x[~valid] == 0)
        raw_hash = hashlib.sha256(np.where(valid, raw, np.float32(-1)).astype("<f4").tobytes()).hexdigest()
        normalized_hash = hashlib.sha256(x.astype("<f4").tobytes()).hexdigest()
        normalized_match = None
        if selected is not None:
            if raw_hash != selected.iloc[i].raw_sha256:
                raise ValueError(f"Raw input differs from published window: label_id={label_id}")
            normalized_match = bool(normalized_hash == selected.iloc[i].normalized_sha256)
        checked.append({"label_id": label_id, "split": row.split, "target_match": True,
                        "raw_sha256": raw_hash, "normalized_sha256": normalized_hash,
                        "normalized_hash_matches_reference": normalized_match})
    # No autograd/model: compare the notebook KL with a double-precision formula.
    q = torch.tensor(q_all[:16], dtype=torch.float32)
    z = torch.arange(q.numel(), dtype=torch.float32).reshape(q.shape) / 17
    with torch.inference_mode():
        actual = float(kl_loss(z, q))
        p = z.softmax(1).numpy().astype(float)
    qn = q.numpy().astype(float)
    expected = float(np.where(qn > 0, qn * (np.log(np.maximum(qn, 1e-12)) - np.log(p)), 0).sum(1).mean())
    error = abs(actual - expected)
    assert error < 1e-6
    pairwise.to_csv(output_dir / "preflight_metadata_checks.csv", index=False)
    pd.DataFrame(overlaps).to_csv(output_dir / "preflight_id_checks.csv", index=False)
    pd.DataFrame(checked).to_csv(output_dir / "preflight_window_checks.csv", index=False)
    summary = {"status": "PASS", "scope": "metadata_all_rows;bounded_train_val_signal_checks",
               "rows": len(frame), "metadata_criteria_passed": int(pairwise.within_design_tolerance.sum()),
               "fresh_windows_checked": len(checked), "published_raw_hashes_verified": selected is not None,
               "normalized_hash_matches": sum(c["normalized_hash_matches_reference"] is True for c in checked),
               "loss_formula_absolute_error": error, "model_executed": False, "test_signals_loaded": False,
               "synthetic": selected is None,
               "limit": "Passing metadata tolerances and sampled windows does not prove identical joint distributions."}
    (output_dir / "data_preflight.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
