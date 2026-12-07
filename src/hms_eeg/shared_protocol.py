"""Frozen patient splits, common KL objective and model-independent training.

The notebook builder embeds this module and its small dependencies verbatim.
"""
from __future__ import annotations

import hashlib
import base64
import contextlib
import copy
from datetime import datetime, timezone
import importlib.metadata
import json
import platform
import random
import sys
import time
import traceback
import warnings
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import precision_recall_fscore_support

from .constants import CLASS_NAMES, VOTE_COLUMNS
from .targets import normalized_votes, consensus_indices
from .spectrogram_dataset import SpectrogramDataset, make_dataloader, make_raw_tensor, normalize_spectrogram
from .evaluation import classification_metrics
from .split_design import patient_coverage_audit
from .split_design_v5 import DESIGN_V5, constrained_v5_folds, validate_v5, pairwise_distribution_audit
from .split_design_v6 import DESIGN_V6, validate_v6
from .losses import HYBRID_LOSS_CONFIG, hybrid_loss_components
from .competition_support import stage_rows, v7_loader

PROTOCOL = {
    "version": "hms-shared-v5-joint-annotation-test10", "seed": 42, "folds": 10,
    "split_algorithm": "sequential-MILP-patient-joint-annotation-v1;train-SGKF8",
    "split_constraints": DESIGN_V5,
    "test_fold": 0, "val_fold": 1, "train_folds": list(range(2, 10)),
    "target_fractions": {"train": 0.8, "val": 0.1, "test": 0.1},
    "class_order": list(VOTE_COLUMNS), "input_shape": [4, 100, 300],
    "preprocess": "time-grid-odd-2s;600s;LL,RL,LP,RP;log1p;q995;window-channel-zscore;invalid=0",
    "loss": "KL(q||softmax(logits));batchmean;no-class-or-vote-weight",
    "augmentation": "none", "optimizer": "AdamW", "lr": 0.0003,
    "weight_decay": 0.01, "batch_size": 16, "epochs": 15, "patience": 4,
    "pretrained": False,
}


LEGACY_PROTOCOL_V5 = copy.deepcopy(PROTOCOL)


def use_protocol_v6():
    """Activate the 90/5/5 release explicitly; preserve v5 for historical scripts/tests.

    Eight storage folds remain inside train; they are not eight CV training runs.
    """
    PROTOCOL.clear()
    PROTOCOL.update(copy.deepcopy(LEGACY_PROTOCOL_V5))
    PROTOCOL.update(version="hms-shared-v6-signal-balanced-90-5-5",
        split_algorithm="frozen-patient-90-5-5;metadata-and-signal-design;train-SGKF8",
        split_constraints=copy.deepcopy(DESIGN_V6),
        target_fractions={"train": .9, "val": .05, "test": .05},
        early_stopping={"monitor": "val_kl", "mode": "min", "patience": 4,
                        "min_delta": 0., "validation_every_epochs": 1},
        split_signal_design="48 descriptors;within-class;segment-and-patient-median;bounded swaps;residual gaps disclosed")
    return PROTOCOL


def validate_active_design(frame):
    if PROTOCOL["version"].startswith("hms-competition-v7"):
        assert_split_integrity(frame)
        val_fraction = frame.fold.eq(1).mean()
        if not .08 <= val_fraction <= .12:
            raise ValueError("V7 expects approximately 10% development validation")
        return
    if PROTOCOL["version"].startswith("hms-shared-v6"):
        return validate_v6(frame, design=PROTOCOL["split_constraints"])
    return validate_v5(frame, design=PROTOCOL["split_constraints"])


def use_protocol_v6_hybrid():
    """Same v6 mapping/metadata rules, separately versioned experimental objective."""
    use_protocol_v6()
    PROTOCOL.update(version="hms-shared-v6-hybrid-90-5-5",
                    loss=copy.deepcopy(HYBRID_LOSS_CONFIG),
                    validation_metric="unweighted_mean_KL_on_all_validation_rows")
    return PROTOCOL


def use_protocol_v7():
    """Development 90/10, then a fresh full-data fit for hidden-test submission."""
    PROTOCOL.clear(); PROTOCOL.update(copy.deepcopy(LEGACY_PROTOCOL_V5))
    PROTOCOL.update(version="hms-competition-v7-hybrid-full-fit", train_folds=[0, *range(2, 10)],
        test_fold=None, target_fractions={"development_train": .9, "development_val": .1, "full_fit": 1.},
        split_algorithm="frozen-v5-val-patients;all-other-rows-development-train;all-rows-final",
        split_constraints={"development_validation_fraction_range": [.08, .12], "unit": "patient_id"},
        input_shape=[8, 100, 300], representation="full_plus_center", dropout=.2,
        preprocess="v7:full-600s-plus-central-50s;independent-log1p-q995-zscore;centre-resized;8channels",
        augmentation={"enabled": True, "probability": .5, "max_time": 30, "max_frequency": 10},
        loss=copy.deepcopy(HYBRID_LOSS_CONFIG), amp=True,
        scheduler={"name": "cosine", "min_lr": 1e-6},
        pretrained="ImageNet-for-supported-timm-backbones;SmallCNN-random",
        early_stopping={"monitor": "val_kl", "patience": 4, "validation_every_epochs": 1},
        final_fit_scope="all_labeled_rows_no_validation_early_stopping")
    return PROTOCOL


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True).encode()).hexdigest()


def metadata_hash(frame):
    columns = ["label_id", "patient_id", "eeg_id", "spectrogram_id",
               "spectrogram_label_offset_seconds", "expert_consensus", *VOTE_COLUMNS]
    if "eeg_label_offset_seconds" in frame:
        columns.append("eeg_label_offset_seconds")
    canonical = frame.sort_values("label_id")[columns].to_csv(index=False, lineterminator="\n", float_format="%.12g")
    return hashlib.sha256(canonical.encode()).hexdigest()


def fold_mapping_hash(frame):
    text = frame[["label_id", "fold"]].sort_values("label_id").to_csv(index=False, lineterminator="\n")
    return hashlib.sha256(text.encode()).hexdigest()


def validate_shared_metadata(frame):
    required = {"label_id", "patient_id", "eeg_id", "spectrogram_id",
                "spectrogram_label_offset_seconds", "expert_consensus", *VOTE_COLUMNS}
    if frame.empty or not required.issubset(frame):
        raise ValueError(f"Empty metadata or missing columns: {sorted(required - set(frame))}")
    for col in ("label_id", "patient_id", "eeg_id", "spectrogram_id"):
        v = pd.to_numeric(frame[col], errors="raise").to_numpy(dtype=float)
        if not np.isfinite(v).all() or (v < 0).any() or (v != np.floor(v)).any():
            raise ValueError(f"Invalid integer IDs: {col}")
    if frame.label_id.duplicated().any():
        raise ValueError("Duplicate label_id")
    for col in ("eeg_id", "spectrogram_id"):
        if frame.groupby(col).patient_id.nunique().gt(1).any():
            raise ValueError(f"{col} shared by patients; resolve identity before splitting")
    for col in ("spectrogram_label_offset_seconds", "eeg_label_offset_seconds"):
        if col in frame:
            v = pd.to_numeric(frame[col], errors="raise").to_numpy(dtype=float)
            if not np.isfinite(v).all() or (v < 0).any():
                raise ValueError(f"Invalid offset: {col}")
    normalized_votes(frame)
    votes = frame[list(VOTE_COLUMNS)].to_numpy(dtype=float)
    if (votes != np.floor(votes)).any():
        raise ValueError("Votes must be integer counts")
    consensus_indices(frame.expert_consensus)
    if frame.patient_id.nunique() < PROTOCOL["folds"]:
        raise ValueError("Need at least ten patients")


def assert_split_integrity(frame):
    if not frame.fold.isin(range(PROTOCOL["folds"])).all() or set(frame.fold) != set(range(PROTOCOL["folds"])):
        raise ValueError("Expected all ten folds 0..9; the old five-fold split is incompatible")
    for col in ("patient_id", "eeg_id", "spectrogram_id"):
        if frame.groupby(col).fold.nunique().gt(1).any():
            raise ValueError(f"Leakage across folds: {col}")
    roles = [("train", PROTOCOL["train_folds"]), ("val", [PROTOCOL["val_fold"]])]
    if PROTOCOL["test_fold"] is not None:
        roles.append(("test", [PROTOCOL["test_fold"]]))
    for role, folds in roles:
        y = consensus_indices(frame.loc[frame.fold.isin(folds), "expert_consensus"])
        if set(y) != set(range(6)):
            raise ValueError(f"{role} lacks consensus classes; review group feasibility before any training")


def balanced_patient_folds(frame):
    """Create the v5 metadata-only constrained split; consumers load its frozen mapping."""
    if PROTOCOL["version"].startswith(("hms-shared-v6", "hms-competition-v7")):
        raise ValueError("V6 consumers must attach the frozen coordinator mapping; never solve a new split per model")
    return constrained_v5_folds(frame, seed=PROTOCOL["seed"], design=PROTOCOL["split_constraints"])


def freeze_or_load_split(frame, directory, *, create=False, expected_sha256=None, existing_folds=None):
    """Coordinator creates once; consumers must pin the externally shared checksum.

    existing_folds can import an already agreed train_folds.csv without reallocating patients.
    """
    validate_shared_metadata(frame)
    frame = frame.sort_values("label_id").reset_index(drop=True).copy()
    directory = Path(directory)
    csv_path, manifest_path = directory / "train_folds.csv", directory / "split_manifest.json"
    if csv_path.exists() != manifest_path.exists():
        raise ValueError("Incomplete frozen split; do not overwrite it")
    if csv_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        actual = file_sha256(csv_path)
        if manifest["fold_sha256"] != actual:
            raise ValueError("Fold checksum mismatch")
        if manifest["metadata_sha256"] != metadata_hash(frame):
            raise ValueError("Metadata changed since split freeze")
        if manifest["protocol_sha256"] != json_hash(PROTOCOL):
            raise ValueError("Protocol changed; coordinate a new version")
        if not create and not expected_sha256:
            raise ValueError("Consumers must set EXPECTED_SPLIT_SHA256 from coordinator")
        if expected_sha256 and expected_sha256 != actual:
            raise ValueError("Split differs from the coordinator's checksum")
        mapping = pd.read_csv(csv_path)
    else:
        if not create:
            raise FileNotFoundError("Attach coordinator's split folder; do not split independently")
        if expected_sha256:
            raise ValueError("Cannot create a split while expecting an existing checksum")
        if existing_folds is not None:
            mapping = pd.read_csv(existing_folds)[["label_id", "fold"]]
        else:
            mapping = frame[["label_id"]].assign(fold=balanced_patient_folds(frame))
        joined = _join_split(frame, mapping)
        assert_split_integrity(joined)
        validate_active_design(joined)
        directory.mkdir(parents=True, exist_ok=True)
        mapping.sort_values("label_id").to_csv(csv_path, index=False, lineterminator="\n")
        manifest = {
            "metadata_sha256": metadata_hash(frame), "fold_sha256": file_sha256(csv_path),
            "protocol": PROTOCOL, "protocol_sha256": json_hash(PROTOCOL),
            "source": "imported" if existing_folds is not None else PROTOCOL["split_algorithm"],
            "sklearn_version": importlib.metadata.version("scikit-learn"),
            "scipy_version": importlib.metadata.version("scipy"),
            "rows": len(frame), "patients": int(frame.patient_id.nunique()),
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    joined = _join_split(frame, mapping)
    assert_split_integrity(joined)
    validate_active_design(joined)
    joined["split"] = (np.where(joined.fold.eq(1), "val", "train") if PROTOCOL["test_fold"] is None
                       else np.where(joined.fold.eq(0), "test", np.where(joined.fold.eq(1), "val", "train")))
    return joined, manifest


def restore_official_split(directory, compressed_mapping, manifest, expected_sha256):
    """Restore the team's already frozen ID map embedded in the standalone notebook."""
    payload = zlib.decompress(base64.b64decode(compressed_mapping))
    if hashlib.sha256(payload).hexdigest() != expected_sha256 or manifest["fold_sha256"] != expected_sha256:
        raise ValueError("Embedded official split checksum mismatch")
    if manifest["protocol_sha256"] != json_hash(PROTOCOL):
        raise ValueError("Embedded official split protocol mismatch")
    directory = Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    mapping_path, manifest_path = directory/"train_folds.csv", directory/"split_manifest.json"
    if mapping_path.exists() != manifest_path.exists():
        raise ValueError("Incomplete local split; do not overwrite it")
    if mapping_path.exists():
        if file_sha256(mapping_path) != expected_sha256:
            raise ValueError("A different split already exists in this directory")
        return
    mapping_path.write_bytes(payload)
    manifest_path.write_text(json.dumps(manifest,indent=2),encoding="utf-8")


def restore_official_fold_vector(directory, compressed_folds, manifest, expected_sha256, metadata):
    """Restore exactly the same CSV from folds aligned to sorted official label IDs.

    Labels/IDs are already in train.csv. Verify all metadata first, reconstruct
    the canonical CSV and pass it through the existing checksum/restore path.
    This changes the embedded encoding, never the patient assignment.
    """
    if metadata_hash(metadata) != manifest["metadata_sha256"]:
        raise ValueError("Compact split metadata mismatch")
    folds = np.frombuffer(zlib.decompress(base64.b64decode(compressed_folds)), dtype=np.uint8)
    if len(folds) != len(metadata) or (folds >= manifest["protocol"]["folds"]).any():
        raise ValueError("Invalid compact fold vector length or fold values")
    mapping = metadata.sort_values("label_id")[["label_id"]].copy()
    mapping["fold"] = folds
    payload = mapping.to_csv(index=False, lineterminator="\n").encode("utf-8")
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ValueError("Compact split reconstructed checksum mismatch")
    restore_official_split(directory, base64.b64encode(zlib.compress(payload)).decode("ascii"),
                           manifest, expected_sha256)


def _join_split(frame, mapping):
    if set(mapping.columns) != {"label_id", "fold"} or mapping.label_id.duplicated().any():
        raise ValueError("Invalid mapping schema or duplicate ID")
    if set(mapping.label_id) != set(frame.label_id):
        raise ValueError("Fold IDs differ from metadata")
    return frame.merge(mapping, on="label_id", how="left", validate="one_to_one")


def split_audit(frame):
    """Metadata-only descriptive audit, never a model-performance-based split search."""
    rows = []
    global_hard = np.bincount(consensus_indices(frame.expert_consensus), minlength=6) / len(frame)
    global_soft = normalized_votes(frame).mean(axis=0)
    for split, part in frame.groupby("split", sort=False):
        hard = np.bincount(consensus_indices(part.expert_consensus), minlength=6)
        q = normalized_votes(part)
        row = {"split": split, "rows": len(part), "row_fraction": len(part)/len(frame),
               "patients": int(part.patient_id.nunique()), "eegs": int(part.eeg_id.nunique()),
               "spectrograms": int(part.spectrogram_id.nunique()),
               "votes_median": float(part[list(VOTE_COLUMNS)].sum(axis=1).median()),
               "agreement_mean": float(q.max(axis=1).mean()),
               "hard_max_abs_gap": float(np.abs(hard/len(part) - global_hard).max()),
               "soft_max_abs_gap": float(np.abs(q.mean(axis=0) - global_soft).max())}
        for c, name in enumerate(CLASS_NAMES):
            row[f"{name}_n"] = int(hard[c])
            row[f"{name}_fraction"] = float(hard[c]/len(part))
            row[f"{name}_soft_mean"] = float(q[:, c].mean())
            row[f"{name}_patients"] = int(part.loc[consensus_indices(part.expert_consensus)==c, "patient_id"].nunique())
        rows.append(row)
    result = pd.DataFrame(rows)
    if result[["hard_max_abs_gap", "soft_max_abs_gap"]].to_numpy().max() > 0.05:
        warnings.warn("Class-distribution gap exceeds 5 percentage points; document group constraints. Never reroll by test score.")
    return result


def check_spec_files(frame, spec_dir):
    missing = [int(v) for v in frame.spectrogram_id.unique() if not (Path(spec_dir)/f"{int(v)}.parquet").is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} spectrogram files; first IDs: {missing[:10]}")


def signal_quality_audit(frame, spec_dir):
    """Read all supplied windows, report structural errors rather than silently dropping IDs."""
    rows = []
    for spec_id, group in frame.groupby("spectrogram_id", sort=True):
        try:
            spec = pd.read_parquet(Path(spec_dir)/f"{int(spec_id)}.parquet")
            file_error = None
        except Exception as exc:
            spec, file_error = None, repr(exc)
        for _, row in group.iterrows():
            item = {"label_id": int(row.label_id), "split": row.split, "error": file_error}
            if file_error is None:
                try:
                    raw = make_raw_tensor(spec, float(row.spectrogram_label_offset_seconds))
                    valid = np.isfinite(raw) & (raw >= 0)
                    x = normalize_spectrogram(raw)
                    item.update(invalid_fraction=float(1-valid.mean()),
                                empty_channels=int((valid.sum(axis=(1,2))==0).sum()),
                                constant_channels=int((x.std(axis=(1,2)) < 1e-6).sum()))
                except Exception as exc:
                    item["error"] = repr(exc)
            rows.append(item)
    return pd.DataFrame(rows)


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def kl_loss(logits, target_probs):
    if logits.ndim != 2 or logits.shape[1] != 6 or logits.shape != target_probs.shape or len(logits) == 0:
        raise ValueError("Expected matching nonempty (B,6) logits and targets")
    q = target_probs.float()
    if not torch.isfinite(logits).all() or not torch.isfinite(q).all() or (q < 0).any():
        raise ValueError("Nonfinite logits/targets or negative targets")
    if not torch.allclose(q.sum(dim=1), torch.ones(len(q), device=q.device), atol=1e-5):
        raise ValueError("Targets must sum to one")
    return F.kl_div(F.log_softmax(logits.float(), dim=1), q, reduction="batchmean")


def early_stopping_update(val_kl, best, bad):
    """Pure checkpoint-selection rule, shared by all backbones; no model execution."""
    if not np.isfinite(val_kl):
        raise ValueError("Validation KL must be finite; do not silently count invalid validation as patience")
    improved = val_kl < best
    return (float(val_kl), 0, True) if improved else (best, bad + 1, False)


def soft_ce_loss(logits, q):
    return -(q.float() * F.log_softmax(logits.float(), dim=1)).sum(dim=1).mean()


def loss_smoke_test():
    z = torch.tensor([[1., -1., .5, .2, 0., -.3], [.1, .2, .3, .4, .5, .6]], requires_grad=True)
    q = torch.tensor([[.6, .2, .1, 0., 0., .1], [0., 0., 0., 0., 0., 1.]])
    ce, kl = soft_ce_loss(z, q), kl_loss(z, q)
    g1 = torch.autograd.grad(ce, z, retain_graph=True)[0]
    g2 = torch.autograd.grad(kl, z)[0]
    entropy = -(q * q.clamp_min(1e-12).log()).sum(dim=1).mean()
    assert torch.allclose(g1, g2, atol=1e-6)
    assert torch.allclose(ce-kl, entropy, atol=1e-6)
    assert torch.allclose(kl_loss(q.clamp_min(1e-12).log(), q), torch.tensor(0.), atol=1e-6)
    return {"soft_ce": float(ce.detach()), "kl": float(kl.detach()), "same_gradient": True}


def create_loaders(frame, spec_dir, *, stage="development", batch_size=16, seed=42, num_workers=0):
    if PROTOCOL["version"].startswith("hms-competition-v7"):
        train, val = stage_rows(frame, stage)
        return (v7_loader(train, spec_dir, PROTOCOL, training=True, num_workers=num_workers, seed=seed),
                None if val is None else v7_loader(val, spec_dir, PROTOCOL, training=False, num_workers=num_workers, seed=seed))
    if stage not in {"development", "final"}:
        raise ValueError("Unknown training stage")
    fit_folds = PROTOCOL["train_folds"] if stage=="development" else list(range(1, PROTOCOL["folds"]))
    train = frame[frame.fold.isin(fit_folds)].copy()
    train_ds = SpectrogramDataset(train, spec_dir)
    train_loader = make_dataloader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, seed=seed)
    val_loader = None
    if stage == "development":
        val_loader = make_dataloader(SpectrogramDataset(frame[frame.fold.eq(1)], spec_dir), batch_size=batch_size, num_workers=num_workers)
    return train_loader, val_loader


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ids, probs = [], []
    for batch in loader:
        logits = model(batch["inputs"].to(device))
        if logits.shape != (len(batch["inputs"]),6) or not torch.isfinite(logits).all():
            raise ValueError("Model must return finite (B,6) logits")
        ids.extend(batch["label_id"].tolist())
        probs.append(logits.float().softmax(dim=1).cpu().numpy())
    result = pd.DataFrame(np.concatenate(probs), columns=VOTE_COLUMNS)
    result.insert(0, "label_id", ids)
    return result


def evaluate_predictions(reference, predictions):
    if predictions.label_id.duplicated().any() or set(predictions.label_id) != set(reference.label_id):
        raise ValueError("Predictions contain missing, extra or duplicated IDs")
    joined = reference[["label_id"]].merge(predictions, on="label_id", validate="one_to_one")
    return classification_metrics(normalized_votes(reference), joined[list(VOTE_COLUMNS)].to_numpy(),
                                  consensus_indices(reference.expert_consensus))


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def atomic_torch_save(value, path):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def record_run_event(run_dir, event, **details):
    row = {"time_utc": datetime.now(timezone.utc).isoformat(), "event": event, **details}
    with (Path(run_dir)/"events.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        stream.flush()


def write_artifact_manifest(run_dir):
    """Content hashes cover weights, logs and reports; refresh after every completed export."""
    run_dir = Path(run_dir)
    files = {p.relative_to(run_dir).as_posix(): {"sha256": file_sha256(p), "bytes": p.stat().st_size}
             for p in sorted(run_dir.rglob("*")) if p.is_file()
             and p.name != "artifact_manifest.json" and not p.name.endswith(".tmp")}
    atomic_json(run_dir/"artifact_manifest.json", {"schema": 1, "files": files})
    return files


def verify_artifact(run_dir, filename):
    run_dir = Path(run_dir)
    if (run_dir/"artifact_manifest.json").is_file():
        files = json.loads((run_dir/"artifact_manifest.json").read_text(encoding="utf-8"))["files"]
        if filename not in files or file_sha256(run_dir/filename) != files[filename]["sha256"]:
            raise ValueError(f"Artifact checksum mismatch: {filename}")


def load_trained_model(model_factory, run_dir, *, checkpoint="best.pt", device="cpu"):
    """Load inference weights without optimizer updates or accessing the test split."""
    if checkpoint not in {"best.pt", "final.pt"}:
        raise ValueError("Choose best.pt for development or final.pt for the final fit")
    run_dir = Path(run_dir)
    verify_artifact(run_dir, "config.json")
    verify_artifact(run_dir, checkpoint)
    config = json.loads((run_dir/"config.json").read_text(encoding="utf-8"))
    if config["protocol"] != PROTOCOL:
        raise ValueError("Saved preprocessing/class order/protocol differs from this notebook")
    if (checkpoint == "best.pt") != (config["stage"] == "development"):
        raise ValueError("Checkpoint does not match the run stage")
    model = model_factory().to(device)
    if (hashlib.sha256(str(model).encode()).hexdigest() != config["model_signature"]
            or sum(p.numel() for p in model.parameters()) != config["parameters"]):
        raise ValueError("Saved model architecture differs from the requested model")
    model.load_state_dict(torch.load(run_dir/checkpoint, map_location=device, weights_only=True), strict=True)
    return model.eval(), config


def verify_validation_reload(model_factory, frame, spec_dir, run_dir, *, device="cpu", num_workers=0):
    """Recreate a fresh model and check all validation predictions against saved best outputs."""
    run_dir = Path(run_dir)
    model, config = load_trained_model(model_factory, run_dir, device=device)
    if metadata_hash(frame) != config["metadata_sha256"] or fold_mapping_hash(frame) != config["split_sha256"]:
        raise ValueError("Reload data differ from the saved manifest")
    verify_artifact(run_dir, "predictions_val.csv")
    val = frame[frame.fold.eq(PROTOCOL["val_fold"])].copy()
    loader = (v7_loader(val, spec_dir, PROTOCOL, training=False, num_workers=num_workers)
              if PROTOCOL["version"].startswith("hms-competition-v7") else
              make_dataloader(SpectrogramDataset(val, spec_dir), batch_size=PROTOCOL["batch_size"], num_workers=num_workers))
    fresh = predict(model, loader, torch.device(device))
    evaluate_predictions(val, fresh)
    saved = pd.read_csv(run_dir/"predictions_val.csv")
    evaluate_predictions(val, saved)
    joined = fresh.merge(saved, on="label_id", validate="one_to_one", suffixes=("_reload", "_saved"))
    actual = joined[[c+"_reload" for c in VOTE_COLUMNS]].to_numpy()
    expected = joined[[c+"_saved" for c in VOTE_COLUMNS]].to_numpy()
    difference = float(np.abs(actual-expected).max())
    if not np.allclose(actual, expected, atol=1e-5, rtol=1e-5):
        raise ValueError(f"Reloaded predictions differ from saved best weights: max error {difference}")
    result = {"status": "PASS", "checkpoint": "best.pt", "rows": len(fresh),
              "max_abs_probability_error": difference, "atol": 1e-5, "rtol": 1e-5,
              "checkpoint_sha256": file_sha256(run_dir/"best.pt"), "device": str(device),
              "test_accessed": False}
    atomic_json(run_dir/"reload_verification.json", result)
    record_run_event(run_dir, "weights_reload_verified", **result)
    write_artifact_manifest(run_dir)
    return model, config, result


class _TeeRunLog:
    def __init__(self, original, log):
        self.original, self.log = original, log

    def write(self, message):
        self.original.write(message)
        self.log.write(message)
        self.log.flush()
        return len(message)

    def flush(self):
        self.original.flush()
        self.log.flush()


def train_common(model_factory, frame, spec_dir, run_dir, manifest, *, model_name,
                 seed=42, stage="development", final_epochs=None, resume=False, num_workers=0,
                 progress_every=0):
    """Persist stdout/stderr, lifecycle/errors and checkpoints; keep test outside training."""
    run_dir = Path(run_dir)
    occupied = run_dir.exists() and any(run_dir.iterdir())
    if occupied and not resume:
        raise FileExistsError("Use a new run directory; preserve previous results")
    if occupied:
        if not (run_dir/"last.pt").is_file():
            raise FileNotFoundError("No resumable last.pt in this run; restore its checkpoint or choose a new run name")
        status_file = run_dir/"run_status.json"
        unclean = status_file.is_file() and json.loads(status_file.read_text(encoding="utf-8")).get("status") == "running"
        # A forcibly stopped session can commit last.pt before its separate hash manifest.
        # The atomic checkpoint and its embedded configuration remain authoritative in that case.
        if not unclean:
            verify_artifact(run_dir, "last.pt")
    else:
        unclean = False
    run_dir.mkdir(parents=True, exist_ok=True)
    session_start = time.perf_counter()
    try:
        with (run_dir/"run.log").open("a", encoding="utf-8", buffering=1) as log:
            with contextlib.redirect_stdout(_TeeRunLog(sys.stdout, log)), contextlib.redirect_stderr(_TeeRunLog(sys.stderr, log)):
                record_run_event(run_dir, "session_start", resume=bool(occupied), model=model_name, stage=stage, seed=seed)
                if unclean:
                    record_run_event(run_dir, "unclean_session_recovery", reason="Atomic last.pt supersedes a possibly stale manifest")
                atomic_json(run_dir/"run_status.json", {"status": "running", "resume": bool(occupied)})
                print(f"Run: {run_dir.name}; stage={stage}; seed={seed}; resume={bool(occupied)}", flush=True)
                try:
                    model, config = _train_common_impl(model_factory, frame, spec_dir, run_dir, manifest,
                        model_name=model_name, seed=seed, stage=stage, final_epochs=final_epochs,
                        occupied=occupied, num_workers=num_workers, progress_every=progress_every)
                except BaseException as error:
                    traceback.print_exc()
                    state = "interrupted" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "failed"
                    atomic_json(run_dir/"run_status.json", {"status": state, "error_type": type(error).__name__,
                        "message": str(error), "checkpoint_available": (run_dir/"last.pt").is_file()})
                    record_run_event(run_dir, "session_error", status=state, error_type=type(error).__name__,
                                     message=str(error), session_seconds=time.perf_counter()-session_start)
                    raise
                atomic_json(run_dir/"run_status.json", {"status": "completed", "last_epoch": config["last_epoch"],
                    "best_epoch": config["best_epoch"], "elapsed_seconds": config["elapsed_seconds"]})
                record_run_event(run_dir, "session_complete", best_epoch=config["best_epoch"],
                                 last_epoch=config["last_epoch"], session_seconds=time.perf_counter()-session_start)
    finally:
        write_artifact_manifest(run_dir)
    return model, config


def _train_common_impl(model_factory, frame, spec_dir, run_dir, manifest, *, model_name,
                       seed, stage, final_epochs, occupied, num_workers, progress_every):
    validate_shared_metadata(frame)
    assert_split_integrity(frame)
    if metadata_hash(frame) != manifest["metadata_sha256"] or fold_mapping_hash(frame) != manifest["fold_sha256"]:
        raise ValueError("Training data differ from frozen manifest")
    if manifest["protocol_sha256"] != json_hash(PROTOCOL):
        raise ValueError("Training protocol differs from frozen manifest")
    if stage == "final" and (final_epochs is None or int(final_epochs) != final_epochs or final_epochs < 1):
        raise ValueError("Final epoch count must be fixed from validation first")
    seed_everything(seed)
    run_dir = Path(run_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model_factory().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=PROTOCOL["lr"], weight_decay=PROTOCOL["weight_decay"])
    is_v7 = PROTOCOL["version"].startswith("hms-competition-v7")
    amp_enabled = bool(is_v7 and PROTOCOL["amp"] and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled) if is_v7 else None
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=PROTOCOL["epochs"],
        eta_min=PROTOCOL["scheduler"]["min_lr"]) if is_v7 else None)
    train_loader, val_loader = create_loaders(frame, spec_dir, stage=stage, seed=seed, num_workers=num_workers)
    config = {"model_name": model_name, "seed": seed, "stage": stage, "protocol": PROTOCOL,
              "split_sha256": manifest["fold_sha256"], "metadata_sha256": manifest["metadata_sha256"],
              "parameters": sum(p.numel() for p in model.parameters()), "device": str(device),
              "model_signature": hashlib.sha256(str(model).encode()).hexdigest(),
              "num_workers": num_workers,
              "runtime": {"python": platform.python_version(), "platform": platform.platform(),
                          "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
                          "gpu_count": torch.cuda.device_count() if device.type == "cuda" else 0,
                          "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                          "cudnn_deterministic": torch.backends.cudnn.deterministic,
                          "cudnn_benchmark": torch.backends.cudnn.benchmark,
                          "precision": "float32", "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()},
              "versions": {p: importlib.metadata.version(p) for p in ("numpy","pandas","scikit-learn","torch","pyarrow","matplotlib","scipy")}}
    if is_v7:
        config.update(training_scope="all_labeled_rows" if stage == "final" else "development_train_only",
                      train_rows=len(train_loader.dataset), validation_rows=0 if val_loader is None else len(val_loader.dataset),
                      labeled_rows=len(frame), backbone=getattr(model, "_hms_backbone", {}), amp_enabled=amp_enabled)
        config["common_pipeline_sha256"] = manifest["protocol_sha256"]
        config["runtime"]["precision"] = "autocast_float16_with_float32_loss" if amp_enabled else "float32"
        for name in ("timm", "torchvision"):
            try: config["versions"][name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError: config["versions"][name] = None
        if stage == "final" and len(train_loader.dataset) != len(frame):
            raise ValueError("Full fit must include every labeled row")
    print(json.dumps(config, indent=2), flush=True)
    best_weights, best_predictions, best_metrics = None, None, None
    history, best, bad, best_epoch = [], float("inf"), 0, None
    first_epoch, elapsed_before = 1, 0.
    target_epochs = int(final_epochs) if stage=="final" else PROTOCOL["epochs"]
    if is_v7:
        config["planned_epochs"] = target_epochs
    if occupied:
        if not (run_dir/"last.pt").is_file():
            raise FileNotFoundError("No resumable last.pt in this run; restore its checkpoint or choose a new run name")
        saved = torch.load(run_dir/"last.pt", map_location="cpu", weights_only=True)
        for key in ("model_name","seed","stage","protocol","split_sha256","metadata_sha256","parameters","model_signature"):
            if saved["config"][key] != config[key]:
                raise ValueError(f"Resume configuration mismatch: {key}")
        if saved["target_epochs"] != target_epochs:
            raise ValueError("Resume epoch budget differs from the saved run")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        if is_v7:
            if saved["config"]["amp_enabled"] != amp_enabled:
                raise ValueError("Resume AMP/device precision changed; keep the original training precision")
            scaler.load_state_dict(saved["scaler"])
            scheduler.load_state_dict(saved["scheduler"])
            config["backbone"] = saved["config"]["backbone"]
        history, best, bad, best_epoch = saved["history"], saved["best"], saved["bad"], saved["best_epoch"]
        # The atomic epoch checkpoint is authoritative if a later epoch failed during export.
        if saved.get("best_model") is not None:
            best_weights, best_predictions, best_metrics = saved["best_model"], saved["best_predictions"], saved["best_metrics"]
            atomic_torch_save(best_weights, run_dir/"best.pt")
            pd.DataFrame(best_predictions).to_csv(run_dir/"predictions_val.csv", index=False)
            atomic_json(run_dir/"metrics_val.json", best_metrics)
        elif stage == "development":  # compatibility with notebooks released before full logging
            best_weights = torch.load(run_dir/"best.pt", map_location="cpu", weights_only=True)
            best_predictions = pd.read_csv(run_dir/"predictions_val.csv").to_dict(orient="list")
            best_metrics = json.loads((run_dir/"metrics_val.json").read_text(encoding="utf-8"))
        pd.DataFrame(history).to_csv(run_dir/"history.csv", index=False)
        atomic_json(run_dir/"config.json", saved["config"])
        first_epoch, elapsed_before = saved["epoch"]+1, saved["config"]["elapsed_seconds"]
        train_loader.generator.set_state(saved["loader_rng"])
        torch.set_rng_state(saved["torch_rng"])
        random.setstate(saved["python_rng"])
        ns = saved["numpy_rng"]
        np.random.set_state((ns[0], ns[1].numpy().astype(np.uint32), ns[2], ns[3], ns[4]))
        if torch.cuda.is_available() and saved["cuda_rng"]:
            for device_index, state in enumerate(saved["cuda_rng"][:torch.cuda.device_count()]):
                torch.cuda.set_rng_state(state, device=device_index)
        if saved["finished"]:
            selected = "best.pt" if stage=="development" else "final.pt"
            model.load_state_dict(torch.load(run_dir/selected,map_location=device,weights_only=True))
            print(f"Run already completed; loaded {selected}",flush=True)
            return model, saved["config"]
        print(f"Resuming after epoch {saved['epoch']}; interrupted epochs are repeated",flush=True)
        record_run_event(run_dir, "resume", completed_epoch=saved["epoch"], next_epoch=first_epoch)
    (run_dir/"config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    start = time.perf_counter()
    for epoch in range(first_epoch, target_epochs + 1):
        epoch_start = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        record_run_event(run_dir, "epoch_start", epoch=epoch, target_epochs=target_epochs)
        model.train()
        total, objective_total, count = 0., 0., 0
        component_sums = {key: 0. for key in ("soft_ce", "hard_ce_gated", "focal_gated", "gate_fraction")}
        for step, batch in enumerate(train_loader, 1):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp_enabled):
                logits = model(batch["inputs"].to(device))
            if isinstance(PROTOCOL["loss"], dict):
                components = hybrid_loss_components(logits, batch["target_probs"].to(device),
                    batch["consensus"].to(device), batch["vote_count"].to(device), config=PROTOCOL["loss"])
                loss = components["loss"]
                batch_kl = float(components["kl"].detach())
                values = {key: float(components[key].detach()) for key in component_sums}
            else:
                loss = kl_loss(logits, batch["target_probs"].to(device))
                batch_kl = float(loss.detach())
                values = {"soft_ce": float(soft_ce_loss(logits.detach(), batch["target_probs"].to(device))),
                          "hard_ce_gated": 0., "focal_gated": 0., "gate_fraction": 0.}
            if scaler is not None:
                scaler.scale(loss).backward(); scaler.unscale_(optimizer)
                gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=not amp_enabled)
                scaler.step(optimizer); scaler.update()
            else:
                loss.backward()
                gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                optimizer.step()
            batch_objective = float(loss.detach())
            total += batch_kl * len(logits)
            objective_total += batch_objective * len(logits)
            for key in component_sums:
                component_sums[key] += values[key] * len(logits)
            count += len(logits)
            record_run_event(run_dir, "batch", epoch=epoch, step=step, batches=len(train_loader),
                examples=count, batch_kl=batch_kl, running_train_kl=total/count,
                batch_objective=batch_objective, running_train_objective=objective_total/count,
                loss_components=values,
                lr=optimizer.param_groups[0]["lr"], gradient_norm=float(gradient_norm.detach()) if torch.isfinite(gradient_norm) else None,
                epoch_seconds=time.perf_counter()-epoch_start)
            if progress_every and (step % progress_every == 0 or step == len(train_loader)):
                print(f"Epoch {epoch}/{target_epochs} batch {step}/{len(train_loader)} train_KL={total/count:.6f}",flush=True)
        row = {"epoch": epoch, "train_kl": total/count, "train_objective": objective_total/count,
               **{f"train_{key}": value/count for key, value in component_sums.items()}, "train_rows": count,
               "lr": optimizer.param_groups[0]["lr"]}
        validation_start = time.perf_counter()
        if stage == "development":
            predictions = predict(model, val_loader, device)
            metrics = evaluate_predictions(frame[frame.fold.eq(1)], predictions)
            row["val_kl"] = metrics["mean_kl"]
            row.update(val_macro_f1=metrics["macro_f1"], val_balanced_accuracy=metrics["balanced_accuracy_present_classes"],
                       val_accuracy=float(np.trace(metrics["confusion_matrix"])/len(predictions)), val_rows=len(predictions))
            best, bad, improved = early_stopping_update(row["val_kl"], best, bad)
            if improved:
                best_epoch = epoch
                best_weights = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
                best_predictions, best_metrics = predictions.to_dict(orient="list"), metrics
                atomic_torch_save(best_weights, run_dir/"best.pt")
                predictions.to_csv(run_dir/"predictions_val.csv", index=False)
                (run_dir/"metrics_val.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
        row.update(epoch_seconds=time.perf_counter()-epoch_start,
                   validation_seconds=time.perf_counter()-validation_start if stage=="development" else 0.,
                   peak_gpu_memory_mb=torch.cuda.max_memory_allocated()/1024**2 if device.type=="cuda" else 0.)
        history.append(row)
        if is_v7 and stage == "final" and count != len(frame):
            raise ValueError("A full-fit epoch omitted labeled rows")
        if scheduler is not None:
            scheduler.step()
        pd.DataFrame(history).to_csv(run_dir/"history.csv", index=False)
        stopped = stage=="development" and bad >= PROTOCOL["patience"]
        finished = stopped or epoch==target_epochs
        if stage=="final" and finished:
            best_epoch = int(final_epochs)
            atomic_torch_save(model.state_dict(),run_dir/"final.pt")
        config.update(best_epoch=best_epoch,elapsed_seconds=elapsed_before+time.perf_counter()-start,
                      last_epoch=epoch,completed=finished,
                      stop_reason="early_stopping" if stopped else ("epoch_budget" if finished else None))
        (run_dir/"config.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
        ns = np.random.get_state()
        saved = {"model":model.state_dict(),"optimizer":optimizer.state_dict(),"config":config,
            "best_model":best_weights,"best_predictions":best_predictions,"best_metrics":best_metrics,
            "epoch":epoch,"target_epochs":target_epochs,"history":history,"best":best,"bad":bad,
            "best_epoch":best_epoch,"finished":finished,"loader_rng":train_loader.generator.get_state(),
            "torch_rng":torch.get_rng_state(),"python_rng":random.getstate(),
            "numpy_rng":(ns[0],torch.from_numpy(ns[1].astype(np.int64)),ns[2],ns[3],ns[4]),
            "cuda_rng":torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}
        if is_v7:
            saved.update(scaler=scaler.state_dict(), scheduler=scheduler.state_dict())
        atomic_torch_save(saved,run_dir/"last.pt")
        record_run_event(run_dir, "epoch_complete", **row, best_epoch=best_epoch, early_stopping=stopped)
        print(row,flush=True)
        if stopped:
            break
    if stage=="development":
        model.load_state_dict(torch.load(run_dir/"best.pt", map_location=device, weights_only=True))
    else:
        best_epoch = int(final_epochs)
        atomic_torch_save(model.state_dict(), run_dir/"final.pt")
    config.update(best_epoch=best_epoch, elapsed_seconds=elapsed_before+time.perf_counter()-start)
    (run_dir/"config.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
    return model, config


def evaluate_test_once(model, frame, spec_dir, run_dir, *, unlock=False):
    """Workflow lock, not access control: all team members already possess labelled metadata."""
    if PROTOCOL["test_fold"] is None:
        raise ValueError("V7 has no internal test; use hidden-test submission, never report full-fit validation as held-out")
    if not unlock:
        raise PermissionError("Test locked: freeze all five models/configurations first")
    run_dir = Path(run_dir)
    config = json.loads((run_dir/"config.json").read_text(encoding="utf-8"))
    if config["stage"] != "final":
        raise ValueError("Test requires a fresh final fit on folds 1..9")
    validate_shared_metadata(frame)
    assert_split_integrity(frame)
    if metadata_hash(frame) != config["metadata_sha256"] or fold_mapping_hash(frame) != config["split_sha256"]:
        raise ValueError("Test data differ from the final fit manifest")
    if (run_dir/"test_access.json").exists():
        raise FileExistsError("Test already opened for this run")
    (run_dir/"test_access.json").write_text(json.dumps({"opened": True, "config_sha256": file_sha256(run_dir/"config.json")}),encoding="utf-8")
    test = frame[frame.fold.eq(0)]
    loader = make_dataloader(SpectrogramDataset(test, spec_dir), batch_size=PROTOCOL["batch_size"])
    preds = predict(model, loader, next(model.parameters()).device)
    metrics = evaluate_predictions(test, preds)
    preds.to_csv(run_dir/"predictions_test.csv", index=False)
    (run_dir/"metrics_test.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    write_artifact_manifest(run_dir)
    return metrics


def export_run_evaluation(frame, run_dir):
    """Export comparable metrics/figures from saved predictions, without reopening a test loader."""
    import matplotlib.pyplot as plt

    run_dir = Path(run_dir)
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    assert_split_integrity(frame)
    if config["metadata_sha256"] != metadata_hash(frame) or config["split_sha256"] != fold_mapping_hash(frame):
        raise ValueError("Report data differ from the run manifest")
    if config["protocol"] != PROTOCOL:
        raise ValueError("Report protocol differs from the run")
    if config["stage"] == "development":
        split, fold = "val", PROTOCOL["val_fold"]
    elif config["stage"] == "final":
        if not (run_dir / "test_access.json").is_file():
            raise PermissionError("Test report requires an already completed, unlocked test evaluation")
        split, fold = "test", PROTOCOL["test_fold"]
    else:
        raise ValueError("Unknown run stage")
    reference = frame[frame.fold.eq(fold)]
    predictions = pd.read_csv(run_dir / f"predictions_{split}.csv")
    metrics = evaluate_predictions(reference, predictions)
    aligned = reference[["label_id"]].merge(predictions, on="label_id", validate="one_to_one")
    y = consensus_indices(reference.expert_consensus)
    yhat = aligned[list(VOTE_COLUMNS)].to_numpy().argmax(axis=1)
    precision, recall, f1, support = precision_recall_fscore_support(
        y, yhat, labels=np.arange(6), zero_division=0)
    summary = {
        "run_id": run_dir.name, "model": config["model_name"], "seed": config["seed"],
        "stage": config["stage"], "split": split, "split_sha256": config["split_sha256"],
        "metadata_sha256": config["metadata_sha256"], "protocol_version": config["protocol"]["version"],
        "training_loss": (config["protocol"]["loss"].get("name") if isinstance(config["protocol"]["loss"], dict)
                          else config["protocol"]["loss"]),
        "loss_config_sha256": json_hash(config["protocol"]["loss"]),
        "rows": len(reference), "patients": int(reference.patient_id.nunique()),
        "mean_kl": metrics["mean_kl"], "accuracy": float((y==yhat).mean()),
        "macro_f1": metrics["macro_f1"],
        "balanced_accuracy": metrics["balanced_accuracy_present_classes"],
        "parameters": config["parameters"], "best_epoch": config["best_epoch"],
        "training_seconds": config["elapsed_seconds"], "device": config["device"],
    }
    out = run_dir / "evaluation"
    out.mkdir(exist_ok=True)
    pd.DataFrame([summary]).to_csv(out / "summary.csv", index=False)
    pd.DataFrame({"class": CLASS_NAMES, "precision": precision, "recall": recall,
                  "f1": f1, "support": support}).to_csv(out / "per_class.csv", index=False)
    matrix = np.asarray(metrics["confusion_matrix"])
    pd.DataFrame(matrix,index=CLASS_NAMES,columns=CLASS_NAMES).to_csv(out / "confusion_matrix.csv")
    normalized = np.divide(matrix,matrix.sum(axis=1,keepdims=True),
                           out=np.zeros_like(matrix,dtype=float),where=matrix.sum(axis=1,keepdims=True)>0)
    pd.DataFrame(normalized,index=CLASS_NAMES,columns=CLASS_NAMES).to_csv(out / "confusion_matrix_normalized.csv")
    fig, axes = plt.subplots(1,2,figsize=(12,5),constrained_layout=True)
    for ax, values, title in zip(axes,(matrix,normalized),("Counts","Row-normalized")):
        im=ax.imshow(values,cmap="Blues",vmin=0)
        ax.set_xticks(range(6),CLASS_NAMES,rotation=45,ha="right")
        ax.set_yticks(range(6),CLASS_NAMES)
        ax.set_xlabel("Predicted consensus class")
        ax.set_ylabel("Expert consensus class")
        ax.set_title(title)
        for i in range(6):
            for j in range(6):
                ax.text(j,i,f"{values[i,j]:.2f}" if values.dtype.kind=="f" else str(values[i,j]),
                        ha="center",va="center",color="white" if values[i,j]>values.max()/2 else "black")
        fig.colorbar(im,ax=ax,shrink=.75)
    fig.suptitle(f"{config['model_name']} — {split}")
    fig.savefig(out / "confusion_matrix.png",dpi=150)
    plt.close(fig)
    history = pd.read_csv(run_dir / "history.csv")
    fig, ax = plt.subplots(figsize=(7,4),constrained_layout=True)
    for col in ("train_kl","val_kl"):
        if col in history:
            ax.plot(history.epoch,history[col],marker="o",label=col)
    ax.set(xlabel="Epoch",ylabel="Mean KL",title=f"{config['model_name']} — {config['stage']}")
    ax.set_xticks(history.epoch.to_numpy())
    ax.ticklabel_format(axis="y",style="plain",useOffset=False)
    ax.legend()
    fig.savefig(out / "learning_curve.png",dpi=150)
    plt.close(fig)
    (out / "metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    write_artifact_manifest(run_dir)
    return summary


def make_demo_data(root):
    """Small synthetic fixture for software checks only; never a result of HMS experiments."""
    root = Path(root)
    spec_dir = root/"train_spectrograms"
    spec_dir.mkdir(parents=True,exist_ok=True)
    rng = np.random.default_rng(42)
    times = np.arange(1,640,2)
    cols = [f"{region}_{freq:.2f}" for region in ("LL","RL","LP","RP") for freq in np.linspace(.59,19.92,100)]
    rows = []
    for patient in range(30):
        spec_id = patient+1000
        arr = rng.lognormal(size=(320,400)).astype("float32")
        arr[50,:] = np.nan
        spec = pd.DataFrame(arr,columns=cols)
        spec.insert(0,"time",times)
        spec.to_parquet(spec_dir/f"{spec_id}.parquet",index=False)
        for segment, offset in enumerate((0.,8.,16.,24.,32.,40.)):
            c = segment
            votes = [0]*6
            votes[c] = 6
            votes[(c+1)%6] += 2
            row = {"label_id": patient*6+segment, "patient_id": patient, "eeg_id": patient+2000,
                   "spectrogram_id": spec_id, "spectrogram_label_offset_seconds": offset,
                   "eeg_label_offset_seconds": float(segment),
                   "expert_consensus": ("Seizure","LPD","GPD","LRDA","GRDA","Other")[c]}
            row.update(dict(zip(VOTE_COLUMNS,votes)))
            rows.append(row)
    pd.DataFrame(rows).to_csv(root/"train.csv",index=False)
    return root
