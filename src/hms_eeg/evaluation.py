"""Metrics for six-class probability predictions on HMS expert votes."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

from .constants import CLASS_NAMES


def validate_probabilities(probabilities: np.ndarray) -> np.ndarray:
    values = np.asarray(probabilities, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != len(CLASS_NAMES):
        raise ValueError("Expected an N x 6 probability matrix")
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Probabilities must be finite and non-negative")
    if not np.allclose(values.sum(axis=1), 1, atol=1e-5):
        raise ValueError("Each probability row must sum to one")
    return values


def mean_kl_divergence(targets: np.ndarray, predictions: np.ndarray) -> float:
    q = validate_probabilities(targets)
    p = validate_probabilities(predictions)
    if q.shape != p.shape or len(q) == 0:
        raise ValueError("Targets and predictions need matching non-empty shapes")
    eps = 1e-12
    terms = np.where(q > 0, q * (np.log(np.clip(q, eps, 1)) - np.log(np.clip(p, eps, 1))), 0)
    return float(terms.sum(axis=1).mean())


def classification_metrics(
    targets: np.ndarray, predictions: np.ndarray, consensus: np.ndarray
) -> dict:
    q = validate_probabilities(targets)
    p = validate_probabilities(predictions)
    y = np.asarray(consensus, dtype=np.int64)
    if q.shape != p.shape or len(y) != len(q) or len(y) == 0:
        raise ValueError("Targets, predictions and consensus need matching non-empty rows")
    if (y < 0).any() or (y >= len(CLASS_NAMES)).any():
        raise ValueError("Consensus class index outside 0..5")
    predicted = p.argmax(axis=1)
    matrix = confusion_matrix(y, predicted, labels=np.arange(len(CLASS_NAMES)))
    present = matrix.sum(axis=1) > 0
    recalls = np.divide(
        matrix.diagonal(), matrix.sum(axis=1),
        out=np.zeros(len(CLASS_NAMES), dtype=float), where=present,
    )
    return {
        "rows": int(len(y)),
        "mean_kl": mean_kl_divergence(q, p),
        "macro_f1": float(f1_score(y, predicted, labels=np.arange(len(CLASS_NAMES)), average="macro", zero_division=0)),
        "balanced_accuracy_present_classes": float(recalls[present].mean()),
        "class_names": list(CLASS_NAMES),
        "support": matrix.sum(axis=1).tolist(),
        "confusion_matrix": matrix.tolist(),
    }
