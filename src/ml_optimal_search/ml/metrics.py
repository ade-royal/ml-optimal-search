"""Classification metrics with safe single-class handling."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Optional

import numpy as np


@dataclass(frozen=True)
class BinaryMetrics:
    """Metrics for the positive class (greedy_optimal = 1)."""

    n: int
    n_pos: int
    n_neg: int
    accuracy: float
    precision: Optional[float]
    recall: Optional[float]
    f1: Optional[float]
    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["notes"] = list(self.notes)
        return data


def binary_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    positive_label: int = 1,
) -> BinaryMetrics:
    """Compute accuracy / precision / recall / F1 for the positive class.

    Undefined metrics are returned as ``None`` with explanatory notes, never as
    silent zeros. Examples:
    - No predicted positives => precision undefined
    - No true positives => recall undefined
    - Both undefined => F1 undefined
    """
    y_true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    n = int(y_true.size)
    if n == 0:
        return BinaryMetrics(
            n=0,
            n_pos=0,
            n_neg=0,
            accuracy=float("nan"),
            precision=None,
            recall=None,
            f1=None,
            true_positives=0,
            false_positives=0,
            true_negatives=0,
            false_negatives=0,
            notes=("empty evaluation set",),
        )

    pos = positive_label
    tp = int(np.sum((y_true == pos) & (y_pred == pos)))
    fp = int(np.sum((y_true != pos) & (y_pred == pos)))
    tn = int(np.sum((y_true != pos) & (y_pred != pos)))
    fn = int(np.sum((y_true == pos) & (y_pred != pos)))
    n_pos = tp + fn
    n_neg = tn + fp
    accuracy = float((tp + tn) / n)

    notes: list[str] = []
    precision: Optional[float]
    recall: Optional[float]
    f1: Optional[float]

    if tp + fp == 0:
        precision = None
        notes.append("precision undefined: no predicted positives")
    else:
        precision = float(tp / (tp + fp))

    if n_pos == 0:
        recall = None
        notes.append("recall undefined: no true positives in evaluation set")
    else:
        recall = float(tp / n_pos)

    if precision is None or recall is None:
        f1 = None
        if precision is not None or recall is not None:
            notes.append("f1 undefined because precision or recall is undefined")
    elif precision + recall == 0:
        f1 = None
        notes.append("f1 undefined: precision + recall == 0")
    else:
        f1 = float(2 * precision * recall / (precision + recall))

    if n_neg == 0:
        notes.append("evaluation set contains only positive labels")
    if n_pos == 0:
        notes.append("evaluation set contains only negative labels")

    return BinaryMetrics(
        n=n,
        n_pos=n_pos,
        n_neg=n_neg,
        accuracy=accuracy,
        precision=precision,
        recall=recall,
        f1=f1,
        true_positives=tp,
        false_positives=fp,
        true_negatives=tn,
        false_negatives=fn,
        notes=tuple(notes),
    )


def metrics_by_environment(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    environments: list[str],
) -> dict[str, dict[str, Any]]:
    """Overall metrics plus per-environment breakdowns."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    if len(environments) != len(y_true):
        raise ValueError("environments length must match labels")

    out: dict[str, dict[str, Any]] = {
        "overall": binary_classification_metrics(y_true, y_pred).to_dict()
    }
    for env in sorted(set(environments)):
        mask = np.array([e == env for e in environments], dtype=bool)
        out[env] = binary_classification_metrics(y_true[mask], y_pred[mask]).to_dict()
    return out
