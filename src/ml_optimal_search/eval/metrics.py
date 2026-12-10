"""Aggregate evaluation metrics for adaptive search approaches."""

from __future__ import annotations

import math
import statistics
from dataclasses import asdict, dataclass
from typing import Any, Optional, Sequence

import numpy as np

from ml_optimal_search.ml.metrics import binary_classification_metrics


@dataclass(frozen=True)
class ApproachMetrics:
    name: str
    n: int
    optimality_rate: float
    mean_expansions: float
    median_expansions: float
    mean_expansion_savings_vs_astar: float
    mean_path_cost_overhead: float
    max_path_cost_overhead: float
    mean_search_runtime: Optional[float]
    mean_feature_extraction_runtime: Optional[float] = None
    mean_inference_runtime: Optional[float] = None
    mean_total_runtime: Optional[float] = None
    gbfs_assignment_rate: Optional[float] = None
    classification_precision: Optional[float] = None
    classification_recall: Optional[float] = None
    classification_f1: Optional[float] = None
    true_positives: Optional[int] = None
    false_positives: Optional[int] = None
    true_negatives: Optional[int] = None
    false_negatives: Optional[int] = None
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["notes"] = list(self.notes)
        return data


def _mean(values: Sequence[float]) -> float:
    return float(statistics.mean(values)) if values else float("nan")


def _median(values: Sequence[float]) -> float:
    return float(statistics.median(values)) if values else float("nan")


def summarize_approach(
    *,
    name: str,
    selected_expansions: Sequence[float],
    astar_expansions: Sequence[float],
    selected_costs: Sequence[float],
    optimal_costs: Sequence[float],
    search_runtimes: Sequence[float] | None = None,
    feature_runtimes: Sequence[float] | None = None,
    inference_runtimes: Sequence[float] | None = None,
    total_runtimes: Sequence[float] | None = None,
    chose_gbfs: Sequence[bool] | None = None,
    y_true_gbfs_optimal: Sequence[int] | None = None,
    y_pred_gbfs: Sequence[int] | None = None,
    notes: Sequence[str] = (),
) -> ApproachMetrics:
    n = len(selected_expansions)
    if n == 0:
        raise ValueError("cannot summarize empty approach results")

    overheads = [
        float(sc) - float(oc) for sc, oc in zip(selected_costs, optimal_costs)
    ]
    if any(o < -1e-9 for o in overheads):
        raise ValueError("selected cost below optimal cost")

    optimal_flags = [1.0 if abs(o) < 1e-12 else 0.0 for o in overheads]
    savings = [
        float(ae) - float(se) for ae, se in zip(astar_expansions, selected_expansions)
    ]

    cls_prec = cls_rec = cls_f1 = None
    tp = fp = tn = fn = None
    extra_notes = list(notes)
    if y_true_gbfs_optimal is not None and y_pred_gbfs is not None:
        m = binary_classification_metrics(
            np.asarray(y_true_gbfs_optimal, dtype=np.int64),
            np.asarray(y_pred_gbfs, dtype=np.int64),
        )
        cls_prec, cls_rec, cls_f1 = m.precision, m.recall, m.f1
        tp, fp, tn, fn = m.true_positives, m.false_positives, m.true_negatives, m.false_negatives
        extra_notes.extend(m.notes)

    return ApproachMetrics(
        name=name,
        n=n,
        optimality_rate=_mean(optimal_flags),
        mean_expansions=_mean([float(x) for x in selected_expansions]),
        median_expansions=_median([float(x) for x in selected_expansions]),
        mean_expansion_savings_vs_astar=_mean(savings),
        mean_path_cost_overhead=_mean(overheads),
        max_path_cost_overhead=float(max(overheads)),
        mean_search_runtime=None if search_runtimes is None else _mean(list(search_runtimes)),
        mean_feature_extraction_runtime=(
            None if feature_runtimes is None else _mean(list(feature_runtimes))
        ),
        mean_inference_runtime=(
            None if inference_runtimes is None else _mean(list(inference_runtimes))
        ),
        mean_total_runtime=None if total_runtimes is None else _mean(list(total_runtimes)),
        gbfs_assignment_rate=(
            None if chose_gbfs is None else _mean([1.0 if c else 0.0 for c in chose_gbfs])
        ),
        classification_precision=cls_prec,
        classification_recall=cls_rec,
        classification_f1=cls_f1,
        true_positives=tp,
        false_positives=fp,
        true_negatives=tn,
        false_negatives=fn,
        notes=tuple(extra_notes),
    )


def finite_or_none(value: float | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value
