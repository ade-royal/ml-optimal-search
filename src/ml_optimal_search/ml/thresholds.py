"""Probability-threshold evaluation and offline selector estimates."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Optional, Sequence

import numpy as np

from ml_optimal_search.ml.metrics import binary_classification_metrics

DEFAULT_THRESHOLDS: tuple[float, ...] = (0.50, 0.70, 0.90, 0.95)


@dataclass(frozen=True)
class ThresholdReport:
    threshold: float
    n: int
    predicted_positive: int
    predicted_gbfs_fraction: float
    precision: Optional[float]
    recall: Optional[float]
    false_positives: int
    false_negatives: int
    true_positives: int
    true_negatives: int
    # Offline search estimates using recorded expansions/costs (not live search).
    selected_optimality_rate: float
    mean_selected_expansions: float
    mean_astar_expansions: float
    mean_expansion_savings_vs_astar: float
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["notes"] = list(self.notes)
        return data


def apply_threshold(proba_positive: np.ndarray, threshold: float) -> np.ndarray:
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be in [0, 1]; got {threshold}")
    return (np.asarray(proba_positive, dtype=np.float64) >= threshold).astype(np.int64)


def evaluate_threshold(
    *,
    y_true: np.ndarray,
    proba_positive: np.ndarray,
    threshold: float,
    astar_expansions: np.ndarray,
    greedy_expansions: np.ndarray,
    greedy_optimal: np.ndarray,
) -> ThresholdReport:
    """Evaluate a probability threshold for classification and offline selection.

    Selection rule (offline estimate only):
    - If predicted positive (use GBFS): expansions = greedy_expansions;
      path optimal iff greedy_optimal == 1.
    - Else (use A*): expansions = astar_expansions; path always optimal.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    proba = np.asarray(proba_positive, dtype=np.float64)
    pred = apply_threshold(proba, threshold)
    metrics = binary_classification_metrics(y_true, pred)

    astar_exp = np.asarray(astar_expansions, dtype=np.float64)
    greedy_exp = np.asarray(greedy_expansions, dtype=np.float64)
    g_opt = np.asarray(greedy_optimal, dtype=np.int64)

    use_gbfs = pred == 1
    selected_exp = np.where(use_gbfs, greedy_exp, astar_exp)
    selected_optimal = np.where(use_gbfs, g_opt, np.ones_like(g_opt))

    n = len(y_true)
    mean_selected = float(np.mean(selected_exp)) if n else float("nan")
    mean_astar = float(np.mean(astar_exp)) if n else float("nan")
    savings = mean_astar - mean_selected if n else float("nan")
    opt_rate = float(np.mean(selected_optimal)) if n else float("nan")

    return ThresholdReport(
        threshold=threshold,
        n=n,
        predicted_positive=int(np.sum(pred == 1)),
        predicted_gbfs_fraction=float(np.mean(pred == 1)) if n else float("nan"),
        precision=metrics.precision,
        recall=metrics.recall,
        false_positives=metrics.false_positives,
        false_negatives=metrics.false_negatives,
        true_positives=metrics.true_positives,
        true_negatives=metrics.true_negatives,
        selected_optimality_rate=opt_rate,
        mean_selected_expansions=mean_selected,
        mean_astar_expansions=mean_astar,
        mean_expansion_savings_vs_astar=savings,
        notes=metrics.notes,
    )


def evaluate_thresholds(
    *,
    y_true: np.ndarray,
    proba_positive: np.ndarray,
    astar_expansions: np.ndarray,
    greedy_expansions: np.ndarray,
    greedy_optimal: np.ndarray,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
) -> list[ThresholdReport]:
    return [
        evaluate_threshold(
            y_true=y_true,
            proba_positive=proba_positive,
            threshold=t,
            astar_expansions=astar_expansions,
            greedy_expansions=greedy_expansions,
            greedy_optimal=greedy_optimal,
        )
        for t in thresholds
    ]
