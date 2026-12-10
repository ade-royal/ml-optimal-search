"""Simple constant classification baselines."""

from __future__ import annotations

import numpy as np

from ml_optimal_search.ml.metrics import BinaryMetrics, binary_classification_metrics


def always_positive_predictions(n: int) -> np.ndarray:
    """Always predict greedy_optimal = 1."""
    return np.ones(n, dtype=np.int64)


def always_negative_predictions(n: int) -> np.ndarray:
    """Always predict greedy_optimal = 0."""
    return np.zeros(n, dtype=np.int64)


def evaluate_constant_baselines(y_true: np.ndarray) -> dict[str, BinaryMetrics]:
    y_true = np.asarray(y_true, dtype=np.int64)
    n = len(y_true)
    return {
        "always_greedy_optimal": binary_classification_metrics(
            y_true, always_positive_predictions(n)
        ),
        "always_greedy_suboptimal": binary_classification_metrics(
            y_true, always_negative_predictions(n)
        ),
    }
