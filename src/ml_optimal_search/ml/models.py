"""Decision Tree and Random Forest training with validation selection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from ml_optimal_search.ml.metrics import BinaryMetrics, binary_classification_metrics

# Small, documented grids (validation-only selection).
DT_PARAM_GRID: tuple[dict[str, Any], ...] = (
    {"max_depth": 3, "min_samples_leaf": 5},
    {"max_depth": 5, "min_samples_leaf": 5},
    {"max_depth": 8, "min_samples_leaf": 2},
    {"max_depth": None, "min_samples_leaf": 5},
)

RF_PARAM_GRID: tuple[dict[str, Any], ...] = (
    {"n_estimators": 50, "max_depth": 5, "min_samples_leaf": 5},
    {"n_estimators": 100, "max_depth": 8, "min_samples_leaf": 2},
    {"n_estimators": 100, "max_depth": None, "min_samples_leaf": 5},
    {"n_estimators": 200, "max_depth": 10, "min_samples_leaf": 2},
)


def _selection_score(metrics: BinaryMetrics) -> tuple[float, float, float]:
    """Rank models: prefer higher F1, then recall, then accuracy.

    Undefined F1 sorts last (as -1.0).
    """
    f1 = -1.0 if metrics.f1 is None else metrics.f1
    recall = -1.0 if metrics.recall is None else metrics.recall
    return (f1, recall, metrics.accuracy)


@dataclass
class TrainedModel:
    """A fitted sklearn classifier with selection metadata."""

    name: str
    estimator: Any
    hyperparameters: dict[str, Any]
    feature_names: tuple[str, ...]
    train_seed: int
    validation_metrics: BinaryMetrics
    candidate_results: list[dict[str, Any]]

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self.estimator.predict(x), dtype=np.int64)

    def predict_proba_positive(self, x: np.ndarray) -> np.ndarray:
        """Return P(greedy_optimal=1 | x)."""
        proba = self.estimator.predict_proba(x)
        classes = list(self.estimator.classes_)
        if 1 not in classes:
            # Model never saw positive class in training.
            return np.zeros(len(x), dtype=np.float64)
        idx = classes.index(1)
        return np.asarray(proba[:, idx], dtype=np.float64)


def _fit_dt(params: dict[str, Any], seed: int) -> DecisionTreeClassifier:
    return DecisionTreeClassifier(
        random_state=seed,
        max_depth=params["max_depth"],
        min_samples_leaf=params["min_samples_leaf"],
    )


def _fit_rf(params: dict[str, Any], seed: int) -> RandomForestClassifier:
    return RandomForestClassifier(
        random_state=seed,
        n_estimators=params["n_estimators"],
        max_depth=params["max_depth"],
        min_samples_leaf=params["min_samples_leaf"],
        n_jobs=1,
    )


def train_with_validation_selection(
    *,
    name: str,
    model_kind: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    feature_names: tuple[str, ...],
    seed: int,
    param_grid: tuple[dict[str, Any], ...] | None = None,
) -> TrainedModel:
    """Fit candidates on train; select by validation F1 (then recall, accuracy)."""
    if model_kind == "decision_tree":
        grid = param_grid or DT_PARAM_GRID
        factory = _fit_dt
    elif model_kind == "random_forest":
        grid = param_grid or RF_PARAM_GRID
        factory = _fit_rf
    else:
        raise ValueError(f"unknown model_kind: {model_kind}")

    best: Optional[TrainedModel] = None
    candidate_results: list[dict[str, Any]] = []

    for params in grid:
        est = factory(params, seed)
        est.fit(x_train, y_train)
        pred = np.asarray(est.predict(x_val), dtype=np.int64)
        metrics = binary_classification_metrics(y_val, pred)
        candidate_results.append(
            {
                "hyperparameters": dict(params),
                "validation_metrics": metrics.to_dict(),
            }
        )
        trained = TrainedModel(
            name=name,
            estimator=est,
            hyperparameters=dict(params),
            feature_names=feature_names,
            train_seed=seed,
            validation_metrics=metrics,
            candidate_results=[],
        )
        if best is None or _selection_score(metrics) > _selection_score(best.validation_metrics):
            best = trained

    assert best is not None
    best.candidate_results = candidate_results
    return best
