"""Deployable adaptive A*/GBFS selector (executes only the chosen algorithm)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from ml_optimal_search.features import FEATURE_NAMES, InstanceFeatures, extract_features
from ml_optimal_search.grid import Cell, Grid
from ml_optimal_search.search import SearchResult, astar, gbfs


@dataclass(frozen=True)
class AdaptiveSearchResult:
    """Outcome of one adaptive search query."""

    selected_algorithm: str  # "astar" or "gbfs"
    probability_gbfs_optimal: float
    features: InstanceFeatures
    feature_extraction_seconds: float
    prediction_seconds: float
    search_seconds: float
    total_seconds: float
    search: SearchResult

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected_algorithm": self.selected_algorithm,
            "probability_gbfs_optimal": self.probability_gbfs_optimal,
            "features": self.features.to_dict(),
            "feature_extraction_seconds": self.feature_extraction_seconds,
            "prediction_seconds": self.prediction_seconds,
            "search_seconds": self.search_seconds,
            "total_seconds": self.total_seconds,
            "found": self.search.found,
            "cost": self.search.cost,
            "expansions": self.search.expansions,
            "path": None if self.search.path is None else [list(c) for c in self.search.path],
        }


class AdaptiveSelector:
    """Select GBFS vs A* from pre-search features; run only the chosen search.

    Selection uses the classifier and threshold only. It does **not** consult
    ground-truth labels, recorded A*/GBFS costs, or expansions.
    """

    def __init__(
        self,
        estimator: Any,
        *,
        feature_names: Sequence[str] = FEATURE_NAMES,
        threshold: float = 0.70,
    ) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"threshold must be in [0, 1]; got {threshold}")
        names = tuple(feature_names)
        if names != FEATURE_NAMES:
            raise ValueError(
                f"feature_names must match FEATURE_NAMES exactly;\n"
                f"  got: {list(names)}\n  expected: {list(FEATURE_NAMES)}"
            )
        self.estimator = estimator
        self.feature_names = names
        self.threshold = float(threshold)

    def _probability_positive(self, feature_vector: np.ndarray) -> float:
        proba = self.estimator.predict_proba(feature_vector)
        classes = list(self.estimator.classes_)
        if 1 not in classes:
            return 0.0
        return float(proba[0, classes.index(1)])

    def search(self, grid: Grid, start: Cell, goal: Cell) -> AdaptiveSearchResult:
        t0 = time.perf_counter()
        features = extract_features(grid, start, goal)
        t1 = time.perf_counter()

        vector = np.asarray(
            [[float(getattr(features, name)) for name in self.feature_names]],
            dtype=np.float64,
        )
        probability = self._probability_positive(vector)
        t2 = time.perf_counter()

        use_gbfs = probability >= self.threshold
        if use_gbfs:
            selected = "gbfs"
            result = gbfs(grid, start, goal, timed=True)
        else:
            selected = "astar"
            result = astar(grid, start, goal, timed=True)
        t3 = time.perf_counter()

        # Prefer the algorithm's own timer when available; fall back to wall span.
        search_seconds = (
            float(result.elapsed_seconds)
            if result.elapsed_seconds is not None
            else (t3 - t2)
        )
        return AdaptiveSearchResult(
            selected_algorithm=selected,
            probability_gbfs_optimal=probability,
            features=features,
            feature_extraction_seconds=t1 - t0,
            prediction_seconds=t2 - t1,
            search_seconds=search_seconds,
            total_seconds=(t1 - t0) + (t2 - t1) + search_seconds,
            search=result,
        )
