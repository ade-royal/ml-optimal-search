"""Phase 5 adaptive search evaluation."""

from ml_optimal_search.eval.config import (
    PRIMARY_MODEL,
    PRIMARY_THRESHOLD,
    SECONDARY_MODEL,
    SECONDARY_THRESHOLD,
)
from ml_optimal_search.eval.evaluate import EvalConfig, run_evaluation
from ml_optimal_search.eval.oracle import hindsight_oracle_decision
from ml_optimal_search.eval.selector import AdaptiveSelector, AdaptiveSearchResult

__all__ = [
    "AdaptiveSearchResult",
    "AdaptiveSelector",
    "EvalConfig",
    "PRIMARY_MODEL",
    "PRIMARY_THRESHOLD",
    "SECONDARY_MODEL",
    "SECONDARY_THRESHOLD",
    "hindsight_oracle_decision",
    "run_evaluation",
]
