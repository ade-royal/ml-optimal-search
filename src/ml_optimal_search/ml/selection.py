"""Validation-only model and threshold recommendation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

from ml_optimal_search.ml.thresholds import ThresholdReport

DEFAULT_OPTIMALITY_TARGET = 0.95


@dataclass(frozen=True)
class Recommendation:
    """Recommended operating point from validation data only."""

    model_name: str
    threshold: float
    meets_optimality_target: bool
    optimality_target: float
    selected_optimality_rate: float
    mean_expansion_savings_vs_astar: float
    mean_selected_expansions: float
    predicted_gbfs_fraction: float
    rationale: str
    candidates_meeting_target: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "threshold": self.threshold,
            "meets_optimality_target": self.meets_optimality_target,
            "optimality_target": self.optimality_target,
            "selected_optimality_rate": self.selected_optimality_rate,
            "mean_expansion_savings_vs_astar": self.mean_expansion_savings_vs_astar,
            "mean_selected_expansions": self.mean_selected_expansions,
            "predicted_gbfs_fraction": self.predicted_gbfs_fraction,
            "rationale": self.rationale,
            "candidates_meeting_target": self.candidates_meeting_target,
        }


def recommend_operating_point(
    model_threshold_reports: dict[str, Sequence[ThresholdReport]],
    *,
    optimality_target: float = DEFAULT_OPTIMALITY_TARGET,
) -> Recommendation:
    """Choose model+threshold on validation estimates.

    Conservative rule:
    1. Prefer configurations with selected_optimality_rate >= target.
    2. Among those, maximize mean expansion savings vs always-A*.
    3. If none meet the target, report the highest-optimality configuration
       honestly (not as a successful learned selector).
    """
    eligible: list[tuple[str, ThresholdReport]] = []
    all_pairs: list[tuple[str, ThresholdReport]] = []
    for model_name, reports in model_threshold_reports.items():
        for report in reports:
            all_pairs.append((model_name, report))
            if report.selected_optimality_rate >= optimality_target:
                eligible.append((model_name, report))

    if not all_pairs:
        raise ValueError("no threshold reports provided")

    if eligible:
        model_name, best = max(
            eligible,
            key=lambda pair: (
                pair[1].mean_expansion_savings_vs_astar,
                pair[1].selected_optimality_rate,
                -pair[1].threshold,
            ),
        )
        rationale = (
            f"Among {len(eligible)} validation configurations with offline "
            f"selected optimality >= {optimality_target:.0%}, chose "
            f"{model_name} @ threshold={best.threshold} for greatest mean "
            f"expansion savings vs always-A* "
            f"({best.mean_expansion_savings_vs_astar:.3f}). "
            "This is an experimental operating criterion, not a formal guarantee."
        )
        meets = True
    else:
        model_name, best = max(
            all_pairs,
            key=lambda pair: (
                pair[1].selected_optimality_rate,
                pair[1].mean_expansion_savings_vs_astar,
            ),
        )
        rationale = (
            f"No validation configuration reached the {optimality_target:.0%} "
            f"offline selected-optimality target. Highest observed was "
            f"{model_name} @ threshold={best.threshold} with rate "
            f"{best.selected_optimality_rate:.4f}. Always-A* remains the "
            "safe fallback; this is not presented as a successful selector."
        )
        meets = False

    return Recommendation(
        model_name=model_name,
        threshold=best.threshold,
        meets_optimality_target=meets,
        optimality_target=optimality_target,
        selected_optimality_rate=best.selected_optimality_rate,
        mean_expansion_savings_vs_astar=best.mean_expansion_savings_vs_astar,
        mean_selected_expansions=best.mean_selected_expansions,
        predicted_gbfs_fraction=best.predicted_gbfs_fraction,
        rationale=rationale,
        candidates_meeting_target=len(eligible),
    )
