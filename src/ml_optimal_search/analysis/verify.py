"""Recalculate Phase 5 metrics from per-instance rows and compare to summaries."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ml_optimal_search.analysis.io_utils import EvalArtifacts, mean, median


@dataclass(frozen=True)
class MetricCheck:
    name: str
    field: str
    expected: float
    recomputed: float
    abs_diff: float
    ok: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "field": self.field,
            "expected": self.expected,
            "recomputed": self.recomputed,
            "abs_diff": self.abs_diff,
            "ok": self.ok,
        }


def _recompute_approach(rows: list[dict[str, Any]], approach: str) -> dict[str, float]:
    if approach == "always_astar":
        expansions = [float(r["always_astar_expansions"]) for r in rows]
        costs = [float(r["astar_cost"]) for r in rows]
        runtimes = [float(r["always_astar_runtime"]) for r in rows]
        selected_opt = [1.0 for _ in rows]
        savings = [0.0 for _ in rows]
        overhead = [0.0 for _ in rows]
    elif approach == "always_gbfs":
        expansions = [float(r["always_gbfs_expansions"]) for r in rows]
        costs = [float(r["greedy_cost"]) for r in rows]
        runtimes = [float(r["always_gbfs_runtime"]) for r in rows]
        selected_opt = [1.0 if int(r["greedy_optimal"]) == 1 else 0.0 for r in rows]
        savings = [float(r["astar_expansions"] - r["always_gbfs_expansions"]) for r in rows]
        overhead = [float(r["greedy_cost"] - r["astar_cost"]) for r in rows]
    elif approach == "oracle":
        expansions = [float(r["oracle_expansions"]) for r in rows]
        costs = [
            float(r["greedy_cost"] if r["oracle_selected"] == "gbfs" else r["astar_cost"])
            for r in rows
        ]
        runtimes = []
        selected_opt = [1.0 for _ in rows]  # oracle always optimal by construction
        savings = [float(r["astar_expansions"] - r["oracle_expansions"]) for r in rows]
        overhead = [0.0 for _ in rows]
    elif approach.startswith("selector_random_forest"):
        expansions = [float(r["random_forest_expansions"]) for r in rows]
        costs = [float(r["random_forest_cost"]) for r in rows]
        runtimes = [float(r["random_forest_total_runtime"]) for r in rows]
        selected_opt = [
            1.0 if float(r["random_forest_cost"]) == float(r["astar_cost"]) else 0.0 for r in rows
        ]
        savings = [float(r["astar_expansions"] - r["random_forest_expansions"]) for r in rows]
        overhead = [float(r["random_forest_cost"] - r["astar_cost"]) for r in rows]
    elif approach.startswith("selector_decision_tree"):
        expansions = [float(r["decision_tree_expansions"]) for r in rows]
        costs = [float(r["decision_tree_cost"]) for r in rows]
        runtimes = [float(r["decision_tree_total_runtime"]) for r in rows]
        selected_opt = [
            1.0 if float(r["decision_tree_cost"]) == float(r["astar_cost"]) else 0.0 for r in rows
        ]
        savings = [float(r["astar_expansions"] - r["decision_tree_expansions"]) for r in rows]
        overhead = [float(r["decision_tree_cost"] - r["astar_cost"]) for r in rows]
    else:
        raise ValueError(f"unknown approach: {approach}")

    out = {
        "n": float(len(rows)),
        "optimality_rate": mean(selected_opt),
        "mean_expansions": mean(expansions),
        "median_expansions": median(expansions),
        "mean_expansion_savings_vs_astar": mean(savings),
        "mean_path_cost_overhead": mean(overhead),
        "max_path_cost_overhead": max(overhead) if overhead else float("nan"),
    }
    if runtimes:
        out["mean_total_runtime"] = mean(runtimes)
    return out


def verify_summary_metrics(
    artifacts: EvalArtifacts,
    *,
    atol: float = 1e-9,
) -> dict[str, Any]:
    """Compare published summary_metrics.json against recomputation from CSV."""
    checks: list[MetricCheck] = []
    for approach, published in artifacts.summary.items():
        recomputed = _recompute_approach(artifacts.rows, approach)
        for field, value in recomputed.items():
            if field not in published or published[field] is None:
                continue
            expected = float(published[field])
            diff = abs(expected - value)
            checks.append(
                MetricCheck(
                    name=approach,
                    field=field,
                    expected=expected,
                    recomputed=value,
                    abs_diff=diff,
                    ok=diff <= atol,
                )
            )

    env_counts: dict[str, int] = {}
    for row in artifacts.rows:
        env_counts[str(row["environment_type"])] = env_counts.get(str(row["environment_type"]), 0) + 1

    mismatches = [c.to_dict() for c in checks if not c.ok]
    return {
        "n_instances": len(artifacts.rows),
        "environment_counts": env_counts,
        "manifest_n_instances": artifacts.manifest.get("n_instances"),
        "manifest_environment_counts": artifacts.manifest.get("environment_counts"),
        "n_checks": len(checks),
        "n_mismatches": len(mismatches),
        "all_match": len(mismatches) == 0,
        "mismatches": mismatches,
        "checks": [c.to_dict() for c in checks],
    }
