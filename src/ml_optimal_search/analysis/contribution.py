"""Environment contribution to aggregate expansion savings."""

from __future__ import annotations

from typing import Any

from ml_optimal_search.analysis.io_utils import EvalArtifacts, mean


def environment_contribution(artifacts: EvalArtifacts) -> dict[str, Any]:
    """Quantify how much each environment contributes to RF/DT expansion savings."""
    rows = artifacts.rows
    envs = sorted({str(r["environment_type"]) for r in rows})

    def _stats(env_rows: list[dict[str, Any]], selector: str) -> dict[str, Any]:
        astar = [float(r["astar_expansions"]) for r in env_rows]
        gbfs = [float(r["greedy_expansions"]) for r in env_rows]
        if selector == "random_forest":
            sel = [float(r["random_forest_expansions"]) for r in env_rows]
            costs = [float(r["random_forest_cost"]) for r in env_rows]
        else:
            sel = [float(r["decision_tree_expansions"]) for r in env_rows]
            costs = [float(r["decision_tree_cost"]) for r in env_rows]
        opt = [1.0 if c == float(r["astar_cost"]) else 0.0 for c, r in zip(costs, env_rows)]
        savings = [a - s for a, s in zip(astar, sel)]
        return {
            "n": len(env_rows),
            "astar_mean_expansions": mean(astar),
            "gbfs_mean_expansions": mean(gbfs),
            "selector_mean_expansions": mean(sel),
            "selector_optimality_rate": mean(opt),
            "mean_savings_vs_astar": mean(savings),
            "aggregate_savings": sum(savings),
        }

    out: dict[str, Any] = {"by_environment": {}, "notes": [
        "Perfect mazes have unique simple paths under the implemented 4-neighbor "
        "unit-cost search, so GBFS returns an optimal path on every solvable maze "
        "instance. High maze optimality is a structural property, not evidence of "
        "learned prediction skill."
    ]}
    for selector in ("random_forest", "decision_tree"):
        env_stats = {}
        total_agg = 0.0
        for env in envs:
            env_rows = [r for r in rows if str(r["environment_type"]) == env]
            stats = _stats(env_rows, selector)
            env_stats[env] = stats
            total_agg += stats["aggregate_savings"]
        for env, stats in env_stats.items():
            if abs(total_agg) < 1e-12:
                pct = 0.0
            else:
                pct = 100.0 * stats["aggregate_savings"] / total_agg
            stats["pct_of_total_aggregate_savings"] = pct
        out["by_environment"][selector] = {
            "environments": env_stats,
            "total_aggregate_savings": total_agg,
        }
    return out
