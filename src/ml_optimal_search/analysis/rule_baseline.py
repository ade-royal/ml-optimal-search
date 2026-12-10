"""Post-hoc exploratory domain-aware rule baseline.

If environment_type == maze: select GBFS; else select A*.

This baseline uses environment metadata excluded from the seven ML features.
It is NOT an equal-information comparison and was NOT a Phase 4/5 prespecified
baseline.
"""

from __future__ import annotations

from typing import Any

from ml_optimal_search.analysis.io_utils import EvalArtifacts, mean, median


LABEL = "Post-hoc exploratory domain-aware baseline."


def evaluate_maze_rule_baseline(artifacts: EvalArtifacts) -> dict[str, Any]:
    """Offline evaluation using recorded A*/GBFS outcomes only (no retrain)."""
    selected_expansions: list[float] = []
    selected_costs: list[float] = []
    optimal_costs: list[float] = []
    savings: list[float] = []
    chose_gbfs = 0

    for row in artifacts.rows:
        env = str(row["environment_type"])
        astar_exp = float(row["astar_expansions"])
        greedy_exp = float(row["greedy_expansions"])
        astar_cost = float(row["astar_cost"])
        greedy_cost = float(row["greedy_cost"])
        if env == "maze":
            sel_exp, sel_cost = greedy_exp, greedy_cost
            chose_gbfs += 1
        else:
            sel_exp, sel_cost = astar_exp, astar_cost
        selected_expansions.append(sel_exp)
        selected_costs.append(sel_cost)
        optimal_costs.append(astar_cost)
        savings.append(astar_exp - sel_exp)

    overhead = [c - o for c, o in zip(selected_costs, optimal_costs)]
    opt_rate = mean([1.0 if abs(h) < 1e-12 else 0.0 for h in overhead])

    rf = artifacts.summary["selector_random_forest_0.70"]
    dt = artifacts.summary["selector_decision_tree_0.70"]

    result = {
        "label": LABEL,
        "rule": 'if environment_type == "maze": GBFS else A*',
        "equal_information_comparison": False,
        "uses_environment_metadata": True,
        "n": len(artifacts.rows),
        "optimality_rate": opt_rate,
        "mean_expansions": mean(selected_expansions),
        "median_expansions": median(selected_expansions),
        "mean_expansion_savings_vs_astar": mean(savings),
        "mean_path_cost_overhead": mean(overhead),
        "max_path_cost_overhead": max(overhead) if overhead else float("nan"),
        "gbfs_assignment_rate": chose_gbfs / len(artifacts.rows),
        "comparison_to_frozen_selectors": {
            "random_forest_0.70": {
                "optimality_rate": rf["optimality_rate"],
                "mean_expansions": rf["mean_expansions"],
                "mean_expansion_savings_vs_astar": rf["mean_expansion_savings_vs_astar"],
            },
            "decision_tree_0.70": {
                "optimality_rate": dt["optimality_rate"],
                "mean_expansions": dt["mean_expansions"],
                "mean_expansion_savings_vs_astar": dt["mean_expansion_savings_vs_astar"],
            },
        },
        "interpretation_note": (
            "If this rule matches or exceeds ML selectors on held-out savings/"
            "optimality, environment structure (especially mazes) likely drives "
            "much of the observed benefit. This does not invalidate the ML "
            "experiment; it contextualizes where learning is necessary."
        ),
    }
    return result
