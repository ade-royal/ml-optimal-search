"""Hindsight oracle baseline (non-deployable)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class OracleDecision:
    """Offline choice using recorded outcomes of both algorithms."""

    selected_algorithm: str  # "astar" or "gbfs"
    greedy_optimal: bool
    astar_expansions: int
    greedy_expansions: int
    selected_expansions: int
    selected_cost: int
    optimal_cost: int
    note: str = (
        "Hindsight oracle: uses recorded A* and GBFS outcomes; "
        "not a deployable online selector."
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected_algorithm": self.selected_algorithm,
            "greedy_optimal": self.greedy_optimal,
            "astar_expansions": self.astar_expansions,
            "greedy_expansions": self.greedy_expansions,
            "selected_expansions": self.selected_expansions,
            "selected_cost": self.selected_cost,
            "optimal_cost": self.optimal_cost,
            "note": self.note,
        }


def hindsight_oracle_decision(
    *,
    greedy_optimal: int | bool,
    astar_expansions: int,
    greedy_expansions: int,
    astar_cost: int,
    greedy_cost: int,
) -> OracleDecision:
    """Choose GBFS only if optimal and fewer expansions than A*; else A*.

    This baseline may inspect both algorithms' recorded results and is therefore
    **not** a deployable system.
    """
    is_opt = bool(int(greedy_optimal) == 1)
    use_gbfs = is_opt and int(greedy_expansions) < int(astar_expansions)
    if use_gbfs:
        return OracleDecision(
            selected_algorithm="gbfs",
            greedy_optimal=is_opt,
            astar_expansions=int(astar_expansions),
            greedy_expansions=int(greedy_expansions),
            selected_expansions=int(greedy_expansions),
            selected_cost=int(greedy_cost),
            optimal_cost=int(astar_cost),
        )
    return OracleDecision(
        selected_algorithm="astar",
        greedy_optimal=is_opt,
        astar_expansions=int(astar_expansions),
        greedy_expansions=int(greedy_expansions),
        selected_expansions=int(astar_expansions),
        selected_cost=int(astar_cost),
        optimal_cost=int(astar_cost),
    )
