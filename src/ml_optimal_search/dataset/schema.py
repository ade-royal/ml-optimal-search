"""Dataset column schema and instance row helpers."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from ml_optimal_search.features import FEATURE_NAMES

# Columns that must match across repeated runs (runtimes excluded).
# The seven ML features (FEATURE_NAMES) include actual grid_width/grid_height.
DETERMINISTIC_COLUMNS: tuple[str, ...] = (
    "instance_id",
    "map_id",
    "environment_type",
    "map_seed",
    "pair_seed",
    "requested_width",
    "requested_height",
    "start_row",
    "start_col",
    "goal_row",
    "goal_col",
    *FEATURE_NAMES,
    "astar_found",
    "astar_cost",
    "astar_expansions",
    "greedy_found",
    "greedy_cost",
    "greedy_expansions",
    "greedy_optimal",
    "greedy_expansion_savings",
    "bfs_verified",
    "bfs_cost",
)

RUNTIME_COLUMNS: tuple[str, ...] = (
    "astar_runtime",
    "greedy_runtime",
)

DATASET_COLUMNS: tuple[str, ...] = DETERMINISTIC_COLUMNS + RUNTIME_COLUMNS

# Sanity: no duplicate headers.
assert len(DATASET_COLUMNS) == len(set(DATASET_COLUMNS)), DATASET_COLUMNS


def row_values(row: Mapping[str, Any], columns: Sequence[str] = DATASET_COLUMNS) -> list[Any]:
    """Return row values in ``columns`` order; raises if a column is missing."""
    missing = [c for c in columns if c not in row]
    if missing:
        raise KeyError(f"dataset row missing columns: {missing}")
    return [row[c] for c in columns]
