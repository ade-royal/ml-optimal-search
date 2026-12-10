"""Start/goal sampling, kept separate from layout generation."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Optional

from ml_optimal_search.grid import Cell, Grid
from ml_optimal_search.search import bfs


class PairSamplingError(ValueError):
    """Raised when start/goal sampling cannot satisfy the requested constraints."""


@dataclass(frozen=True)
class PairSamplingResult:
    """Outcome of sampling a start/goal pair on a fixed map."""

    start: Cell
    goal: Cell
    pair_seed: int
    require_solvable: bool
    attempts: int
    rejections: int
    solvable: Optional[bool]


def _traversable_cells(grid: Grid) -> list[Cell]:
    return [
        (r, c)
        for r in range(grid.height)
        for c in range(grid.width)
        if grid.is_traversable((r, c))
    ]


def sample_start_goal(
    grid: Grid,
    pair_seed: int,
    *,
    require_solvable: bool = False,
    max_attempts: int = 100,
) -> PairSamplingResult:
    """Sample distinct traversable start and goal cells.

    Layout generation is intentionally separate: callers pass an existing
    ``Grid`` and an independent ``pair_seed``. Maps are never regenerated here.

    Parameters
    ----------
    grid:
        Fixed map layout.
    pair_seed:
        Seed for a local ``random.Random`` instance (not the global RNG).
    require_solvable:
        If True, reject pairs with no BFS path until success or ``max_attempts``.
    max_attempts:
        Maximum distinct-pair draws when ``require_solvable`` is True.
        Must be >= 1.

    Raises
    ------
    PairSamplingError
        If fewer than two traversable cells exist, arguments are invalid, or
        no solvable pair is found within ``max_attempts``.
    """
    if max_attempts < 1:
        raise PairSamplingError(f"max_attempts must be >= 1; got {max_attempts}")

    free = _traversable_cells(grid)
    if len(free) < 2:
        raise PairSamplingError(
            f"need at least two traversable cells to sample a distinct start/goal; "
            f"found {len(free)}"
        )

    rng = random.Random(pair_seed)
    attempts = 0
    rejections = 0

    if not require_solvable:
        start, goal = rng.sample(free, 2)
        attempts = 1
        return PairSamplingResult(
            start=start,
            goal=goal,
            pair_seed=pair_seed,
            require_solvable=False,
            attempts=attempts,
            rejections=0,
            solvable=None,
        )

    # Solvable sampling: bounded attempts; do not regenerate the map.
    # Shuffle a copy once for deterministic iteration order under the seed,
    # then draw with rng.sample for each attempt.
    for _ in range(max_attempts):
        attempts += 1
        start, goal = rng.sample(free, 2)
        result = bfs(grid, start, goal)
        if result.found:
            return PairSamplingResult(
                start=start,
                goal=goal,
                pair_seed=pair_seed,
                require_solvable=True,
                attempts=attempts,
                rejections=rejections,
                solvable=True,
            )
        rejections += 1

    raise PairSamplingError(
        f"failed to find a BFS-solvable distinct start/goal pair within "
        f"{max_attempts} attempts (rejections={rejections}, pair_seed={pair_seed})"
    )
