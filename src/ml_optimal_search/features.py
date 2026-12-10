"""Pre-search feature extraction (Phase 3).

All features are computed from the grid and start/goal only. They do **not**
depend on A*, GBFS, or BFS search outcomes.

Feature definitions
-------------------
``grid_width`` / ``grid_height``
    Actual ``Grid`` dimensions (not necessarily the requested generator sizes;
    mazes may shrink even requests to the largest odd size <= request).

``obstacle_density``
    ``len(blocked) / (width * height)``.

``manhattan_distance``
    ``|start_row - goal_row| + |start_col - goal_col|``.

``start_local_density`` / ``goal_local_density``
    5x5 neighborhood centered on the cell (offsets in ``{-2,-1,0,1,2}``).
    The center cell and any out-of-bounds cells are **excluded**.
    Value = (blocked cells among remaining neighbors) / (number of in-bounds
    non-center neighbors). If that denominator is 0 (degenerate tiny grids),
    the density is defined as ``0.0``.

``obstacle_clustering``
    Among all unique undirected 4-neighbor adjacent cell pairs in the full
    rectangle (horizontal pairs: ``height * (width - 1)``; vertical pairs:
    ``width * (height - 1)``), the fraction where **both** cells are blocked.
    Denominator = ``height * (width - 1) + width * (height - 1)``.
    If the denominator is 0 (e.g. 1x1), the value is ``0.0``.

All returned values are finite floats or ints (no NaN/Inf).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

from ml_optimal_search.grid import Cell, Grid
from ml_optimal_search.maps.types import obstacle_density as grid_obstacle_density
from ml_optimal_search.search import manhattan

FEATURE_NAMES: tuple[str, ...] = (
    "grid_width",
    "grid_height",
    "obstacle_density",
    "manhattan_distance",
    "start_local_density",
    "goal_local_density",
    "obstacle_clustering",
)

_LOCAL_RADIUS = 2  # 5x5 window: center +/- 2


def _require_finite(name: str, value: float | int) -> float | int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"feature {name} must be int or float; got {type(value)}")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"feature {name} must be finite; got {value}")
    return value


def local_obstacle_density(grid: Grid, center: Cell, *, radius: int = _LOCAL_RADIUS) -> float:
    """Blocked fraction in a (2*radius+1)^2 window excluding center and OOB cells."""
    if radius < 0:
        raise ValueError(f"radius must be >= 0; got {radius}")
    if not grid.in_bounds(center):
        raise ValueError(f"center {center} is outside the grid")

    cr, cc = center
    blocked = 0
    valid = 0
    for dr in range(-radius, radius + 1):
        for dc in range(-radius, radius + 1):
            if dr == 0 and dc == 0:
                continue
            cell = (cr + dr, cc + dc)
            if not grid.in_bounds(cell):
                continue
            valid += 1
            if grid.is_blocked(cell):
                blocked += 1
    if valid == 0:
        return 0.0
    return blocked / valid


def obstacle_clustering(grid: Grid) -> float:
    """Fraction of in-bounds orthogonal adjacent pairs that are both blocked."""
    width, height = grid.width, grid.height
    denominator = height * max(width - 1, 0) + width * max(height - 1, 0)
    if denominator == 0:
        return 0.0

    both_blocked = 0
    for r in range(height):
        for c in range(width - 1):
            a, b = (r, c), (r, c + 1)
            if grid.is_blocked(a) and grid.is_blocked(b):
                both_blocked += 1
    for r in range(height - 1):
        for c in range(width):
            a, b = (r, c), (r + 1, c)
            if grid.is_blocked(a) and grid.is_blocked(b):
                both_blocked += 1
    return both_blocked / denominator


@dataclass(frozen=True)
class InstanceFeatures:
    """The seven pre-search features for one start/goal instance."""

    grid_width: int
    grid_height: int
    obstacle_density: float
    manhattan_distance: int
    start_local_density: float
    goal_local_density: float
    obstacle_clustering: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_features(grid: Grid, start: Cell, goal: Cell) -> InstanceFeatures:
    """Extract the seven AGENTS.md pre-search features (deterministic)."""
    grid.validate_endpoints(start, goal)

    features = InstanceFeatures(
        grid_width=grid.width,
        grid_height=grid.height,
        obstacle_density=float(grid_obstacle_density(grid)),
        manhattan_distance=int(manhattan(start, goal)),
        start_local_density=float(local_obstacle_density(grid, start)),
        goal_local_density=float(local_obstacle_density(grid, goal)),
        obstacle_clustering=float(obstacle_clustering(grid)),
    )
    for name in FEATURE_NAMES:
        _require_finite(name, getattr(features, name))
    return features


FEATURE_DEFINITIONS_SUMMARY = {
    "grid_width": "Actual grid width in cells.",
    "grid_height": "Actual grid height in cells.",
    "obstacle_density": "len(blocked) / (width * height).",
    "manhattan_distance": "|dr| + |dc| between start and goal.",
    "start_local_density": (
        "5x5 window about start; exclude center and OOB; blocked/valid neighbors."
    ),
    "goal_local_density": (
        "5x5 window about goal; exclude center and OOB; blocked/valid neighbors."
    ),
    "obstacle_clustering": (
        "Both-blocked fraction of undirected orthogonal adjacent pairs; "
        "denominator = height*(width-1) + width*(height-1)."
    ),
}
