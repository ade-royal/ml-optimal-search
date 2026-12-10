"""Independent Bernoulli obstacle maps."""

from __future__ import annotations

import random
from typing import Any

from ml_optimal_search.grid import Cell, Grid
from ml_optimal_search.maps.types import GeneratedMap, compute_map_id, obstacle_density

MAP_TYPE = "random"
DEFAULT_DENSITIES = (0.10, 0.20, 0.30)


def generate_random_obstacles(
    width: int,
    height: int,
    seed: int,
    *,
    density: float = 0.20,
) -> GeneratedMap:
    """Generate a grid where each cell is blocked independently with probability ``density``.

    Parameters
    ----------
    width, height:
        Grid dimensions; must be >= 1. Planned research sizes include 32 and 64.
    seed:
        Layout seed for a local ``random.Random`` (not the global RNG).
    density:
        Target obstacle probability in ``[0, 1]``. Planned levels: 0.10, 0.20, 0.30.
        Actual density is recorded and may differ due to finite-grid sampling.

    Notes
    -----
    This generator does **not** guarantee connectivity or a path between arbitrary
    cells. Start/goal sampling is separate (see ``sample_start_goal``).
    """
    if width < 1 or height < 1:
        raise ValueError(f"width and height must be >= 1; got {width}x{height}")
    if not 0.0 <= density <= 1.0:
        raise ValueError(f"density must be in [0, 1]; got {density}")

    rng = random.Random(seed)
    blocked: list[Cell] = []
    # Row-major deterministic scan so layout depends only on seed + density.
    for r in range(height):
        for c in range(width):
            if rng.random() < density:
                blocked.append((r, c))

    grid = Grid.from_blocked(width, height, blocked=blocked)
    parameters: dict[str, Any] = {
        "density": density,
        "process": "independent_bernoulli",
    }
    map_id = compute_map_id(
        MAP_TYPE,
        width=width,
        height=height,
        seed=seed,
        parameters=parameters,
    )
    return GeneratedMap(
        map_id=map_id,
        map_type=MAP_TYPE,
        grid=grid,
        seed=seed,
        parameters=parameters,
        actual_obstacle_density=obstacle_density(grid),
        requested_width=width,
        requested_height=height,
    )
