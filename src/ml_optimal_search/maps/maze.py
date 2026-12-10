"""Perfect maze generation via recursive backtracking (DFS carving)."""

from __future__ import annotations

import random
from typing import Any

from ml_optimal_search.grid import Cell, Grid
from ml_optimal_search.maps.types import GeneratedMap, compute_map_id, obstacle_density

MAP_TYPE = "maze"

# Neighbor deltas for carving: step by 2 so walls remain between passages.
_CARVE_DELTAS: tuple[Cell, ...] = ((-2, 0), (0, 2), (2, 0), (0, -2))


def _largest_odd_at_most(n: int) -> int:
    if n < 3:
        raise ValueError(f"maze dimension must be >= 3; got {n}")
    return n if n % 2 == 1 else n - 1


def generate_maze(
    width: int,
    height: int,
    seed: int,
) -> GeneratedMap:
    """Generate a perfect maze (passage graph is a tree) using DFS carving.

    Dimension / parity policy
    -------------------------
    Perfect mazes are carved on an **odd** width and height so that passages sit
    on odd coordinates with walls between them. If the caller requests an even
    dimension, it is reduced to the largest odd integer ``<=`` the request
    (for example, 32 → 31, 64 → 63). Requested and actual sizes are both stored
    in the returned ``GeneratedMap``.

    Minimum size is 3×3 (after parity adjustment).

    Invariant
    ---------
    Open (traversable) cells form a single 4-connected component whose dual
    adjacency graph is a **tree**: ``edges == open_cells - 1``. Consequently
    there is exactly one simple path between any pair of open cells, and the
    maze contains corridors, turns, and dead ends.

    Connectivity of open cells is guaranteed. Obstacle density is an outcome of
    the maze structure, not a configured target—do not expect it to match random
    -obstacle densities.
    """
    requested_width, requested_height = width, height
    width = _largest_odd_at_most(width)
    height = _largest_odd_at_most(height)

    # Start with all walls; carve passages at odd coordinates.
    blocked: set[Cell] = {(r, c) for r in range(height) for c in range(width)}
    rng = random.Random(seed)

    start_r = 1
    start_c = 1
    blocked.discard((start_r, start_c))

    stack: list[Cell] = [(start_r, start_c)]
    while stack:
        r, c = stack[-1]
        candidates: list[Cell] = []
        for dr, dc in _CARVE_DELTAS:
            nr, nc = r + dr, c + dc
            if 0 < nr < height and 0 < nc < width and (nr, nc) in blocked:
                candidates.append((nr, nc))
        if not candidates:
            stack.pop()
            continue
        nr, nc = candidates[rng.randrange(len(candidates))]
        # Remove wall between current and chosen neighbor.
        wall = (r + (nr - r) // 2, c + (nc - c) // 2)
        blocked.discard(wall)
        blocked.discard((nr, nc))
        stack.append((nr, nc))

    grid = Grid.from_blocked(width, height, blocked=blocked)
    parameters: dict[str, Any] = {
        "algorithm": "recursive_backtracking_dfs",
        "parity_policy": "largest_odd_at_most_requested",
        "passage_coords": "odd_row_and_odd_col",
    }
    map_id = compute_map_id(
        MAP_TYPE,
        width=width,
        height=height,
        seed=seed,
        parameters={
            **parameters,
            "requested_width": requested_width,
            "requested_height": requested_height,
        },
    )
    return GeneratedMap(
        map_id=map_id,
        map_type=MAP_TYPE,
        grid=grid,
        seed=seed,
        parameters={
            **parameters,
            "requested_width": requested_width,
            "requested_height": requested_height,
        },
        actual_obstacle_density=obstacle_density(grid),
        requested_width=requested_width,
        requested_height=requested_height,
    )


def maze_is_perfect(grid: Grid) -> bool:
    """Return True if open cells are connected and form a tree (perfect maze)."""
    open_cells = [
        (r, c)
        for r in range(grid.height)
        for c in range(grid.width)
        if grid.is_traversable((r, c))
    ]
    if not open_cells:
        return False

    # Count undirected 4-neighbor edges among open cells.
    edge_count = 0
    for cell in open_cells:
        for nxt in grid.neighbors(cell):
            if cell < nxt:  # count each undirected edge once
                edge_count += 1

    # Connectivity via BFS/DFS from first open cell.
    start = open_cells[0]
    seen: set[Cell] = {start}
    stack = [start]
    while stack:
        current = stack.pop()
        for nxt in grid.neighbors(current):
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)

    return len(seen) == len(open_cells) and edge_count == len(open_cells) - 1
