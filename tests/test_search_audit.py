"""Regression audit tests for Phase 1 search correctness (AGENTS.md).

These tests lock in properties verified by a focused correctness audit:
A* vs BFS costs, unreachable termination, path legality, expansion convention,
determinism, and GBFS frontier/parent validity. They do not implement Phase 2.
"""

from __future__ import annotations

import random
from collections import deque

import pytest

from ml_optimal_search.grid import Cell, Grid
from ml_optimal_search.search import SearchResult, astar, bfs, gbfs, manhattan

ALGOS = (bfs, astar, gbfs)


def _random_grid(rng: random.Random, width: int, height: int, density: float) -> Grid:
    blocked = [
        (r, c)
        for r in range(height)
        for c in range(width)
        if rng.random() < density
    ]
    return Grid.from_blocked(width, height, blocked=blocked)


def _free_cells(grid: Grid) -> list[Cell]:
    return [
        (r, c)
        for r in range(grid.height)
        for c in range(grid.width)
        if grid.is_traversable((r, c))
    ]


def _assert_path_legal(grid: Grid, start: Cell, goal: Cell, result: SearchResult) -> None:
    assert result.found is True
    assert result.path is not None
    assert result.cost is not None
    path = result.path
    assert path[0] == start
    assert path[-1] == goal
    assert result.cost == len(path) - 1
    for cell in path:
        assert grid.is_traversable(cell)
    for a, b in zip(path, path[1:]):
        assert manhattan(a, b) == 1
        assert b in grid.neighbors(a)


def _assert_unfound(result: SearchResult) -> None:
    assert result.found is False
    assert result.path is None
    assert result.cost is None
    assert result.expansions >= 0


def _reachable_size(grid: Grid, start: Cell) -> int:
    seen: set[Cell] = {start}
    queue: deque[Cell] = deque([start])
    while queue:
        current = queue.popleft()
        for nxt in grid.neighbors(current):
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    return len(seen)


def test_astar_matches_bfs_on_100_plus_seeded_8x8() -> None:
    """Compare A* costs to BFS on >=100 seeded 8x8 maps with varying density."""
    densities = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    n_instances = 120
    compared = 0
    solvable = 0
    unreachable = 0

    for i in range(n_instances):
        seed = 10_000 + i
        rng = random.Random(seed)
        density = densities[i % len(densities)]
        grid = _random_grid(rng, width=8, height=8, density=density)
        free = _free_cells(grid)
        if not free:
            continue
        start = rng.choice(free)
        goal = rng.choice(free)

        bfs_r = bfs(grid, start, goal)
        astar_r = astar(grid, start, goal)
        gbfs_r = gbfs(grid, start, goal)
        compared += 1

        assert bfs_r.found == astar_r.found
        assert bfs_r.cost == astar_r.cost

        if not bfs_r.found:
            unreachable += 1
            _assert_unfound(bfs_r)
            _assert_unfound(astar_r)
            _assert_unfound(gbfs_r)
            continue

        solvable += 1
        _assert_path_legal(grid, start, goal, bfs_r)
        _assert_path_legal(grid, start, goal, astar_r)
        _assert_path_legal(grid, start, goal, gbfs_r)
        # GBFS may be suboptimal, but never better than the BFS optimum.
        assert gbfs_r.cost is not None and bfs_r.cost is not None
        assert gbfs_r.cost >= bfs_r.cost

    assert compared >= 100
    assert solvable > 0
    assert unreachable > 0


def test_unreachable_terminates_for_all_algorithms() -> None:
    """Full vertical wall: all algorithms report no path and finite expansions."""
    grid = Grid.from_blocked(5, 5, blocked=[(r, 2) for r in range(5)])
    start, goal = (0, 0), (0, 4)
    component = _reachable_size(grid, start)
    assert component == 10  # left half only

    for algo in ALGOS:
        result = algo(grid, start, goal)
        _assert_unfound(result)
        # Every reachable cell is expanded; goal is never reached/expanded.
        assert result.expansions == component


def test_seeded_unreachable_instances_agree() -> None:
    """On random instances where BFS fails, A* and GBFS also fail cleanly."""
    seen_unreachable = 0
    for seed in range(200, 400):
        rng = random.Random(seed)
        grid = _random_grid(rng, 8, 8, density=0.45)
        free = _free_cells(grid)
        if len(free) < 2:
            continue
        start = rng.choice(free)
        goal = rng.choice(free)
        bfs_r = bfs(grid, start, goal)
        if bfs_r.found:
            continue
        seen_unreachable += 1
        for algo in ALGOS:
            _assert_unfound(algo(grid, start, goal))
    assert seen_unreachable >= 10


def test_goal_excluded_from_expansions_consistently() -> None:
    """Goal is never counted: one-step paths expand only the start."""
    grid = Grid.from_blocked(2, 1)
    start, goal = (0, 0), (0, 1)
    for algo in ALGOS:
        result = algo(grid, start, goal)
        assert result.found is True
        assert result.cost == 1
        assert result.expansions == 1

    # Open corridor: expand each path cell except the goal.
    corridor = Grid.from_blocked(8, 1)
    for algo in ALGOS:
        result = algo(corridor, (0, 0), (0, 7))
        assert result.found is True
        assert result.cost == 7
        assert result.expansions == 7


def test_determinism_repeated_runs_seeded_8x8() -> None:
    densities = [0.1, 0.25, 0.4]
    for i in range(40):
        rng = random.Random(20_000 + i)
        grid = _random_grid(rng, 8, 8, densities[i % len(densities)])
        free = _free_cells(grid)
        if not free:
            continue
        start = rng.choice(free)
        goal = rng.choice(free)
        for algo in ALGOS:
            assert algo(grid, start, goal) == algo(grid, start, goal)


def test_gbfs_frontier_produces_valid_tree_paths() -> None:
    """GBFS must not emit duplicate-driven illegal paths on high-tie open grids."""
    grid = Grid.from_blocked(10, 10)
    start, goal = (0, 0), (9, 9)
    first = gbfs(grid, start, goal)
    second = gbfs(grid, start, goal)
    assert first == second
    _assert_path_legal(grid, start, goal, first)
    # Path cells are unique in a tree path from start (no cycles).
    assert first.path is not None
    assert len(first.path) == len(set(first.path))


def test_gbfs_parent_links_form_valid_walk_under_obstacles() -> None:
    """First-discovery parents may be suboptimal but must remain a legal walk."""
    # Known suboptimal fixture from Phase 1 tests.
    blocked = [
        (0, 0),
        (0, 5),
        (0, 6),
        (1, 1),
        (1, 2),
        (2, 1),
        (3, 0),
        (3, 4),
        (5, 2),
        (5, 3),
        (5, 4),
    ]
    grid = Grid.from_blocked(7, 7, blocked=blocked)
    start, goal = (0, 3), (4, 4)
    optimal = bfs(grid, start, goal)
    greedy = gbfs(grid, start, goal)
    _assert_path_legal(grid, start, goal, greedy)
    assert optimal.cost is not None and greedy.cost is not None
    assert greedy.cost > optimal.cost
