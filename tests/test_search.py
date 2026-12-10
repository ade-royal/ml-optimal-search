"""Tests for BFS, A*, and GBFS on small grid fixtures."""

from __future__ import annotations

import random

import pytest

from ml_optimal_search.grid import Cell, Grid
from ml_optimal_search.search import SearchResult, astar, bfs, gbfs, manhattan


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
        assert b in grid.neighbors(a) or a in grid.neighbors(b)


# --- Explicit fixtures -------------------------------------------------------


def test_straight_open_path() -> None:
    grid = Grid.from_blocked(1, 5)  # single column
    start, goal = (0, 0), (4, 0)
    for algo in (bfs, astar, gbfs):
        result = algo(grid, start, goal)
        _assert_path_legal(grid, start, goal, result)
        assert result.cost == 4


def test_horizontal_open_path() -> None:
    grid = Grid.from_blocked(4, 1)
    start, goal = (0, 0), (0, 3)
    for algo in (bfs, astar, gbfs):
        result = algo(grid, start, goal)
        _assert_path_legal(grid, start, goal, result)
        assert result.cost == 3


def test_obstacle_detour() -> None:
    # 3x3 with center blocked: must go around.
    # . . .
    # . # .
    # . . .
    grid = Grid.from_blocked(3, 3, blocked=[(1, 1)])
    start, goal = (0, 0), (2, 2)
    for algo in (bfs, astar):
        result = algo(grid, start, goal)
        _assert_path_legal(grid, start, goal, result)
        assert result.cost == 4  # Manhattan through free space needs detour


def test_unreachable_goal() -> None:
    # Wall separates left and right.
    # . # .
    # . # .
    # . # .
    grid = Grid.from_blocked(3, 3, blocked=[(0, 1), (1, 1), (2, 1)])
    start, goal = (0, 0), (0, 2)
    for algo in (bfs, astar, gbfs):
        result = algo(grid, start, goal)
        assert result.found is False
        assert result.path is None
        assert result.cost is None
        assert result.expansions >= 0


def test_start_equals_goal() -> None:
    grid = Grid.from_blocked(3, 3, blocked=[(1, 1)])
    cell = (0, 0)
    for algo in (bfs, astar, gbfs):
        result = algo(grid, cell, cell)
        assert result.found is True
        assert result.path == [cell]
        assert result.cost == 0
        assert result.expansions == 0


def test_invalid_start_or_goal_blocked() -> None:
    grid = Grid.from_blocked(3, 3, blocked=[(1, 1)])
    with pytest.raises(ValueError):
        bfs(grid, (1, 1), (0, 0))
    with pytest.raises(ValueError):
        astar(grid, (0, 0), (1, 1))
    with pytest.raises(ValueError):
        gbfs(grid, (-1, 0), (2, 2))


def test_astar_matches_bfs_cost_on_detour() -> None:
    grid = Grid.from_blocked(5, 4, blocked=[(1, 1), (1, 2), (2, 2)])
    start, goal = (0, 0), (3, 3)
    bfs_r = bfs(grid, start, goal)
    astar_r = astar(grid, start, goal)
    assert bfs_r.found and astar_r.found
    assert bfs_r.cost == astar_r.cost
    _assert_path_legal(grid, start, goal, bfs_r)
    _assert_path_legal(grid, start, goal, astar_r)


def test_gbfs_can_be_suboptimal() -> None:
    """Fixture where greedy Manhattan guidance takes a longer route.

    Layout (S=start, G=goal, #=blocked, .=free)::

        # . . S . # #
        . # # . . . .
        . # . . . . .
        # . . . # . .
        . . . . G . .
        . . # # # . .
        . . . . . . .

    Optimal cost is 5; GBFS returns cost 7 on this instance. This documents
    that GBFS is not assumed to be optimal.
    """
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
    assert optimal.found and greedy.found
    assert optimal.cost is not None and greedy.cost is not None
    _assert_path_legal(grid, start, goal, optimal)
    _assert_path_legal(grid, start, goal, greedy)
    assert optimal.cost == 5
    assert greedy.cost == 7


def test_determinism_same_inputs() -> None:
    grid = Grid.from_blocked(
        6,
        5,
        blocked=[(1, 2), (2, 2), (3, 1), (3, 3)],
    )
    start, goal = (0, 0), (4, 5)
    for algo in (bfs, astar, gbfs):
        a = algo(grid, start, goal)
        b = algo(grid, start, goal)
        assert a == b


def test_timed_flag_sets_elapsed() -> None:
    grid = Grid.from_blocked(3, 3)
    result = astar(grid, (0, 0), (2, 2), timed=True)
    assert result.elapsed_seconds is not None
    assert result.elapsed_seconds >= 0.0
    untimed = astar(grid, (0, 0), (2, 2), timed=False)
    assert untimed.elapsed_seconds is None


# --- Seeded random fixtures (not all solvable) -------------------------------


def _random_grid(
    rng: random.Random,
    width: int,
    height: int,
    density: float,
) -> Grid:
    blocked: list[Cell] = []
    for r in range(height):
        for c in range(width):
            if rng.random() < density:
                blocked.append((r, c))
    return Grid.from_blocked(width, height, blocked=blocked)


def _random_traversable(rng: random.Random, grid: Grid) -> Cell | None:
    free = [
        (r, c)
        for r in range(grid.height)
        for c in range(grid.width)
        if grid.is_traversable((r, c))
    ]
    if not free:
        return None
    return rng.choice(free)


@pytest.mark.parametrize("seed", [0, 1, 2, 7, 11, 42, 99, 123, 256, 999])
def test_astar_matches_bfs_on_seeded_maps(seed: int) -> None:
    rng = random.Random(seed)
    grid = _random_grid(rng, width=8, height=8, density=0.25)
    start = _random_traversable(rng, grid)
    goal = _random_traversable(rng, grid)
    if start is None or goal is None:
        pytest.skip("no traversable cells")

    bfs_r = bfs(grid, start, goal)
    astar_r = astar(grid, start, goal)

    assert bfs_r.found == astar_r.found
    if not bfs_r.found:
        assert bfs_r.cost is None and astar_r.cost is None
        return

    assert bfs_r.cost == astar_r.cost
    _assert_path_legal(grid, start, goal, bfs_r)
    _assert_path_legal(grid, start, goal, astar_r)


@pytest.mark.parametrize("seed", [3, 5, 17])
def test_algorithms_deterministic_on_seeded_maps(seed: int) -> None:
    rng = random.Random(seed)
    grid = _random_grid(rng, width=7, height=6, density=0.2)
    start = _random_traversable(rng, grid)
    goal = _random_traversable(rng, grid)
    if start is None or goal is None:
        pytest.skip("no traversable cells")
    for algo in (bfs, astar, gbfs):
        assert algo(grid, start, goal) == algo(grid, start, goal)


def test_goal_not_counted_as_expansion_on_trivial_step() -> None:
    """One step away: expand start only; goal is not expanded."""
    grid = Grid.from_blocked(2, 1)
    start, goal = (0, 0), (0, 1)
    for algo in (bfs, astar, gbfs):
        result = algo(grid, start, goal)
        assert result.found
        assert result.cost == 1
        assert result.expansions == 1
