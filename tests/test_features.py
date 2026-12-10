"""Tests for Phase 3 pre-search feature extraction."""

from __future__ import annotations

import math

import pytest

from ml_optimal_search.features import (
    extract_features,
    local_obstacle_density,
    obstacle_clustering,
)
from ml_optimal_search.grid import Grid
from ml_optimal_search.maps.maze import generate_maze


def test_features_on_hand_grid() -> None:
    # 3x3 with center blocked:
    # . . .
    # . # .
    # . . .
    grid = Grid.from_blocked(3, 3, blocked=[(1, 1)])
    start, goal = (0, 0), (2, 2)
    feats = extract_features(grid, start, goal)
    assert feats.grid_width == 3
    assert feats.grid_height == 3
    assert feats.obstacle_density == pytest.approx(1 / 9)
    assert feats.manhattan_distance == 4
    # 5x5 about corner (0,0): in-bounds non-center = (0,1),(1,0),(1,1),(0,2),(1,2),(2,0),(2,1),(2,2)
    # wait radius 2 on 3x3 from (0,0): all other 8 cells are in bounds.
    # blocked among them: only (1,1) -> 1/8
    assert feats.start_local_density == pytest.approx(1 / 8)
    assert feats.goal_local_density == pytest.approx(1 / 8)
    # Adjacent pairs: horiz 3*2=6, vert 3*2=6, total 12. Both-blocked pairs: 0
    assert feats.obstacle_clustering == pytest.approx(0.0)


def test_local_density_boundary_and_center_exclusion() -> None:
    grid = Grid.from_blocked(5, 5, blocked=[(0, 1), (1, 0), (2, 2)])
    # Center (2,2): 5x5 covers whole grid; exclude center; 24 neighbors; blocked among them: (0,1),(1,0) only (2,2 excluded)
    dens = local_obstacle_density(grid, (2, 2))
    assert dens == pytest.approx(2 / 24)


def test_clustering_known_denominator() -> None:
    # 2x2 all blocked: horiz pairs=2, vert pairs=2, denom=4, all both-blocked -> 1.0
    grid = Grid.from_blocked(2, 2, blocked=[(0, 0), (0, 1), (1, 0), (1, 1)])
    assert obstacle_clustering(grid) == pytest.approx(1.0)
    # 1x1: denom 0 -> 0.0
    tiny = Grid.from_blocked(1, 1)
    assert obstacle_clustering(tiny) == 0.0


def test_features_finite_and_deterministic() -> None:
    grid = Grid.from_blocked(4, 4, blocked=[(1, 1), (1, 2), (2, 1)])
    a = extract_features(grid, (0, 0), (3, 3))
    b = extract_features(grid, (0, 0), (3, 3))
    assert a == b
    for value in a.to_dict().values():
        assert math.isfinite(float(value))


def test_features_use_actual_maze_dimensions() -> None:
    generated = generate_maze(16, 16, seed=3)
    # Even request -> odd actual
    assert generated.requested_width == 16
    assert generated.grid.width == 15
    free = next(
        (r, c)
        for r in range(generated.grid.height)
        for c in range(generated.grid.width)
        if generated.grid.is_traversable((r, c))
    )
    # pick another open cell
    others = [
        (r, c)
        for r in range(generated.grid.height)
        for c in range(generated.grid.width)
        if generated.grid.is_traversable((r, c)) and (r, c) != free
    ]
    goal = others[0]
    feats = extract_features(generated.grid, free, goal)
    assert feats.grid_width == 15
    assert feats.grid_height == 15
