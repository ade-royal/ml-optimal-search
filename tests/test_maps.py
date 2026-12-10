"""Tests for Phase 2 map generators, sampling, and metadata."""

from __future__ import annotations

import pytest

from ml_optimal_search.maps.maze import generate_maze, maze_is_perfect
from ml_optimal_search.maps.random_obstacles import generate_random_obstacles
from ml_optimal_search.maps.rooms import generate_rooms, rooms_are_connected
from ml_optimal_search.maps.sampling import PairSamplingError, sample_start_goal
from ml_optimal_search.maps.types import compute_map_id, derive_seed, obstacle_density
from ml_optimal_search.search import bfs
from ml_optimal_search.grid import Grid


# --- Random obstacles --------------------------------------------------------


def test_random_obstacles_deterministic() -> None:
    a = generate_random_obstacles(12, 10, seed=42, density=0.2)
    b = generate_random_obstacles(12, 10, seed=42, density=0.2)
    assert a.grid.blocked == b.grid.blocked
    assert a.map_id == b.map_id
    assert a.actual_obstacle_density == b.actual_obstacle_density


def test_random_obstacles_distinct_seeds_differ() -> None:
    a = generate_random_obstacles(16, 16, seed=1, density=0.3)
    b = generate_random_obstacles(16, 16, seed=2, density=0.3)
    assert a.grid.blocked != b.grid.blocked
    assert a.map_id != b.map_id


def test_random_obstacles_density_bounds_and_actual() -> None:
    gen = generate_random_obstacles(20, 20, seed=7, density=0.25)
    assert 0.0 <= gen.actual_obstacle_density <= 1.0
    assert gen.actual_obstacle_density == obstacle_density(gen.grid)
    # Finite-grid Bernoulli: actual density near target but not forced equal.
    assert abs(gen.actual_obstacle_density - 0.25) < 0.15


def test_random_obstacles_rejects_bad_args() -> None:
    with pytest.raises(ValueError):
        generate_random_obstacles(0, 8, seed=1, density=0.2)
    with pytest.raises(ValueError):
        generate_random_obstacles(8, 8, seed=1, density=1.5)


def test_random_supports_planned_sizes() -> None:
    for size in (32, 64):
        gen = generate_random_obstacles(size, size, seed=0, density=0.1)
        assert gen.grid.width == size
        assert gen.grid.height == size


# --- Maze --------------------------------------------------------------------


def test_maze_deterministic_and_perfect() -> None:
    a = generate_maze(15, 15, seed=3)
    b = generate_maze(15, 15, seed=3)
    assert a.grid.blocked == b.grid.blocked
    assert a.map_id == b.map_id
    assert maze_is_perfect(a.grid)


def test_maze_even_dimensions_reduced_to_odd() -> None:
    gen = generate_maze(16, 10, seed=5)
    assert gen.requested_width == 16
    assert gen.requested_height == 10
    assert gen.grid.width == 15
    assert gen.grid.height == 9
    assert maze_is_perfect(gen.grid)


def test_maze_rejects_too_small() -> None:
    with pytest.raises(ValueError):
        generate_maze(2, 5, seed=1)


def test_maze_distinct_seeds() -> None:
    a = generate_maze(11, 11, seed=1)
    b = generate_maze(11, 11, seed=2)
    assert a.grid.blocked != b.grid.blocked


def test_maze_planned_even_research_sizes() -> None:
    for size in (32, 64):
        gen = generate_maze(size, size, seed=9)
        assert gen.grid.width == size - 1
        assert gen.grid.height == size - 1
        assert maze_is_perfect(gen.grid)


# --- Rooms -------------------------------------------------------------------


def test_rooms_deterministic_and_connected() -> None:
    a = generate_rooms(20, 20, seed=11, num_rooms=5, min_room_size=3, max_room_size=5)
    b = generate_rooms(20, 20, seed=11, num_rooms=5, min_room_size=3, max_room_size=5)
    assert a.grid.blocked == b.grid.blocked
    assert a.map_id == b.map_id
    assert rooms_are_connected(a.grid)
    assert a.parameters["num_rooms_placed"] >= 1


def test_rooms_rejects_bad_args() -> None:
    with pytest.raises(ValueError):
        generate_rooms(4, 10, seed=1)
    with pytest.raises(ValueError):
        generate_rooms(10, 10, seed=1, num_rooms=0)
    with pytest.raises(ValueError):
        generate_rooms(10, 10, seed=1, min_room_size=5, max_room_size=3)


def test_rooms_planned_sizes() -> None:
    for size in (32, 64):
        gen = generate_rooms(size, size, seed=2, num_rooms=8)
        assert gen.grid.width == size
        assert rooms_are_connected(gen.grid)


# --- map_id / seeds ----------------------------------------------------------


def test_map_id_stable_and_not_python_hash() -> None:
    params = {"density": 0.2, "process": "independent_bernoulli"}
    a = compute_map_id("random", width=8, height=8, seed=1, parameters=params)
    b = compute_map_id("random", width=8, height=8, seed=1, parameters=params)
    assert a == b
    assert a.startswith("random-w8h8-s1-")
    c = compute_map_id("random", width=8, height=8, seed=2, parameters=params)
    assert a != c


def test_derive_seed_independent_streams() -> None:
    assert derive_seed("pair", 42) != 42
    assert derive_seed("pair", 42) == derive_seed("pair", 42)
    assert derive_seed("pair", 42) != derive_seed("layout", 42)


# --- Sampling ----------------------------------------------------------------


def test_sample_pair_distinct_and_deterministic() -> None:
    grid = generate_random_obstacles(10, 10, seed=1, density=0.15).grid
    a = sample_start_goal(grid, pair_seed=99)
    b = sample_start_goal(grid, pair_seed=99)
    assert a == b
    assert a.start != a.goal
    assert grid.is_traversable(a.start)
    assert grid.is_traversable(a.goal)
    assert a.solvable is None


def test_sample_solvable_pair_is_bfs_reachable() -> None:
    # Maze is always connected among open cells → solvable pairs exist.
    grid = generate_maze(15, 15, seed=4).grid
    sampled = sample_start_goal(
        grid, pair_seed=8, require_solvable=True, max_attempts=50
    )
    assert sampled.solvable is True
    assert bfs(grid, sampled.start, sampled.goal).found is True
    assert sampled.rejections >= 0
    assert sampled.attempts >= 1


def test_sample_fails_with_fewer_than_two_open_cells() -> None:
    # 2x2 all blocked except one cell.
    grid = Grid.from_blocked(2, 2, blocked=[(0, 1), (1, 0), (1, 1)])
    with pytest.raises(PairSamplingError, match="at least two"):
        sample_start_goal(grid, pair_seed=1)


def test_sample_solvable_bounded_failure() -> None:
    # Two open cells separated by a wall → never solvable.
    grid = Grid.from_blocked(
        3,
        1,
        blocked=[(0, 1)],
    )
    assert grid.is_traversable((0, 0))
    assert grid.is_traversable((0, 2))
    with pytest.raises(PairSamplingError, match="failed to find"):
        sample_start_goal(
            grid, pair_seed=0, require_solvable=True, max_attempts=5
        )


def test_sample_rejects_invalid_max_attempts() -> None:
    grid = generate_maze(9, 9, seed=1).grid
    with pytest.raises(PairSamplingError):
        sample_start_goal(grid, pair_seed=1, max_attempts=0)


def test_sampling_does_not_change_map() -> None:
    gen = generate_rooms(16, 16, seed=3, num_rooms=4)
    before = gen.grid.blocked
    sample_start_goal(gen.grid, pair_seed=1, require_solvable=True)
    after = generate_rooms(16, 16, seed=3, num_rooms=4).grid.blocked
    assert before == after
