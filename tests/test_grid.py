"""Tests for the immutable grid representation."""

from __future__ import annotations

import pytest

from ml_optimal_search.grid import Grid


def test_dimensions_and_blocked() -> None:
    grid = Grid.from_blocked(3, 2, blocked=[(0, 1)])
    assert grid.width == 3
    assert grid.height == 2
    assert grid.is_blocked((0, 1))
    assert grid.is_traversable((0, 0))
    assert not grid.is_traversable((0, 1))
    assert not grid.in_bounds((2, 0))


def test_rejects_nonpositive_dimensions() -> None:
    with pytest.raises(ValueError):
        Grid.from_blocked(0, 3)
    with pytest.raises(ValueError):
        Grid.from_blocked(3, -1)


def test_rejects_blocked_out_of_bounds() -> None:
    with pytest.raises(ValueError):
        Grid.from_blocked(2, 2, blocked=[(2, 0)])


def test_neighbor_order_nesw() -> None:
    grid = Grid.from_blocked(3, 3)
    # Center cell: North, East, South, West.
    assert grid.neighbors((1, 1)) == [(0, 1), (1, 2), (2, 1), (1, 0)]


def test_neighbors_skip_blocked_and_edges() -> None:
    grid = Grid.from_blocked(3, 3, blocked=[(0, 1), (1, 2)])
    assert grid.neighbors((1, 1)) == [(2, 1), (1, 0)]
    assert grid.neighbors((0, 0)) == [(1, 0)]


def test_validate_endpoints() -> None:
    grid = Grid.from_blocked(3, 3, blocked=[(1, 1)])
    grid.validate_endpoints((0, 0), (2, 2))
    with pytest.raises(ValueError, match="start"):
        grid.validate_endpoints((-1, 0), (2, 2))
    with pytest.raises(ValueError, match="goal"):
        grid.validate_endpoints((0, 0), (1, 1))
