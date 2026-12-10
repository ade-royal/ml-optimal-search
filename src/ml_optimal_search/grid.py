"""Immutable rectangular grid with four-neighbor connectivity."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

# Cell = (row, col). Rows increase downward; columns increase rightward.
Cell = tuple[int, int]

# Deterministic neighbor order: North, East, South, West.
_NEIGHBOR_DELTAS: tuple[Cell, ...] = ((-1, 0), (0, 1), (1, 0), (0, -1))


@dataclass(frozen=True)
class Grid:
    """Rectangular unit-cost grid with impassable blocked cells.

    Coordinates are ``(row, col)`` with ``0 <= row < height`` and
    ``0 <= col < width``. Movement is four-neighbor only (no diagonals).
    Neighbor enumeration order is fixed: North, East, South, West.
    """

    width: int
    height: int
    blocked: frozenset[Cell]

    def __post_init__(self) -> None:
        if self.width < 1 or self.height < 1:
            raise ValueError(
                f"Grid dimensions must be positive; got width={self.width}, height={self.height}"
            )
        for cell in self.blocked:
            if not self.in_bounds(cell):
                raise ValueError(f"Blocked cell {cell} is outside the grid bounds")

    @classmethod
    def from_blocked(
        cls,
        width: int,
        height: int,
        blocked: Iterable[Cell] | None = None,
    ) -> Grid:
        """Build a grid from dimensions and an optional iterable of blocked cells."""
        return cls(width=width, height=height, blocked=frozenset(blocked or ()))

    def in_bounds(self, cell: Cell) -> bool:
        row, col = cell
        return 0 <= row < self.height and 0 <= col < self.width

    def is_blocked(self, cell: Cell) -> bool:
        return cell in self.blocked

    def is_traversable(self, cell: Cell) -> bool:
        return self.in_bounds(cell) and not self.is_blocked(cell)

    def neighbors(self, cell: Cell) -> list[Cell]:
        """Return traversable 4-neighbors in North, East, South, West order."""
        row, col = cell
        result: list[Cell] = []
        for dr, dc in _NEIGHBOR_DELTAS:
            nxt = (row + dr, col + dc)
            if self.is_traversable(nxt):
                result.append(nxt)
        return result

    def validate_endpoints(self, start: Cell, goal: Cell) -> None:
        """Raise ``ValueError`` if start or goal is out of bounds or blocked."""
        for name, cell in (("start", start), ("goal", goal)):
            if not self.in_bounds(cell):
                raise ValueError(f"{name} {cell} is outside the grid bounds")
            if self.is_blocked(cell):
                raise ValueError(f"{name} {cell} is blocked")
