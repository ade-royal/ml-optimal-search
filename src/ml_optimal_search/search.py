"""BFS reference, A*, and Greedy Best-First Search on unit-cost grids.

Expansion convention
--------------------
An *expansion* is counted when a non-stale frontier node is dequeued **and**
its neighbors are examined. Stale heap entries are skipped without counting.
When the goal is dequeued we terminate without examining neighbors, so the
goal is **not** counted as an expansion. If ``start == goal``, the search
returns immediately with ``expansions == 0``.

Tie-breaking (deterministic)
----------------------------
Neighbors are always generated in North, East, South, West order (see
``Grid.neighbors``). Priority-queue ties:

- **A***: ``(f, h, row, col)`` — smaller ``f`` first; among equal ``f``,
  smaller Manhattan ``h``; then smaller row; then smaller column.
- **GBFS**: ``(h, row, col)`` — smaller ``h`` first; then row; then column.
- **BFS**: FIFO queue; neighbor push order follows ``Grid.neighbors``.

GBFS is **not** guaranteed to return a shortest path.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from heapq import heappop, heappush
from typing import Optional

from ml_optimal_search.grid import Cell, Grid


@dataclass(frozen=True)
class SearchResult:
    """Structured outcome of a pathfinding run."""

    found: bool
    path: Optional[list[Cell]]
    cost: Optional[int]
    expansions: int
    elapsed_seconds: Optional[float] = None


def manhattan(a: Cell, b: Cell) -> int:
    """Manhattan distance between two cells (admissible on 4-neighbor grids)."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _reconstruct(came_from: dict[Cell, Cell], start: Cell, goal: Cell) -> list[Cell]:
    path = [goal]
    current = goal
    while current != start:
        current = came_from[current]
        path.append(current)
    path.reverse()
    return path


def _empty_result(*, elapsed: Optional[float], expansions: int) -> SearchResult:
    return SearchResult(
        found=False,
        path=None,
        cost=None,
        expansions=expansions,
        elapsed_seconds=elapsed,
    )


def _trivial_result(start: Cell, *, elapsed: Optional[float]) -> SearchResult:
    return SearchResult(
        found=True,
        path=[start],
        cost=0,
        expansions=0,
        elapsed_seconds=elapsed,
    )


def bfs(grid: Grid, start: Cell, goal: Cell, *, timed: bool = False) -> SearchResult:
    """Breadth-first search: independent optimal unit-cost shortest-path reference."""
    grid.validate_endpoints(start, goal)
    t0 = time.perf_counter() if timed else None

    if start == goal:
        elapsed = (time.perf_counter() - t0) if t0 is not None else None
        return _trivial_result(start, elapsed=elapsed)

    came_from: dict[Cell, Cell] = {}
    visited: set[Cell] = {start}
    queue: deque[Cell] = deque([start])
    expansions = 0

    while queue:
        current = queue.popleft()
        # Expand: examine neighbors of a valid frontier node.
        expansions += 1
        for nxt in grid.neighbors(current):
            if nxt in visited:
                continue
            visited.add(nxt)
            came_from[nxt] = current
            if nxt == goal:
                # Goal discovered via a neighbor link; not expanded.
                path = _reconstruct(came_from, start, goal)
                elapsed = (time.perf_counter() - t0) if t0 is not None else None
                return SearchResult(
                    found=True,
                    path=path,
                    cost=len(path) - 1,
                    expansions=expansions,
                    elapsed_seconds=elapsed,
                )
            queue.append(nxt)

    elapsed = (time.perf_counter() - t0) if t0 is not None else None
    return _empty_result(elapsed=elapsed, expansions=expansions)


def astar(grid: Grid, start: Cell, goal: Cell, *, timed: bool = False) -> SearchResult:
    """A* with Manhattan heuristic, g-score improvements, and stale-entry skipping."""
    grid.validate_endpoints(start, goal)
    t0 = time.perf_counter() if timed else None

    if start == goal:
        elapsed = (time.perf_counter() - t0) if t0 is not None else None
        return _trivial_result(start, elapsed=elapsed)

    # Heap entries: (f, h, row, col, g, cell)
    open_heap: list[tuple[int, int, int, int, int, Cell]] = []
    g_score: dict[Cell, int] = {start: 0}
    came_from: dict[Cell, Cell] = {}
    expanded: set[Cell] = set()
    h_start = manhattan(start, goal)
    heappush(open_heap, (h_start, h_start, start[0], start[1], 0, start))
    expansions = 0

    while open_heap:
        _f, _h, _row, _col, g, current = heappop(open_heap)
        # Stale entry: a better g was recorded after this was pushed.
        if g > g_score[current]:
            continue
        if current in expanded:
            continue

        if current == goal:
            # Goal dequeued; terminate without examining neighbors (not an expansion).
            path = _reconstruct(came_from, start, goal)
            elapsed = (time.perf_counter() - t0) if t0 is not None else None
            return SearchResult(
                found=True,
                path=path,
                cost=len(path) - 1,
                expansions=expansions,
                elapsed_seconds=elapsed,
            )

        expanded.add(current)
        expansions += 1
        for nxt in grid.neighbors(current):
            tentative_g = g + 1
            prior = g_score.get(nxt)
            if prior is not None and tentative_g >= prior:
                continue
            g_score[nxt] = tentative_g
            came_from[nxt] = current
            h_n = manhattan(nxt, goal)
            heappush(open_heap, (tentative_g + h_n, h_n, nxt[0], nxt[1], tentative_g, nxt))

    elapsed = (time.perf_counter() - t0) if t0 is not None else None
    return _empty_result(elapsed=elapsed, expansions=expansions)


def gbfs(grid: Grid, start: Cell, goal: Cell, *, timed: bool = False) -> SearchResult:
    """Greedy Best-First Search with Manhattan heuristic (may be suboptimal)."""
    grid.validate_endpoints(start, goal)
    t0 = time.perf_counter() if timed else None

    if start == goal:
        elapsed = (time.perf_counter() - t0) if t0 is not None else None
        return _trivial_result(start, elapsed=elapsed)

    # Heap entries: (h, row, col, cell)
    open_heap: list[tuple[int, int, int, Cell]] = []
    closed: set[Cell] = set()
    came_from: dict[Cell, Cell] = {}
    heappush(open_heap, (manhattan(start, goal), start[0], start[1], start))
    in_open: set[Cell] = {start}
    expansions = 0

    while open_heap:
        h, row, col, current = heappop(open_heap)
        in_open.discard(current)

        if current in closed:
            continue

        if current == goal:
            path = _reconstruct(came_from, start, goal)
            elapsed = (time.perf_counter() - t0) if t0 is not None else None
            return SearchResult(
                found=True,
                path=path,
                cost=len(path) - 1,
                expansions=expansions,
                elapsed_seconds=elapsed,
            )

        closed.add(current)
        expansions += 1
        for nxt in grid.neighbors(current):
            if nxt in closed or nxt in in_open:
                continue
            came_from[nxt] = current
            heappush(open_heap, (manhattan(nxt, goal), nxt[0], nxt[1], nxt))
            in_open.add(nxt)

    elapsed = (time.perf_counter() - t0) if t0 is not None else None
    return _empty_result(elapsed=elapsed, expansions=expansions)
