"""ASCII rendering for map previews (no visualization dependencies)."""

from __future__ import annotations

from ml_optimal_search.grid import Cell, Grid

LEGEND = (
    "Legend: '.' open  '#' blocked  'S' start  'G' goal  '*' start=goal"
)


def render_grid(
    grid: Grid,
    *,
    start: Cell | None = None,
    goal: Cell | None = None,
) -> str:
    """Return a multiline ASCII preview of ``grid``.

    Start/goal markers override open cells. Blocked start/goal is shown as ``#``
    only if those cells are blocked (callers should normally pass traversable
    endpoints).
    """
    lines: list[str] = []
    for r in range(grid.height):
        chars: list[str] = []
        for c in range(grid.width):
            cell = (r, c)
            if start is not None and goal is not None and cell == start == goal:
                chars.append("*")
            elif start is not None and cell == start:
                chars.append("S")
            elif goal is not None and cell == goal:
                chars.append("G")
            elif grid.is_blocked(cell):
                chars.append("#")
            else:
                chars.append(".")
        lines.append("".join(chars))
    return "\n".join(lines)
