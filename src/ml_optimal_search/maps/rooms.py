"""Room-and-corridor map generation."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from ml_optimal_search.grid import Cell, Grid
from ml_optimal_search.maps.types import GeneratedMap, compute_map_id, obstacle_density

MAP_TYPE = "rooms"


@dataclass(frozen=True)
class Room:
    """Inclusive-exclusive rectangle: rows ``[r0, r1)``, cols ``[c0, c1)``."""

    r0: int
    c0: int
    r1: int
    c1: int

    def center(self) -> Cell:
        return ((self.r0 + self.r1 - 1) // 2, (self.c0 + self.c1 - 1) // 2)

    def cells(self) -> list[Cell]:
        return [(r, c) for r in range(self.r0, self.r1) for c in range(self.c0, self.c1)]

    def intersects(self, other: Room, *, margin: int = 1) -> bool:
        """True if rectangles overlap when expanded by ``margin`` on each side."""
        return not (
            self.r1 + margin <= other.r0
            or other.r1 + margin <= self.r0
            or self.c1 + margin <= other.c0
            or other.c1 + margin <= self.c0
        )


def _carve_room(open_cells: set[Cell], room: Room) -> None:
    open_cells.update(room.cells())


def _carve_corridor(open_cells: set[Cell], a: Cell, b: Cell, rng: random.Random) -> None:
    """Carve an L-shaped orthogonal corridor between centers ``a`` and ``b``."""
    (r1, c1), (r2, c2) = a, b
    if rng.random() < 0.5:
        # Horizontal then vertical.
        r, c = r1, c1
        step = 1 if c2 >= c else -1
        while c != c2:
            c += step
            open_cells.add((r, c))
        step = 1 if r2 >= r else -1
        while r != r2:
            r += step
            open_cells.add((r, c))
    else:
        # Vertical then horizontal.
        r, c = r1, c1
        step = 1 if r2 >= r else -1
        while r != r2:
            r += step
            open_cells.add((r, c))
        step = 1 if c2 >= c else -1
        while c != c2:
            c += step
            open_cells.add((r, c))
    open_cells.add(a)
    open_cells.add(b)


def generate_rooms(
    width: int,
    height: int,
    seed: int,
    *,
    num_rooms: int = 6,
    min_room_size: int = 3,
    max_room_size: int = 7,
    placement_attempts: int = 50,
) -> GeneratedMap:
    """Generate open rectangular rooms connected by L-shaped corridors.

    Parameters
    ----------
    width, height:
        Grid dimensions; must be >= 5. Planned research sizes include 32 and 64.
    seed:
        Layout seed for a local ``random.Random``.
    num_rooms:
        Target number of rooms (at least 1). Placement may yield fewer if the
        grid is crowded; at least one room is always placed when sizes fit.
    min_room_size, max_room_size:
        Inclusive room side-length bounds (in cells). Must satisfy
        ``1 <= min_room_size <= max_room_size`` and fit inside the grid.
    placement_attempts:
        Maximum placement tries per room before giving up on that room.

    Connectivity guarantee
    ----------------------
    Successfully placed rooms are linked by corridors in index order into a
    **chain / spanning path** (room 0–1, 1–2, …). Together with room interiors,
    this guarantees that **all carved open cells form a single 4-connected
    component** (every room center is reachable from every other).

    If only one room fits, the open region is that room alone (still connected).

    Obstacle density is recorded after carving and is **not** forced to match
    random-obstacle density targets.

    Raises
    ------
    ValueError
        On invalid dimensions/parameters, or if no room can be placed.
    """
    if width < 5 or height < 5:
        raise ValueError(f"rooms maps require width and height >= 5; got {width}x{height}")
    if num_rooms < 1:
        raise ValueError(f"num_rooms must be >= 1; got {num_rooms}")
    if min_room_size < 1 or max_room_size < min_room_size:
        raise ValueError(
            f"require 1 <= min_room_size <= max_room_size; "
            f"got min={min_room_size}, max={max_room_size}"
        )
    if max_room_size > width or max_room_size > height:
        raise ValueError(
            f"max_room_size {max_room_size} exceeds grid {width}x{height}"
        )
    if placement_attempts < 1:
        raise ValueError(f"placement_attempts must be >= 1; got {placement_attempts}")

    rng = random.Random(seed)
    rooms: list[Room] = []

    def _random_room() -> Room:
        rw = rng.randint(min_room_size, min(max_room_size, width))
        rh = rng.randint(min_room_size, min(max_room_size, height))
        # Prefer a one-cell border when the room fits strictly inside.
        max_r0 = height - rh
        max_c0 = width - rw
        if max_r0 >= 2 and max_c0 >= 2:
            r0 = rng.randint(1, max_r0 - 1)
            c0 = rng.randint(1, max_c0 - 1)
        else:
            r0 = rng.randint(0, max_r0)
            c0 = rng.randint(0, max_c0)
        return Room(r0, c0, r0 + rh, c0 + rw)

    for room_index in range(num_rooms):
        placed = False
        for _ in range(placement_attempts):
            candidate = _random_room()
            if any(candidate.intersects(existing) for existing in rooms):
                continue
            rooms.append(candidate)
            placed = True
            break
        if placed:
            continue
        if room_index == 0:
            # Force a valid first room so generation never returns an empty map.
            rw = min(max_room_size, width)
            rh = min(max_room_size, height)
            rw = max(min_room_size, rw)
            rh = max(min_room_size, rh)
            if rw > width or rh > height:
                raise ValueError(
                    f"cannot place any room of size in [{min_room_size}, {max_room_size}] "
                    f"on {width}x{height}"
                )
            r0 = 1 if height - rh >= 2 else 0
            c0 = 1 if width - rw >= 2 else 0
            rooms.append(Room(r0, c0, r0 + rh, c0 + rw))
        else:
            # Could not place this additional room; keep what we have.
            break

    if not rooms:
        raise ValueError(
            f"failed to place any room on {width}x{height} with "
            f"size in [{min_room_size}, {max_room_size}]"
        )

    open_cells: set[Cell] = set()
    for room in rooms:
        _carve_room(open_cells, room)

    for i in range(len(rooms) - 1):
        _carve_corridor(open_cells, rooms[i].center(), rooms[i + 1].center(), rng)

    blocked = [
        (r, c)
        for r in range(height)
        for c in range(width)
        if (r, c) not in open_cells
    ]
    grid = Grid.from_blocked(width, height, blocked=blocked)

    parameters: dict[str, Any] = {
        "num_rooms_requested": num_rooms,
        "num_rooms_placed": len(rooms),
        "min_room_size": min_room_size,
        "max_room_size": max_room_size,
        "placement_attempts": placement_attempts,
        "corridor_style": "l_shaped",
        "connectivity": "spanning_path_through_room_centers",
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


def rooms_are_connected(grid: Grid) -> bool:
    """Return True if all traversable cells form one 4-connected component."""
    open_cells = [
        (r, c)
        for r in range(grid.height)
        for c in range(grid.width)
        if grid.is_traversable((r, c))
    ]
    if not open_cells:
        return False
    start = open_cells[0]
    seen: set[Cell] = {start}
    stack = [start]
    while stack:
        current = stack.pop()
        for nxt in grid.neighbors(current):
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    return len(seen) == len(open_cells)
