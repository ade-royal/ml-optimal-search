"""Rebuild grids from Phase 3 dataset rows for live search evaluation."""

from __future__ import annotations

from typing import Any, Mapping

from ml_optimal_search.dataset.config import DEFAULT_RANDOM_DENSITIES
from ml_optimal_search.grid import Grid
from ml_optimal_search.maps.maze import generate_maze
from ml_optimal_search.maps.random_obstacles import generate_random_obstacles
from ml_optimal_search.maps.rooms import generate_rooms
from ml_optimal_search.maps.types import GeneratedMap


class MapReconstructionError(ValueError):
    """Raised when a dataset map cannot be regenerated to match map_id."""


def reconstruct_map(
    row: Mapping[str, Any],
    *,
    random_densities: tuple[float, ...] = DEFAULT_RANDOM_DENSITIES,
    rooms_num_rooms: int = 8,
    rooms_min_size: int = 3,
    rooms_max_size: int = 7,
) -> GeneratedMap:
    """Regenerate the map layout that produced ``row['map_id']``.

    Uses stored ``map_seed``, environment type, and requested dimensions.
    For random maps, tries the Phase 3 density schedule until ``map_id`` matches.
    """
    env = str(row["environment_type"])
    seed = int(row["map_seed"])
    width = int(row["requested_width"])
    height = int(row["requested_height"])
    expected_id = str(row["map_id"])

    candidates: list[GeneratedMap] = []
    if env == "maze":
        candidates.append(generate_maze(width, height, seed))
    elif env == "rooms":
        candidates.append(
            generate_rooms(
                width,
                height,
                seed,
                num_rooms=rooms_num_rooms,
                min_room_size=rooms_min_size,
                max_room_size=rooms_max_size,
            )
        )
    elif env == "random":
        for density in random_densities:
            candidates.append(
                generate_random_obstacles(width, height, seed, density=density)
            )
    else:
        raise MapReconstructionError(f"unknown environment_type: {env}")

    for generated in candidates:
        if generated.map_id == expected_id:
            if generated.grid.width != int(row["grid_width"]) or generated.grid.height != int(
                row["grid_height"]
            ):
                raise MapReconstructionError(
                    f"dimension mismatch for {expected_id}: "
                    f"got {generated.grid.width}x{generated.grid.height}, "
                    f"row has {row['grid_width']}x{row['grid_height']}"
                )
            return generated

    raise MapReconstructionError(
        f"could not reconstruct map_id={expected_id} "
        f"(env={env}, seed={seed}, size={width}x{height})"
    )


class MapCache:
    """Cache reconstructed grids by map_id."""

    def __init__(self, **reconstruct_kwargs: Any) -> None:
        self._kwargs = reconstruct_kwargs
        self._cache: dict[str, Grid] = {}

    def get(self, row: Mapping[str, Any]) -> Grid:
        map_id = str(row["map_id"])
        if map_id not in self._cache:
            self._cache[map_id] = reconstruct_map(row, **self._kwargs).grid
        return self._cache[map_id]
