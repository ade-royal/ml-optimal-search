"""Reproducible labeled dataset generation pipeline (Phase 3)."""

from __future__ import annotations

import platform
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Optional

from ml_optimal_search.version import __version__ as PACKAGE_VERSION
from ml_optimal_search.dataset.config import DatasetConfig
from ml_optimal_search.dataset.io import sha256_file, write_dataset_csv, write_manifest
from ml_optimal_search.dataset.schema import DATASET_COLUMNS, DETERMINISTIC_COLUMNS, RUNTIME_COLUMNS
from ml_optimal_search.features import FEATURE_DEFINITIONS_SUMMARY, extract_features
from ml_optimal_search.maps.maze import generate_maze
from ml_optimal_search.maps.random_obstacles import generate_random_obstacles
from ml_optimal_search.maps.rooms import generate_rooms
from ml_optimal_search.maps.sampling import PairSamplingError, sample_start_goal
from ml_optimal_search.maps.types import GeneratedMap, derive_seed
from ml_optimal_search.search import astar, bfs, gbfs


class DatasetGenerationError(RuntimeError):
    """Raised when the requested dataset cannot be produced under configured bounds."""


@dataclass
class GenerationStats:
    accepted: int = 0
    pair_sampling_attempts: int = 0
    pair_rejections: int = 0
    map_attempts: int = 0
    map_rejections: int = 0
    maps_used: int = 0
    bfs_verifications: int = 0
    by_environment: dict[str, int] = field(default_factory=dict)
    map_ids: set[str] = field(default_factory=set)

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "pair_sampling_attempts": self.pair_sampling_attempts,
            "pair_rejections": self.pair_rejections,
            "map_attempts": self.map_attempts,
            "map_rejections": self.map_rejections,
            "maps_used": self.maps_used,
            "distinct_map_ids": len(self.map_ids),
            "bfs_verifications": self.bfs_verifications,
            "by_environment": dict(self.by_environment),
        }


@dataclass(frozen=True)
class _Bucket:
    environment: str
    size: int
    density: Optional[float]
    target_instances: int
    label: str


def _allocate_counts(total: int, parts: int) -> list[int]:
    """Split ``total`` into ``parts`` non-negative ints differing by at most 1."""
    if parts < 1:
        raise ValueError("parts must be >= 1")
    base, rem = divmod(total, parts)
    return [base + (1 if i < rem else 0) for i in range(parts)]


def iter_buckets(config: DatasetConfig) -> Iterator[_Bucket]:
    """Yield generation buckets with exact instance quotas (no silent resizing)."""
    for env in config.environments:
        per_size = _allocate_counts(config.instances_per_environment, len(config.sizes))
        for size, size_quota in zip(config.sizes, per_size):
            if size_quota == 0:
                continue
            if env == "random":
                dens_counts = _allocate_counts(size_quota, len(config.random_densities))
                for density, n in zip(config.random_densities, dens_counts):
                    if n == 0:
                        continue
                    yield _Bucket(
                        environment=env,
                        size=size,
                        density=density,
                        target_instances=n,
                        label=f"{env}-s{size}-d{density}",
                    )
            else:
                yield _Bucket(
                    environment=env,
                    size=size,
                    density=None,
                    target_instances=size_quota,
                    label=f"{env}-s{size}",
                )


def _make_map(bucket: _Bucket, map_seed: int, config: DatasetConfig) -> GeneratedMap:
    if bucket.environment == "random":
        assert bucket.density is not None
        return generate_random_obstacles(
            bucket.size, bucket.size, map_seed, density=bucket.density
        )
    if bucket.environment == "maze":
        return generate_maze(bucket.size, bucket.size, map_seed)
    if bucket.environment == "rooms":
        return generate_rooms(
            bucket.size,
            bucket.size,
            map_seed,
            num_rooms=config.rooms_num_rooms,
            min_room_size=config.rooms_min_size,
            max_room_size=config.rooms_max_size,
        )
    raise DatasetGenerationError(f"unsupported environment: {bucket.environment}")


def _instance_id(map_id: str, pair_index: int) -> str:
    return f"{map_id}-p{pair_index:04d}"


def _build_row(
    *,
    generated: GeneratedMap,
    pair_seed: int,
    pair_index: int,
    start: tuple[int, int],
    goal: tuple[int, int],
    verify_bfs: bool,
) -> dict[str, Any]:
    grid = generated.grid
    features = extract_features(grid, start, goal)

    astar_r = astar(grid, start, goal, timed=True)
    greedy_r = gbfs(grid, start, goal, timed=True)

    if not astar_r.found or not greedy_r.found:
        raise DatasetGenerationError(
            f"search unexpectedly failed on accepted solvable instance "
            f"map_id={generated.map_id} start={start} goal={goal} "
            f"astar_found={astar_r.found} greedy_found={greedy_r.found}"
        )
    if astar_r.cost is None or greedy_r.cost is None:
        raise DatasetGenerationError("found path missing cost")
    if greedy_r.cost < astar_r.cost:
        raise DatasetGenerationError(
            f"GBFS cost {greedy_r.cost} < A* cost {astar_r.cost} (impossible if A* optimal)"
        )

    bfs_cost: Optional[int] = None
    bfs_verified = 0
    if verify_bfs:
        bfs_r = bfs(grid, start, goal, timed=False)
        if not bfs_r.found or bfs_r.cost != astar_r.cost:
            raise DatasetGenerationError(
                f"BFS verification failed: bfs_found={bfs_r.found} "
                f"bfs_cost={bfs_r.cost} astar_cost={astar_r.cost}"
            )
        bfs_cost = bfs_r.cost
        bfs_verified = 1

    greedy_optimal = 1 if greedy_r.cost == astar_r.cost else 0
    savings = astar_r.expansions - greedy_r.expansions

    row: dict[str, Any] = {
        "instance_id": _instance_id(generated.map_id, pair_index),
        "map_id": generated.map_id,
        "environment_type": generated.map_type,
        "map_seed": generated.seed,
        "pair_seed": pair_seed,
        "requested_width": generated.requested_width,
        "requested_height": generated.requested_height,
        "grid_width": grid.width,
        "grid_height": grid.height,
        "start_row": start[0],
        "start_col": start[1],
        "goal_row": goal[0],
        "goal_col": goal[1],
        **features.to_dict(),
        "astar_found": int(astar_r.found),
        "astar_cost": astar_r.cost,
        "astar_expansions": astar_r.expansions,
        "astar_runtime": astar_r.elapsed_seconds,
        "greedy_found": int(greedy_r.found),
        "greedy_cost": greedy_r.cost,
        "greedy_expansions": greedy_r.expansions,
        "greedy_runtime": greedy_r.elapsed_seconds,
        "greedy_optimal": greedy_optimal,
        "greedy_expansion_savings": savings,
        "bfs_verified": bfs_verified,
        "bfs_cost": "" if bfs_cost is None else bfs_cost,
    }
    return row


def generate_dataset(config: DatasetConfig) -> tuple[list[dict[str, Any]], GenerationStats, dict[str, Any]]:
    """Generate the labeled dataset rows, stats, and manifest payload (in memory)."""
    stats = GenerationStats()
    rows: list[dict[str, Any]] = []
    verify_budget = config.bfs_verify_count

    buckets = list(iter_buckets(config))
    if sum(b.target_instances for b in buckets) != config.total_requested_instances:
        raise DatasetGenerationError("internal bucket allocation does not sum to requested total")

    for bucket in buckets:
        needed = bucket.target_instances
        # Enough map attempts to support needed/pairs_per_map, with a safety factor.
        min_maps = max(1, (needed + config.pairs_per_map - 1) // config.pairs_per_map)
        max_maps = min_maps * config.max_map_attempts_factor
        accepted_in_bucket = 0
        map_index = 0

        while accepted_in_bucket < needed:
            if map_index >= max_maps:
                raise DatasetGenerationError(
                    f"failed to collect {needed} solvable instances for bucket "
                    f"{bucket.label} within {max_maps} map attempts "
                    f"(accepted={accepted_in_bucket}, pair_rejections={stats.pair_rejections}, "
                    f"map_rejections={stats.map_rejections}). "
                    f"Increase max_map_attempts_factor, pairs_per_map, or max_pair_attempts."
                )

            map_seed = derive_seed(
                f"map:{bucket.label}:{map_index}",
                config.master_seed,
            )
            stats.map_attempts += 1
            map_index += 1

            try:
                generated = _make_map(bucket, map_seed, config)
            except ValueError:
                stats.map_rejections += 1
                continue

            free = sum(
                1
                for r in range(generated.grid.height)
                for c in range(generated.grid.width)
                if generated.grid.is_traversable((r, c))
            )
            if free < 2:
                stats.map_rejections += 1
                continue

            pairs_accepted_on_map = 0
            used_pairs: set[tuple[tuple[int, int], tuple[int, int]]] = set()
            pair_slot = 0
            # Try several pair seeds per map up to pairs_per_map successes or exhaustion.
            max_pair_slots = config.pairs_per_map * 3
            while (
                pairs_accepted_on_map < config.pairs_per_map
                and accepted_in_bucket < needed
                and pair_slot < max_pair_slots
            ):
                pair_seed = derive_seed(
                    f"pair:{generated.map_id}:{pair_slot}",
                    config.master_seed,
                )
                pair_slot += 1
                try:
                    sampled = sample_start_goal(
                        generated.grid,
                        pair_seed,
                        require_solvable=True,
                        max_attempts=config.max_pair_attempts,
                    )
                except PairSamplingError as exc:
                    # Count full attempt budget as rejections for this seed.
                    stats.pair_sampling_attempts += config.max_pair_attempts
                    stats.pair_rejections += config.max_pair_attempts
                    # If the map cannot yield any solvable pair, abandon the map.
                    if "at least two" in str(exc):
                        break
                    continue

                stats.pair_sampling_attempts += sampled.attempts
                stats.pair_rejections += sampled.rejections
                key = (sampled.start, sampled.goal)
                if key in used_pairs:
                    continue
                used_pairs.add(key)

                do_verify = verify_budget > 0
                row = _build_row(
                    generated=generated,
                    pair_seed=pair_seed,
                    pair_index=pairs_accepted_on_map,
                    start=sampled.start,
                    goal=sampled.goal,
                    verify_bfs=do_verify,
                )
                if do_verify:
                    verify_budget -= 1
                    stats.bfs_verifications += 1

                rows.append(row)
                stats.accepted += 1
                stats.by_environment[bucket.environment] = (
                    stats.by_environment.get(bucket.environment, 0) + 1
                )
                stats.map_ids.add(generated.map_id)
                pairs_accepted_on_map += 1
                accepted_in_bucket += 1

            if pairs_accepted_on_map == 0:
                stats.map_rejections += 1
            else:
                stats.maps_used += 1

    # Stable output ordering: by environment, then map_id, then instance_id.
    env_order = {e: i for i, e in enumerate(config.environments)}
    rows.sort(
        key=lambda r: (
            env_order.get(r["environment_type"], 999),
            r["map_id"],
            r["instance_id"],
        )
    )

    if len(rows) != config.total_requested_instances:
        raise DatasetGenerationError(
            f"internal error: produced {len(rows)} rows but requested "
            f"{config.total_requested_instances}"
        )

    manifest = {
        "experiment_id": config.experiment_id,
        "package_version": PACKAGE_VERSION,
        "python_version": platform.python_version(),
        "platform_system": platform.system(),
        "generator_version_maps": "phase2-v1",
        "seed_derivation": (
            "map_seed = derive_seed('map:{bucket}:{map_index}', master_seed); "
            "pair_seed = derive_seed('pair:{map_id}:{pair_slot}', master_seed); "
            "SHA-256 based, not Python hash()"
        ),
        "master_seed": config.master_seed,
        "config": config.to_dict(),
        "feature_definitions": FEATURE_DEFINITIONS_SUMMARY,
        "search": {
            "algorithms": ["astar", "gbfs"],
            "heuristic": "manhattan",
            "optimal_cost_reference": "astar",
            "bfs_verification_count": config.bfs_verify_count,
            "expansion_convention": (
                "Count when a non-stale frontier node is dequeued and neighbors "
                "are examined; goal is not counted; start==goal yields 0."
            ),
            "label": "greedy_optimal = 1 iff greedy_cost == astar_cost",
        },
        "dataset_columns": list(DATASET_COLUMNS),
        "deterministic_columns": list(DETERMINISTIC_COLUMNS),
        "runtime_columns": list(RUNTIME_COLUMNS),
        "reproducibility_notes": (
            "Deterministic columns and labels reproduce given the same package "
            "version, config, and master_seed. Runtime columns vary by machine "
            "and load; the CSV SHA-256 therefore may differ across runs even "
            "when labels match."
        ),
        "output_files": {
            "dataset_csv": config.dataset_filename,
            "manifest_json": config.manifest_filename,
        },
        "stats": stats.to_dict(),
        # Filled after writing CSV:
        "dataset_sha256": None,
    }
    return rows, stats, manifest


def run_dataset_generation(config: DatasetConfig) -> dict[str, Any]:
    """Generate, write CSV+manifest, return the finalized manifest dict."""
    rows, stats, manifest = generate_dataset(config)
    out_dir = Path(config.output_dir)
    csv_path = out_dir / config.dataset_filename
    manifest_path = out_dir / config.manifest_filename

    write_dataset_csv(csv_path, rows)
    digest = sha256_file(csv_path)
    manifest["dataset_sha256"] = digest
    manifest["stats"] = stats.to_dict()
    write_manifest(manifest_path, manifest)
    return manifest
