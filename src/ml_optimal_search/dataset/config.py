"""Dataset generation configuration (Phase 3)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence


DEFAULT_ENVIRONMENTS: tuple[str, ...] = ("random", "maze", "rooms")
DEFAULT_SIZES: tuple[int, ...] = (32, 64)
DEFAULT_RANDOM_DENSITIES: tuple[float, ...] = (0.10, 0.20, 0.30)


@dataclass(frozen=True)
class DatasetConfig:
    """Configuration for reproducible labeled-dataset generation.

    Default full experiment: 1,000 solvable instances per environment
    (random / maze / rooms) across sizes 32 and 64, for 3,000 total.
    Random maps also cycle densities 0.10 / 0.20 / 0.30.

    Maps and start/goal pairs are generated separately. Multiple maps are
    used per environment; ``pairs_per_map`` caps pairs drawn from one map.
    """

    master_seed: int = 0
    output_dir: Path = Path("artifacts/dataset")
    experiment_id: str = "phase3-full-3000"
    environments: tuple[str, ...] = DEFAULT_ENVIRONMENTS
    instances_per_environment: int = 1000
    sizes: tuple[int, ...] = DEFAULT_SIZES
    random_densities: tuple[float, ...] = DEFAULT_RANDOM_DENSITIES
    pairs_per_map: int = 20
    max_pair_attempts: int = 100
    max_map_attempts_factor: int = 5
    bfs_verify_count: int = 50
    rooms_num_rooms: int = 8
    rooms_min_size: int = 3
    rooms_max_size: int = 7
    dataset_filename: str = "dataset.csv"
    manifest_filename: str = "manifest.json"

    def __post_init__(self) -> None:
        if self.instances_per_environment < 1:
            raise ValueError("instances_per_environment must be >= 1")
        if not self.environments:
            raise ValueError("environments must be non-empty")
        unknown = set(self.environments) - {"random", "maze", "rooms"}
        if unknown:
            raise ValueError(f"unknown environments: {sorted(unknown)}")
        if not self.sizes or any(s < 3 for s in self.sizes):
            raise ValueError(f"sizes must be >= 3; got {self.sizes}")
        if self.pairs_per_map < 1:
            raise ValueError("pairs_per_map must be >= 1")
        if self.max_pair_attempts < 1:
            raise ValueError("max_pair_attempts must be >= 1")
        if self.max_map_attempts_factor < 1:
            raise ValueError("max_map_attempts_factor must be >= 1")
        if self.bfs_verify_count < 0:
            raise ValueError("bfs_verify_count must be >= 0")
        if "random" in self.environments:
            if not self.random_densities:
                raise ValueError("random_densities required when random env enabled")
            for d in self.random_densities:
                if not 0.0 <= d <= 1.0:
                    raise ValueError(f"density out of range: {d}")

    @property
    def total_requested_instances(self) -> int:
        return self.instances_per_environment * len(self.environments)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["output_dir"] = self.output_dir.as_posix()
        data["environments"] = list(self.environments)
        data["sizes"] = list(self.sizes)
        data["random_densities"] = list(self.random_densities)
        return data


def smoke_config(
    output_dir: Path,
    *,
    master_seed: int = 0,
    experiment_id: str = "phase3-smoke",
) -> DatasetConfig:
    """Tiny configurable dataset for tests and CLI smoke checks."""
    return DatasetConfig(
        master_seed=master_seed,
        output_dir=output_dir,
        experiment_id=experiment_id,
        environments=("random", "maze", "rooms"),
        instances_per_environment=2,
        sizes=(8, 10),
        random_densities=(0.20,),
        pairs_per_map=2,
        max_pair_attempts=50,
        max_map_attempts_factor=5,
        bfs_verify_count=2,
        rooms_num_rooms=3,
        rooms_min_size=3,
        rooms_max_size=4,
    )
