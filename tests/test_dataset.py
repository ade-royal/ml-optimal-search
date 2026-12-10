"""Tests for Phase 3 dataset generation and labeling."""

from __future__ import annotations

from pathlib import Path

import pytest

from ml_optimal_search.dataset.config import DatasetConfig, smoke_config
from ml_optimal_search.dataset.io import load_manifest, read_dataset_csv, sha256_file
from ml_optimal_search.dataset.pipeline import (
    DatasetGenerationError,
    generate_dataset,
    run_dataset_generation,
)
from ml_optimal_search.dataset.schema import DATASET_COLUMNS, DETERMINISTIC_COLUMNS
from ml_optimal_search.maps.sampling import PairSamplingError, sample_start_goal
from ml_optimal_search.grid import Grid


def _tiny_config(tmp_path: Path, **overrides) -> DatasetConfig:
    base = smoke_config(tmp_path / "ds", master_seed=0)
    data = base.to_dict()
    data["output_dir"] = tmp_path / "ds"
    data.update(overrides)
    data["environments"] = tuple(data["environments"])
    data["sizes"] = tuple(data["sizes"])
    data["random_densities"] = tuple(data["random_densities"])
    data["output_dir"] = Path(data["output_dir"])
    return DatasetConfig(**data)


def test_dataset_column_order_and_counts(tmp_path: Path) -> None:
    cfg = _tiny_config(tmp_path)
    manifest = run_dataset_generation(cfg)
    csv_path = cfg.output_dir / cfg.dataset_filename
    rows = read_dataset_csv(csv_path)
    assert len(rows) == cfg.total_requested_instances
    assert tuple(rows[0].keys()) == DATASET_COLUMNS
    assert manifest["dataset_sha256"] == sha256_file(csv_path)
    assert manifest["stats"]["accepted"] == len(rows)
    assert sum(manifest["stats"]["by_environment"].values()) == len(rows)


def test_all_instances_solvable_and_labels(tmp_path: Path) -> None:
    cfg = _tiny_config(tmp_path, bfs_verify_count=3)
    rows, stats, _manifest = generate_dataset(cfg)
    assert stats.bfs_verifications == 3
    for row in rows:
        assert int(row["astar_found"]) == 1
        assert int(row["greedy_found"]) == 1
        assert int(row["astar_cost"]) >= 0
        assert int(row["greedy_cost"]) >= int(row["astar_cost"])
        expected = 1 if int(row["greedy_cost"]) == int(row["astar_cost"]) else 0
        assert int(row["greedy_optimal"]) == expected
        assert int(row["greedy_expansion_savings"]) == (
            int(row["astar_expansions"]) - int(row["greedy_expansions"])
        )
        assert row["start_row"] != row["goal_row"] or row["start_col"] != row["goal_col"]
        assert int(row["grid_width"]) >= 1
        if row["environment_type"] == "maze":
            # Even smoke sizes 8,10 -> actual 7,9
            assert int(row["requested_width"]) in cfg.sizes
            assert int(row["grid_width"]) % 2 == 1


def test_negative_expansion_savings_allowed() -> None:
    # Construct directly: savings may be negative; schema permits it.
    # Use a maze instance from generation and check the field type / formula.
    cfg = DatasetConfig(
        master_seed=1,
        output_dir=Path("."),
        experiment_id="tmp",
        environments=("maze",),
        instances_per_environment=2,
        sizes=(9,),
        pairs_per_map=2,
        bfs_verify_count=0,
    )
    rows, _stats, _m = generate_dataset(cfg)
    # Formula holds; value may be negative on some instances.
    for row in rows:
        savings = int(row["greedy_expansion_savings"])
        assert savings == int(row["astar_expansions"]) - int(row["greedy_expansions"])


def test_deterministic_labels_and_features(tmp_path: Path) -> None:
    cfg_a = _tiny_config(tmp_path / "a", master_seed=11)
    cfg_b = _tiny_config(tmp_path / "b", master_seed=11)
    rows_a, _, _ = generate_dataset(cfg_a)
    rows_b, _, _ = generate_dataset(cfg_b)
    assert len(rows_a) == len(rows_b)
    for a, b in zip(rows_a, rows_b):
        for col in DETERMINISTIC_COLUMNS:
            assert a[col] == b[col], col


def test_map_ids_stable_and_multiple_maps(tmp_path: Path) -> None:
    cfg = _tiny_config(
        tmp_path,
        instances_per_environment=4,
        sizes=(8,),
        pairs_per_map=2,
        environments=("maze", "rooms"),
    )
    rows, stats, _ = generate_dataset(cfg)
    map_ids = {r["map_id"] for r in rows}
    assert len(stats.map_ids) == len(map_ids)
    # With 4 instances/env and 2 pairs/map, expect more than one map overall.
    assert len(map_ids) >= 2
    # Same map_id always same environment and dimensions.
    by_map: dict[str, set[tuple]] = {}
    for r in rows:
        by_map.setdefault(r["map_id"], set()).add(
            (r["environment_type"], r["grid_width"], r["grid_height"])
        )
    assert all(len(v) == 1 for v in by_map.values())


def test_impossible_config_errors_clearly(tmp_path: Path) -> None:
    # Force failure: only one open cell possible? Use absurd max_pair_attempts=1
    # on a fully blocked-ish random high density with tiny maps and few attempts.
    cfg = DatasetConfig(
        master_seed=0,
        output_dir=tmp_path / "fail",
        experiment_id="fail",
        environments=("random",),
        instances_per_environment=50,
        sizes=(4,),
        random_densities=(0.95,),
        pairs_per_map=10,
        max_pair_attempts=1,
        max_map_attempts_factor=1,
        bfs_verify_count=0,
    )
    with pytest.raises(DatasetGenerationError):
        generate_dataset(cfg)


def test_sampling_failure_still_raises() -> None:
    grid = Grid.from_blocked(3, 1, blocked=[(0, 1)])
    with pytest.raises(PairSamplingError):
        sample_start_goal(grid, 0, require_solvable=True, max_attempts=3)


def test_manifest_consistency(tmp_path: Path) -> None:
    cfg = _tiny_config(tmp_path)
    manifest = run_dataset_generation(cfg)
    loaded = load_manifest(cfg.output_dir / cfg.manifest_filename)
    assert loaded["experiment_id"] == cfg.experiment_id
    assert loaded["dataset_sha256"] == sha256_file(cfg.output_dir / cfg.dataset_filename)
    assert loaded["dataset_columns"] == list(DATASET_COLUMNS)
    assert "runtime_columns" in loaded
    assert "timestamp" not in loaded
