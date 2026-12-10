"""Phase 4 ML: loading, splitting, metrics, training fixtures."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from ml_optimal_search.dataset.schema import DATASET_COLUMNS
from ml_optimal_search.features import FEATURE_NAMES
from ml_optimal_search.ml.baselines import evaluate_constant_baselines
from ml_optimal_search.ml.data import DatasetValidationError, load_labeled_dataset
from ml_optimal_search.ml.metrics import binary_classification_metrics
from ml_optimal_search.ml.models import train_with_validation_selection
from ml_optimal_search.ml.selection import recommend_operating_point
from ml_optimal_search.ml.serialize import load_estimator, load_model_metadata, save_trained_model
from ml_optimal_search.ml.split import make_grouped_split
from ml_optimal_search.ml.thresholds import apply_threshold, evaluate_threshold
from ml_optimal_search.ml.train import TrainConfig, run_training


def _write_mini_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(DATASET_COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _base_row(**overrides) -> dict:
    row = {c: 0 for c in DATASET_COLUMNS}
    row.update(
        {
            "instance_id": "id0",
            "map_id": "map-a",
            "environment_type": "random",
            "map_seed": 1,
            "pair_seed": 1,
            "requested_width": 8,
            "requested_height": 8,
            "start_row": 0,
            "start_col": 0,
            "goal_row": 1,
            "goal_col": 1,
            "grid_width": 8,
            "grid_height": 8,
            "obstacle_density": 0.2,
            "manhattan_distance": 2,
            "start_local_density": 0.1,
            "goal_local_density": 0.1,
            "obstacle_clustering": 0.05,
            "astar_found": 1,
            "astar_cost": 2,
            "astar_expansions": 10,
            "greedy_found": 1,
            "greedy_cost": 2,
            "greedy_expansions": 8,
            "greedy_optimal": 1,
            "greedy_expansion_savings": 2,
            "bfs_verified": 0,
            "bfs_cost": "",
            "astar_runtime": 0.01,
            "greedy_runtime": 0.01,
        }
    )
    row.update(overrides)
    return row


def _fixture_dataset(tmp_path: Path) -> Path:
    """Small multi-map / multi-env fixture for split and train smoke tests."""
    rows = []
    idx = 0
    for env in ("random", "maze", "rooms"):
        for map_i in range(4):
            map_id = f"{env}-map{map_i}"
            for pair in range(3):
                opt = 1 if env == "maze" else (1 if pair % 2 == 0 else 0)
                astar_cost = 5
                greedy_cost = 5 if opt else 7
                astar_exp = 20
                greedy_exp = 12 if opt else 25
                rows.append(
                    _base_row(
                        instance_id=f"{env}-{map_i}-p{pair}",
                        map_id=map_id,
                        environment_type=env,
                        obstacle_density=0.1 + 0.05 * map_i,
                        manhattan_distance=3 + pair,
                        start_local_density=0.05 * pair,
                        goal_local_density=0.04 * map_i,
                        obstacle_clustering=0.02 * pair,
                        greedy_optimal=opt,
                        astar_cost=astar_cost,
                        greedy_cost=greedy_cost,
                        astar_expansions=astar_exp,
                        greedy_expansions=greedy_exp,
                        greedy_expansion_savings=astar_exp - greedy_exp,
                    )
                )
                idx += 1
    csv_path = tmp_path / "dataset.csv"
    _write_mini_csv(csv_path, rows)
    # Manifest matching row count; sha filled after write via loader optional skip
    digest = __import__("hashlib").sha256(csv_path.read_bytes()).hexdigest()
    (tmp_path / "manifest.json").write_text(
        json.dumps({"dataset_sha256": digest, "stats": {"accepted": len(rows)}}, indent=2),
        encoding="utf-8",
    )
    return csv_path


def test_load_and_validate_ok(tmp_path: Path) -> None:
    csv_path = _fixture_dataset(tmp_path)
    ds = load_labeled_dataset(csv_path)
    assert len(ds) == 36
    assert ds.feature_names == FEATURE_NAMES
    x = ds.feature_matrix()
    assert x.shape == (36, 7)
    assert np.isfinite(x).all()


def test_load_rejects_bad_label(tmp_path: Path) -> None:
    row = _base_row(greedy_optimal=2, greedy_cost=2, astar_cost=2)
    path = tmp_path / "bad.csv"
    _write_mini_csv(path, [row])
    with pytest.raises(DatasetValidationError):
        load_labeled_dataset(path, expect_sha256=False)


def test_load_rejects_missing_feature_column(tmp_path: Path) -> None:
    row = _base_row()
    path = tmp_path / "bad.csv"
    cols = [c for c in DATASET_COLUMNS if c != "obstacle_clustering"]
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerow({c: row[c] for c in cols})
    with pytest.raises(DatasetValidationError):
        load_labeled_dataset(path, expect_sha256=False)


def test_grouped_split_no_leakage_and_deterministic(tmp_path: Path) -> None:
    ds = load_labeled_dataset(_fixture_dataset(tmp_path))
    a = make_grouped_split(ds, split_seed=0)
    b = make_grouped_split(ds, split_seed=0)
    c = make_grouped_split(ds, split_seed=1)
    a.assert_no_leakage()
    assert a.train_maps == b.train_maps
    assert a.val_maps == b.val_maps
    assert a.test_maps == b.test_maps
    assert set(a.train_maps).isdisjoint(a.val_maps)
    assert set(a.train_maps).isdisjoint(a.test_maps)
    assert set(a.val_maps).isdisjoint(a.test_maps)
    # Different seed should usually change assignment
    assert (
        a.train_maps != c.train_maps
        or a.val_maps != c.val_maps
        or a.test_maps != c.test_maps
    )
    assert len(a.train_indices) + len(a.val_indices) + len(a.test_indices) == len(ds)


def test_metrics_single_class_undefined() -> None:
    y = np.ones(5, dtype=np.int64)
    pred = np.ones(5, dtype=np.int64)
    m = binary_classification_metrics(y, pred)
    assert m.n_neg == 0
    assert m.precision == 1.0
    assert m.recall == 1.0
    assert any("only positive" in n for n in m.notes)

    y2 = np.ones(5, dtype=np.int64)
    pred2 = np.zeros(5, dtype=np.int64)
    m2 = binary_classification_metrics(y2, pred2)
    assert m2.precision is None
    assert m2.recall == 0.0
    assert m2.f1 is None


def test_baselines() -> None:
    y = np.array([1, 1, 1, 0, 0], dtype=np.int64)
    out = evaluate_constant_baselines(y)
    assert out["always_greedy_optimal"].accuracy == pytest.approx(0.6)
    assert out["always_greedy_suboptimal"].accuracy == pytest.approx(0.4)


def test_threshold_and_recommendation() -> None:
    y = np.array([1, 1, 0, 0], dtype=np.int64)
    proba = np.array([0.9, 0.8, 0.6, 0.1])
    pred = apply_threshold(proba, 0.7)
    assert list(pred) == [1, 1, 0, 0]
    report = evaluate_threshold(
        y_true=y,
        proba_positive=proba,
        threshold=0.7,
        astar_expansions=np.array([10, 10, 10, 10], dtype=float),
        greedy_expansions=np.array([5, 5, 20, 20], dtype=float),
        greedy_optimal=y,
    )
    assert report.predicted_positive == 2
    assert report.selected_optimality_rate == pytest.approx(1.0)

    from ml_optimal_search.ml.thresholds import ThresholdReport

    low = ThresholdReport(
        threshold=0.5,
        n=4,
        predicted_positive=3,
        predicted_gbfs_fraction=0.75,
        precision=0.5,
        recall=1.0,
        false_positives=1,
        false_negatives=0,
        true_positives=2,
        true_negatives=1,
        selected_optimality_rate=0.9,
        mean_selected_expansions=8.0,
        mean_astar_expansions=10.0,
        mean_expansion_savings_vs_astar=2.0,
    )
    high = ThresholdReport(
        threshold=0.95,
        n=4,
        predicted_positive=1,
        predicted_gbfs_fraction=0.25,
        precision=1.0,
        recall=0.5,
        false_positives=0,
        false_negatives=1,
        true_positives=1,
        true_negatives=2,
        selected_optimality_rate=0.96,
        mean_selected_expansions=9.0,
        mean_astar_expansions=10.0,
        mean_expansion_savings_vs_astar=1.0,
    )
    rec = recommend_operating_point({"m": [low, high]}, optimality_target=0.95)
    assert rec.meets_optimality_target
    assert rec.threshold == 0.95


def test_train_smoke_and_serialization(tmp_path: Path) -> None:
    csv_path = _fixture_dataset(tmp_path / "data")
    out = tmp_path / "models"
    report = run_training(
        TrainConfig(
            dataset_csv=csv_path,
            output_dir=out,
            split_seed=0,
            train_seed=0,
            experiment_id="phase4-smoke",
        )
    )
    assert (out / "split_manifest.json").is_file()
    assert (out / "training_report.json").is_file()
    assert (out / "decision_tree" / "model.joblib").is_file()
    assert (out / "random_forest" / "model_metadata.json").is_file()
    meta = load_model_metadata(out / "decision_tree")
    assert meta["feature_names"] == list(FEATURE_NAMES)
    assert "selected_validation_threshold" in meta
    est = load_estimator(out / "decision_tree")
    ds = load_labeled_dataset(csv_path)
    split = make_grouped_split(ds, split_seed=0)
    x = ds.feature_matrix(list(split.val_indices))
    pred1 = est.predict(x)
    pred2 = est.predict(x)
    assert np.array_equal(pred1, pred2)
    assert "recommendation" in report
    # Test labels must not be required for selection artifacts
    assert "test_partition_note" in meta


def test_model_feature_order_consistency(tmp_path: Path) -> None:
    csv_path = _fixture_dataset(tmp_path)
    ds = load_labeled_dataset(csv_path)
    split = make_grouped_split(ds, split_seed=0)
    model = train_with_validation_selection(
        name="decision_tree",
        model_kind="decision_tree",
        x_train=ds.feature_matrix(list(split.train_indices)),
        y_train=ds.labels(list(split.train_indices)),
        x_val=ds.feature_matrix(list(split.val_indices)),
        y_val=ds.labels(list(split.val_indices)),
        feature_names=FEATURE_NAMES,
        seed=0,
        param_grid=({"max_depth": 3, "min_samples_leaf": 2},),
    )
    assert model.feature_names == FEATURE_NAMES
    out = tmp_path / "one"
    save_trained_model(out, model, metadata={"selected_validation_threshold": 0.5})
    assert load_model_metadata(out)["feature_names"] == list(FEATURE_NAMES)
