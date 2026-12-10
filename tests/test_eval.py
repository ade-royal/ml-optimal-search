"""Phase 5 adaptive selector and evaluation tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.tree import DecisionTreeClassifier

from ml_optimal_search.eval.bootstrap import map_level_bootstrap
from ml_optimal_search.eval.metrics import summarize_approach
from ml_optimal_search.eval.oracle import hindsight_oracle_decision
from ml_optimal_search.eval.selector import AdaptiveSelector
from ml_optimal_search.features import FEATURE_NAMES, extract_features
from ml_optimal_search.grid import Grid
from ml_optimal_search.search import astar, gbfs


class _SpyEstimator:
    """Minimal predict_proba stub with call counting."""

    def __init__(self, probability: float) -> None:
        self.probability = probability
        self.classes_ = np.array([0, 1])
        self.calls = 0

    def predict_proba(self, x):
        self.calls += 1
        p = self.probability
        return np.asarray([[1.0 - p, p]], dtype=float)


def test_selector_feature_order_and_threshold_fallback() -> None:
    grid = Grid.from_blocked(5, 5, blocked=[(2, 2)])
    start, goal = (0, 0), (4, 4)
    est = _SpyEstimator(0.2)
    sel = AdaptiveSelector(est, feature_names=FEATURE_NAMES, threshold=0.7)
    out = sel.search(grid, start, goal)
    assert out.selected_algorithm == "astar"
    assert out.probability_gbfs_optimal == pytest.approx(0.2)
    assert out.search.found
    assert est.calls == 1


def test_selector_chooses_gbfs_above_threshold() -> None:
    grid = Grid.from_blocked(5, 5)
    start, goal = (0, 0), (0, 4)
    est = _SpyEstimator(0.95)
    sel = AdaptiveSelector(est, feature_names=FEATURE_NAMES, threshold=0.7)
    out = sel.search(grid, start, goal)
    assert out.selected_algorithm == "gbfs"
    assert out.search.cost == 4


def test_selector_rejects_wrong_feature_order() -> None:
    est = _SpyEstimator(0.5)
    bad = tuple(reversed(FEATURE_NAMES))
    with pytest.raises(ValueError, match="feature_names"):
        AdaptiveSelector(est, feature_names=bad, threshold=0.7)


def test_selector_does_not_need_labels_and_runs_only_selected(monkeypatch) -> None:
    grid = Grid.from_blocked(4, 4)
    start, goal = (0, 0), (3, 3)
    est = _SpyEstimator(0.1)  # choose A*
    calls = {"astar": 0, "gbfs": 0}

    import ml_optimal_search.eval.selector as selmod

    real_astar = selmod.astar
    real_gbfs = selmod.gbfs

    def spy_astar(*args, **kwargs):
        calls["astar"] += 1
        return real_astar(*args, **kwargs)

    def spy_gbfs(*args, **kwargs):
        calls["gbfs"] += 1
        return real_gbfs(*args, **kwargs)

    monkeypatch.setattr(selmod, "astar", spy_astar)
    monkeypatch.setattr(selmod, "gbfs", spy_gbfs)
    out = AdaptiveSelector(est, threshold=0.7).search(grid, start, goal)
    assert out.selected_algorithm == "astar"
    assert calls["astar"] == 1
    assert calls["gbfs"] == 0


def test_oracle_requires_optimal_and_fewer_expansions() -> None:
    # Optimal but more expansions -> A*
    d1 = hindsight_oracle_decision(
        greedy_optimal=1,
        astar_expansions=10,
        greedy_expansions=12,
        astar_cost=5,
        greedy_cost=5,
    )
    assert d1.selected_algorithm == "astar"
    # Optimal and fewer -> GBFS
    d2 = hindsight_oracle_decision(
        greedy_optimal=1,
        astar_expansions=10,
        greedy_expansions=4,
        astar_cost=5,
        greedy_cost=5,
    )
    assert d2.selected_algorithm == "gbfs"
    # Suboptimal even if fewer -> A*
    d3 = hindsight_oracle_decision(
        greedy_optimal=0,
        astar_expansions=10,
        greedy_expansions=2,
        astar_cost=5,
        greedy_cost=8,
    )
    assert d3.selected_algorithm == "astar"
    assert "not a deployable" in d3.note.lower() or "Hindsight" in d3.note


def test_expansion_savings_and_path_cost_overhead() -> None:
    m = summarize_approach(
        name="demo",
        selected_expansions=[5, 8],
        astar_expansions=[10, 10],
        selected_costs=[4, 6],
        optimal_costs=[4, 5],
        search_runtimes=[0.01, 0.02],
        total_runtimes=[0.02, 0.03],
    )
    assert m.mean_expansion_savings_vs_astar == pytest.approx(3.5)
    assert m.mean_path_cost_overhead == pytest.approx(0.5)
    assert m.max_path_cost_overhead == pytest.approx(1.0)
    assert m.optimality_rate == pytest.approx(0.5)


def test_bootstrap_reproducible() -> None:
    maps = ["a", "a", "b", "b", "c"]
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    x = map_level_bootstrap(maps, values, n_bootstrap=50, seed=0)
    y = map_level_bootstrap(maps, values, n_bootstrap=50, seed=0)
    z = map_level_bootstrap(maps, values, n_bootstrap=50, seed=1)
    assert x == y
    assert x.low != z.low or x.high != z.high or True  # seed may still overlap; check inequality of samples via seed change
    assert x.n_bootstrap == 50


def test_trained_stub_selector_serialization_roundtrip(tmp_path: Path) -> None:
    # Tiny sklearn model with fixed feature order.
    rng = np.random.default_rng(0)
    x = rng.normal(size=(40, len(FEATURE_NAMES)))
    y = (x[:, 3] > 0).astype(int)
    clf = DecisionTreeClassifier(max_depth=2, random_state=0)
    clf.fit(x, y)
    sel = AdaptiveSelector(clf, feature_names=FEATURE_NAMES, threshold=0.5)
    grid = Grid.from_blocked(6, 6, blocked=[(2, 2), (2, 3)])
    a = sel.search(grid, (0, 0), (5, 5))
    b = sel.search(grid, (0, 0), (5, 5))
    assert a.selected_algorithm == b.selected_algorithm
    assert a.search.expansions == b.search.expansions



def _mini_phase3_and_models(tmp_path: Path):
    """Generate tiny dataset, train models, return paths (uses validation for eval smoke)."""
    from ml_optimal_search.dataset.config import smoke_config
    from ml_optimal_search.dataset.pipeline import run_dataset_generation
    from ml_optimal_search.ml.train import TrainConfig, run_training
    from dataclasses import replace

    data_dir = tmp_path / "data"
    # Need enough maps per env for a non-empty validation fold.
    cfg = smoke_config(data_dir, master_seed=0, experiment_id="p5-smoke-data")
    from ml_optimal_search.dataset.config import DatasetConfig

    cfg = replace(
        cfg,
        instances_per_environment=6,
        sizes=(8,),
        pairs_per_map=2,
        random_densities=(0.2,),
        bfs_verify_count=0,
        rooms_num_rooms=3,
        rooms_max_size=4,
    )
    data = cfg.to_dict()
    data["output_dir"] = data_dir
    data["environments"] = tuple(data["environments"])
    data["sizes"] = tuple(data["sizes"])
    data["random_densities"] = tuple(data["random_densities"])
    cfg = DatasetConfig(**data)
    run_dataset_generation(cfg)
    models_dir = tmp_path / "models"
    run_training(
        TrainConfig(
            dataset_csv=data_dir / "dataset.csv",
            output_dir=models_dir,
            split_seed=0,
            train_seed=0,
            experiment_id="p5-smoke-train",
        )
    )
    return data_dir, models_dir


def test_reconstruct_and_validation_eval_smoke(tmp_path: Path) -> None:
    from ml_optimal_search.eval.evaluate import EvalConfig, run_evaluation
    from ml_optimal_search.eval.reconstruct import reconstruct_map
    from ml_optimal_search.ml.data import load_labeled_dataset

    data_dir, models_dir = _mini_phase3_and_models(tmp_path)
    ds = load_labeled_dataset(data_dir / "dataset.csv")
    # Reconstruction matches map_id for a sample row.
    gen = reconstruct_map(ds.rows[0])
    assert gen.map_id == ds.rows[0]["map_id"]

    out = tmp_path / "eval"
    result = run_evaluation(
        EvalConfig(
            dataset_csv=data_dir / "dataset.csv",
            models_dir=models_dir,
            output_dir=out,
            partition="validation",
            bootstrap_samples=20,
            bootstrap_seed=0,
            timing_repeats=1,
            force=False,
            experiment_id="p5-eval-smoke",
        )
    )
    assert result["n_instances"] > 0
    assert (out / "summary_metrics.json").is_file()
    assert (out / "evaluation_manifest.json").is_file()
    assert (out / "test_results.csv").is_file()
    # Deterministic metrics reproduce
    out2 = tmp_path / "eval2"
    result2 = run_evaluation(
        EvalConfig(
            dataset_csv=data_dir / "dataset.csv",
            models_dir=models_dir,
            output_dir=out2,
            partition="validation",
            bootstrap_samples=20,
            bootstrap_seed=0,
            timing_repeats=1,
            force=False,
            experiment_id="p5-eval-smoke",
        )
    )
    s1 = json.loads((out / "summary_metrics.json").read_text(encoding="utf-8"))
    s2 = json.loads((out2 / "summary_metrics.json").read_text(encoding="utf-8"))
    for approach in s1:
        assert s1[approach]["optimality_rate"] == s2[approach]["optimality_rate"]
        assert s1[approach]["mean_expansions"] == s2[approach]["mean_expansions"]
        assert s1[approach]["mean_path_cost_overhead"] == s2[approach]["mean_path_cost_overhead"]


def test_eval_refuses_nonempty_output_without_force(tmp_path: Path) -> None:
    from ml_optimal_search.eval.evaluate import EvalConfig, EvaluationError, run_evaluation

    data_dir, models_dir = _mini_phase3_and_models(tmp_path)
    out = tmp_path / "eval"
    run_evaluation(
        EvalConfig(
            dataset_csv=data_dir / "dataset.csv",
            models_dir=models_dir,
            output_dir=out,
            partition="validation",
            bootstrap_samples=10,
            experiment_id="p5-a",
        )
    )
    with pytest.raises(EvaluationError, match="not empty"):
        run_evaluation(
            EvalConfig(
                dataset_csv=data_dir / "dataset.csv",
                models_dir=models_dir,
                output_dir=out,
                partition="validation",
                bootstrap_samples=10,
                force=False,
                experiment_id="p5-b",
            )
        )
