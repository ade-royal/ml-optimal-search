"""End-to-end Phase 4 training orchestration (validation-only selection)."""

from __future__ import annotations

import json
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import sklearn

from ml_optimal_search.ml.baselines import evaluate_constant_baselines
from ml_optimal_search.ml.data import LabeledDataset, load_labeled_dataset
from ml_optimal_search.ml.metrics import metrics_by_environment
from ml_optimal_search.ml.models import TrainedModel, train_with_validation_selection
from ml_optimal_search.ml.selection import DEFAULT_OPTIMALITY_TARGET, recommend_operating_point
from ml_optimal_search.ml.serialize import save_trained_model
from ml_optimal_search.ml.split import DataSplit, make_grouped_split, write_split_manifest
from ml_optimal_search.ml.thresholds import DEFAULT_THRESHOLDS, evaluate_thresholds
from ml_optimal_search.version import __version__


@dataclass(frozen=True)
class TrainConfig:
    dataset_csv: Path
    output_dir: Path
    split_seed: int = 0
    train_seed: int = 0
    manifest_path: Path | None = None
    optimality_target: float = DEFAULT_OPTIMALITY_TARGET
    experiment_id: str = "phase4-train"


def _subset_expansions(dataset: LabeledDataset, indices: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows = [dataset.rows[i] for i in indices]
    astar = np.asarray([r["astar_expansions"] for r in rows], dtype=np.float64)
    greedy = np.asarray([r["greedy_expansions"] for r in rows], dtype=np.float64)
    g_opt = np.asarray([r["greedy_optimal"] for r in rows], dtype=np.int64)
    return astar, greedy, g_opt


def _eval_model_on_split(
    model: TrainedModel,
    dataset: LabeledDataset,
    indices: list[int],
) -> dict[str, Any]:
    x = dataset.feature_matrix(indices)
    y = dataset.labels(indices)
    envs = dataset.environments(indices)
    pred = model.predict(x)
    proba = model.predict_proba_positive(x)
    class_metrics = metrics_by_environment(y, pred, envs)
    astar_exp, greedy_exp, g_opt = _subset_expansions(dataset, indices)
    threshold_reports = evaluate_thresholds(
        y_true=y,
        proba_positive=proba,
        astar_expansions=astar_exp,
        greedy_expansions=greedy_exp,
        greedy_optimal=g_opt,
        thresholds=DEFAULT_THRESHOLDS,
    )
    return {
        "classification": class_metrics,
        "thresholds": [r.to_dict() for r in threshold_reports],
        "threshold_objects": threshold_reports,
        "proba": proba,
        "y": y,
    }


def run_training(config: TrainConfig) -> dict[str, Any]:
    """Train DT/RF, evaluate on validation only, serialize artifacts.

    The held-out test partition is created and recorded for Phase 5, but its
    labels are **not** used for model or threshold selection in Phase 4.
    """
    dataset = load_labeled_dataset(config.dataset_csv, manifest_path=config.manifest_path)
    split = make_grouped_split(dataset, split_seed=config.split_seed)

    out = Path(config.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_split_manifest(out / "split_manifest.json", split)

    x_train = dataset.feature_matrix(list(split.train_indices))
    y_train = dataset.labels(list(split.train_indices))
    x_val = dataset.feature_matrix(list(split.val_indices))
    y_val = dataset.labels(list(split.val_indices))

    baseline_metrics = evaluate_constant_baselines(y_val)
    baselines_report = {k: v.to_dict() for k, v in baseline_metrics.items()}

    dt = train_with_validation_selection(
        name="decision_tree",
        model_kind="decision_tree",
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val,
        feature_names=dataset.feature_names,
        seed=config.train_seed,
    )
    rf = train_with_validation_selection(
        name="random_forest",
        model_kind="random_forest",
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val,
        feature_names=dataset.feature_names,
        seed=config.train_seed,
    )

    dt_val = _eval_model_on_split(dt, dataset, list(split.val_indices))
    rf_val = _eval_model_on_split(rf, dataset, list(split.val_indices))

    recommendation = recommend_operating_point(
        {
            "decision_tree": dt_val["threshold_objects"],
            "random_forest": rf_val["threshold_objects"],
        },
        optimality_target=config.optimality_target,
    )

    # Always-A* offline reference on validation (not a learned selector).
    astar_exp, greedy_exp, g_opt = _subset_expansions(dataset, list(split.val_indices))
    always_astar = {
        "selected_optimality_rate": 1.0,
        "mean_selected_expansions": float(np.mean(astar_exp)),
        "mean_expansion_savings_vs_astar": 0.0,
        "predicted_gbfs_fraction": 0.0,
        "note": "Fallback reference only; not a learned selector.",
    }
    always_gbfs = {
        "selected_optimality_rate": float(np.mean(g_opt)),
        "mean_selected_expansions": float(np.mean(greedy_exp)),
        "mean_expansion_savings_vs_astar": float(np.mean(astar_exp) - np.mean(greedy_exp)),
        "predicted_gbfs_fraction": 1.0,
        "note": "Uses GBFS on every validation instance (offline).",
    }

    common_meta = {
        "experiment_id": config.experiment_id,
        "dataset_csv": str(config.dataset_csv).replace("\\\\", "/"),
        "dataset_sha256": dataset.dataset_sha256,
        "split_seed": config.split_seed,
        "train_seed": config.train_seed,
        "split_manifest": "split_manifest.json",
        "feature_names": list(dataset.feature_names),
        "sklearn_version": sklearn.__version__,
        "python_version": platform.python_version(),
        "package_version": __version__,
        "selected_validation_threshold": recommendation.threshold,
        "recommendation": recommendation.to_dict(),
        "test_partition_note": (
            "Test map IDs are recorded in split_manifest.json but test labels "
            "were not inspected for Phase 4 model/threshold selection."
        ),
    }

    # Prefer recommended model's threshold in that model's metadata.
    dt_meta = {
        **common_meta,
        "selected_validation_threshold": (
            recommendation.threshold if recommendation.model_name == "decision_tree" else 0.5
        ),
    }
    rf_meta = {
        **common_meta,
        "selected_validation_threshold": (
            recommendation.threshold if recommendation.model_name == "random_forest" else 0.5
        ),
    }

    save_trained_model(out / "decision_tree", dt, metadata=dt_meta)
    save_trained_model(out / "random_forest", rf, metadata=rf_meta)

    report = {
        "experiment_id": config.experiment_id,
        "package_version": __version__,
        "sklearn_version": sklearn.__version__,
        "dataset_sha256": dataset.dataset_sha256,
        "split": {
            "instance_counts": split.manifest["instance_counts"],
            "map_counts": split.manifest["map_counts"],
            "environment_counts": split.manifest["environment_counts"],
            "class_distributions": split.manifest["class_distributions"],
        },
        "baselines_validation": baselines_report,
        "decision_tree": {
            "hyperparameters": dt.hyperparameters,
            "validation_classification": dt_val["classification"],
            "validation_thresholds": dt_val["thresholds"],
            "candidates": dt.candidate_results,
        },
        "random_forest": {
            "hyperparameters": rf.hyperparameters,
            "validation_classification": rf_val["classification"],
            "validation_thresholds": rf_val["thresholds"],
            "candidates": rf.candidate_results,
        },
        "offline_references_validation": {
            "always_astar": always_astar,
            "always_gbfs": always_gbfs,
        },
        "recommendation": recommendation.to_dict(),
        "artifacts": {
            "split_manifest": "split_manifest.json",
            "decision_tree_dir": "decision_tree",
            "random_forest_dir": "random_forest",
            "training_report": "training_report.json",
        },
        "notes": [
            "Metrics below are validation-only unless stated otherwise.",
            "Perfect mazes have unique paths, so GBFS is always optimal there; "
            "overall accuracy can be inflated—see per-environment metrics.",
            "Probability thresholds do not provide formal optimality guarantees.",
            "Test labels were not used for model or threshold selection.",
        ],
    }

    (out / "training_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report
