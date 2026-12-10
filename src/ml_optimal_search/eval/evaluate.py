"""Held-out evaluation orchestration for frozen Phase 4 selectors."""

from __future__ import annotations

import json
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import sklearn

from ml_optimal_search.eval.bootstrap import map_level_bootstrap
from ml_optimal_search.eval.config import (
    DEFAULT_BOOTSTRAP_SAMPLES,
    DEFAULT_BOOTSTRAP_SEED,
    DEFAULT_TIMING_REPEATS,
    FROZEN_SELECTORS,
    PRIMARY_MODEL,
    PRIMARY_THRESHOLD,
    SECONDARY_MODEL,
    SECONDARY_THRESHOLD,
)
from ml_optimal_search.eval.export import write_csv, write_json
from ml_optimal_search.eval.metrics import summarize_approach
from ml_optimal_search.eval.oracle import hindsight_oracle_decision
from ml_optimal_search.eval.reconstruct import MapCache
from ml_optimal_search.eval.selector import AdaptiveSelector
from ml_optimal_search.features import FEATURE_NAMES
from ml_optimal_search.ml.data import LabeledDataset, load_labeled_dataset
from ml_optimal_search.ml.serialize import load_estimator, load_model_metadata
from ml_optimal_search.search import astar, gbfs
from ml_optimal_search.version import __version__

PartitionName = Literal["test", "validation"]


class EvaluationError(RuntimeError):
    """Raised when evaluation integrity checks fail."""


@dataclass(frozen=True)
class EvalConfig:
    dataset_csv: Path
    models_dir: Path
    output_dir: Path
    split_manifest: Path | None = None
    dataset_manifest: Path | None = None
    partition: PartitionName = "test"
    bootstrap_samples: int = DEFAULT_BOOTSTRAP_SAMPLES
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED
    timing_repeats: int = DEFAULT_TIMING_REPEATS
    force: bool = False
    experiment_id: str = "phase5-eval"


def _load_split_manifest(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def validate_evaluation_inputs(
    dataset: LabeledDataset,
    split_manifest: dict[str, Any],
    models_dir: Path,
) -> None:
    """Integrity checks before held-out evaluation."""
    if dataset.dataset_sha256 != split_manifest.get("dataset_sha256"):
        raise EvaluationError(
            "dataset checksum does not match split_manifest.dataset_sha256"
        )

    train_maps = set(split_manifest["maps"]["train"])
    val_maps = set(split_manifest["maps"]["validation"])
    test_maps = set(split_manifest["maps"]["test"])
    if train_maps & val_maps or train_maps & test_maps or val_maps & test_maps:
        raise EvaluationError("split_manifest has map leakage across partitions")

    # Confirm every dataset map is accounted for exactly once.
    all_maps = {str(r["map_id"]) for r in dataset.rows}
    declared = train_maps | val_maps | test_maps
    if all_maps != declared:
        raise EvaluationError("split_manifest maps do not match dataset map_ids")

    for model_name, threshold in FROZEN_SELECTORS:
        meta = load_model_metadata(models_dir / model_name)
        if list(meta.get("feature_names", [])) != list(FEATURE_NAMES):
            raise EvaluationError(f"{model_name}: feature_names mismatch")
        saved_sha = meta.get("dataset_sha256")
        if saved_sha is not None and saved_sha != dataset.dataset_sha256:
            raise EvaluationError(f"{model_name}: dataset_sha256 mismatch")
        # Thresholds used for evaluation are the frozen Phase 5 constants in
        # eval.config (PRIMARY/SECONDARY), not re-selected from test data.
        _ = threshold  # documented: evaluation always uses FROZEN_SELECTORS


def _partition_rows(
    dataset: LabeledDataset,
    split_manifest: dict[str, Any],
    partition: PartitionName,
) -> list[dict[str, Any]]:
    key = "validation" if partition == "validation" else "test"
    allowed = set(split_manifest["maps"][key])
    rows = [r for r in dataset.rows if str(r["map_id"]) in allowed]
    rows.sort(key=lambda r: (r["environment_type"], r["map_id"], r["instance_id"]))
    # Verify counts when evaluating the official partitions.
    expected = int(split_manifest["instance_counts"][key])
    if len(rows) != expected:
        raise EvaluationError(
            f"partition {key}: found {len(rows)} rows, expected {expected}"
        )
    return rows


def _mean_repeat(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else float("nan")


def run_evaluation(config: EvalConfig) -> dict[str, Any]:
    """Run frozen-selector evaluation and write artifacts."""
    out = Path(config.output_dir)
    if out.exists() and any(out.iterdir()) and not config.force:
        raise EvaluationError(
            f"output_dir {out} is not empty; pass force=True / --force to overwrite"
        )
    out.mkdir(parents=True, exist_ok=True)

    dataset = load_labeled_dataset(
        config.dataset_csv,
        manifest_path=config.dataset_manifest,
    )
    split_path = config.split_manifest or (Path(config.models_dir) / "split_manifest.json")
    split_manifest = _load_split_manifest(split_path)
    validate_evaluation_inputs(dataset, split_manifest, Path(config.models_dir))

    rows = _partition_rows(dataset, split_manifest, config.partition)
    recon_kwargs = {}
    if dataset.manifest and isinstance(dataset.manifest.get("config"), dict):
        cfg = dataset.manifest["config"]
        recon_kwargs = {
            "random_densities": tuple(cfg.get("random_densities", (0.1, 0.2, 0.3))),
            "rooms_num_rooms": int(cfg.get("rooms_num_rooms", 8)),
            "rooms_min_size": int(cfg.get("rooms_min_size", 3)),
            "rooms_max_size": int(cfg.get("rooms_max_size", 7)),
        }
    cache = MapCache(**recon_kwargs)

    # Per-instance records for export / aggregation.
    instance_rows: list[dict[str, Any]] = []

    # Accumulators per approach.
    approaches: dict[str, dict[str, list]] = {
        "always_astar": _empty_acc(),
        "always_gbfs": _empty_acc(),
        "oracle": _empty_acc(),
        f"selector_{PRIMARY_MODEL}_{PRIMARY_THRESHOLD:.2f}": _empty_acc(learned=True),
        f"selector_{SECONDARY_MODEL}_{SECONDARY_THRESHOLD:.2f}": _empty_acc(learned=True),
    }

    selectors: dict[str, AdaptiveSelector] = {}
    for model_name, threshold in FROZEN_SELECTORS:
        meta = load_model_metadata(Path(config.models_dir) / model_name)
        est = load_estimator(Path(config.models_dir) / model_name)
        selectors[model_name] = AdaptiveSelector(
            est,
            feature_names=tuple(meta["feature_names"]),
            threshold=threshold,
        )

    for row in rows:
        grid = cache.get(row)
        start = (int(row["start_row"]), int(row["start_col"]))
        goal = (int(row["goal_row"]), int(row["goal_col"]))
        opt_cost = int(row["astar_cost"])
        astar_exp = int(row["astar_expansions"])
        greedy_exp = int(row["greedy_expansions"])
        greedy_cost = int(row["greedy_cost"])
        g_opt = int(row["greedy_optimal"])
        map_id = str(row["map_id"])
        env = str(row["environment_type"])

        # Always A* / Always GBFS: live timed runs (deployable baselines).
        astar_times = []
        gbfs_times = []
        astar_live = None
        gbfs_live = None
        for _ in range(max(1, config.timing_repeats)):
            astar_live = astar(grid, start, goal, timed=True)
            gbfs_live = gbfs(grid, start, goal, timed=True)
            astar_times.append(float(astar_live.elapsed_seconds or 0.0))
            gbfs_times.append(float(gbfs_live.elapsed_seconds or 0.0))
        assert astar_live is not None and gbfs_live is not None
        if not astar_live.found or astar_live.cost != opt_cost:
            raise EvaluationError(
                f"live A* mismatch for {row['instance_id']}: "
                f"cost={astar_live.cost} expected={opt_cost}"
            )
        if not gbfs_live.found or gbfs_live.cost != greedy_cost:
            raise EvaluationError(
                f"live GBFS mismatch for {row['instance_id']}: "
                f"cost={gbfs_live.cost} expected={greedy_cost}"
            )

        _push(
            approaches["always_astar"],
            map_id=map_id,
            env=env,
            expansions=float(astar_live.expansions),
            astar_expansions=float(astar_exp),
            cost=float(astar_live.cost),
            opt_cost=float(opt_cost),
            search_runtime=_mean_repeat(astar_times),
            total_runtime=_mean_repeat(astar_times),
        )
        _push(
            approaches["always_gbfs"],
            map_id=map_id,
            env=env,
            expansions=float(gbfs_live.expansions),
            astar_expansions=float(astar_exp),
            cost=float(gbfs_live.cost),
            opt_cost=float(opt_cost),
            search_runtime=_mean_repeat(gbfs_times),
            total_runtime=_mean_repeat(gbfs_times),
            chose_gbfs=True,
            y_true=g_opt,
            y_pred=1,
        )

        oracle = hindsight_oracle_decision(
            greedy_optimal=g_opt,
            astar_expansions=astar_exp,
            greedy_expansions=greedy_exp,
            astar_cost=opt_cost,
            greedy_cost=greedy_cost,
        )
        _push(
            approaches["oracle"],
            map_id=map_id,
            env=env,
            expansions=float(oracle.selected_expansions),
            astar_expansions=float(astar_exp),
            cost=float(oracle.selected_cost),
            opt_cost=float(opt_cost),
            search_runtime=None,
            total_runtime=None,
            chose_gbfs=(oracle.selected_algorithm == "gbfs"),
            note="oracle_offline",
        )

        per_instance: dict[str, Any] = {
            "instance_id": row["instance_id"],
            "map_id": map_id,
            "environment_type": env,
            "greedy_optimal": g_opt,
            "astar_expansions": astar_exp,
            "greedy_expansions": greedy_exp,
            "astar_cost": opt_cost,
            "greedy_cost": greedy_cost,
            "always_astar_expansions": astar_live.expansions,
            "always_astar_runtime": _mean_repeat(astar_times),
            "always_gbfs_expansions": gbfs_live.expansions,
            "always_gbfs_runtime": _mean_repeat(gbfs_times),
            "oracle_selected": oracle.selected_algorithm,
            "oracle_expansions": oracle.selected_expansions,
        }

        for model_name, threshold in FROZEN_SELECTORS:
            key = f"selector_{model_name}_{threshold:.2f}"
            sel = selectors[model_name]
            # timing_repeats: repeat full adaptive query; keep last result for path checks
            feat_t, pred_t, search_t, total_t = [], [], [], []
            last = None
            for _ in range(max(1, config.timing_repeats)):
                last = sel.search(grid, start, goal)
                feat_t.append(last.feature_extraction_seconds)
                pred_t.append(last.prediction_seconds)
                search_t.append(last.search_seconds)
                total_t.append(last.total_seconds)
            assert last is not None and last.search.found and last.search.cost is not None
            chose_gbfs = last.selected_algorithm == "gbfs"
            # Selected cost/expansions must match the live algorithm we ran.
            expected_cost = greedy_cost if chose_gbfs else opt_cost
            expected_exp = greedy_exp if chose_gbfs else astar_exp
            if int(last.search.cost) != expected_cost:
                raise EvaluationError(
                    f"selector cost mismatch {row['instance_id']} {model_name}: "
                    f"{last.search.cost} != {expected_cost}"
                )
            if int(last.search.expansions) != expected_exp:
                # Live expansions must match recorded for same algorithm (deterministic).
                raise EvaluationError(
                    f"selector expansions mismatch {row['instance_id']} {model_name}: "
                    f"{last.search.expansions} != {expected_exp}"
                )

            _push(
                approaches[key],
                map_id=map_id,
                env=env,
                expansions=float(last.search.expansions),
                astar_expansions=float(astar_exp),
                cost=float(last.search.cost),
                opt_cost=float(opt_cost),
                search_runtime=_mean_repeat(search_t),
                total_runtime=_mean_repeat(total_t),
                feature_runtime=_mean_repeat(feat_t),
                inference_runtime=_mean_repeat(pred_t),
                chose_gbfs=chose_gbfs,
                y_true=g_opt,
                y_pred=1 if chose_gbfs else 0,
            )
            per_instance.update(
                {
                    f"{model_name}_probability": last.probability_gbfs_optimal,
                    f"{model_name}_selected": last.selected_algorithm,
                    f"{model_name}_expansions": last.search.expansions,
                    f"{model_name}_cost": last.search.cost,
                    f"{model_name}_feature_runtime": _mean_repeat(feat_t),
                    f"{model_name}_inference_runtime": _mean_repeat(pred_t),
                    f"{model_name}_search_runtime": _mean_repeat(search_t),
                    f"{model_name}_total_runtime": _mean_repeat(total_t),
                }
            )

        instance_rows.append(per_instance)

    # Summaries overall + per environment.
    summary_metrics = {
        name: _summarize(name, acc).to_dict() for name, acc in approaches.items()
    }

    env_rows: list[dict[str, Any]] = []
    for env in sorted({r["environment_type"] for r in rows}):
        for name, acc in approaches.items():
            mask = [e == env for e in acc["envs"]]
            if not any(mask):
                continue
            sub = _mask_acc(acc, mask)
            metrics = _summarize(f"{name}::{env}", sub).to_dict()
            metrics["environment_type"] = env
            metrics["approach"] = name
            env_rows.append(metrics)

    # Bootstrap uncertainty for primary RF vs always-A* savings and optimality.
    primary_key = f"selector_{PRIMARY_MODEL}_{PRIMARY_THRESHOLD:.2f}"
    primary = approaches[primary_key]
    opt_flags = [
        1.0 if abs(c - o) < 1e-12 else 0.0
        for c, o in zip(primary["costs"], primary["opt_costs"])
    ]
    savings = [
        ae - se for ae, se in zip(primary["astar_expansions"], primary["expansions"])
    ]
    dt_key = f"selector_{SECONDARY_MODEL}_{SECONDARY_THRESHOLD:.2f}"
    dt = approaches[dt_key]
    dt_savings = [
        ae - se for ae, se in zip(dt["astar_expansions"], dt["expansions"])
    ]
    diff = [a - b for a, b in zip(savings, dt_savings)]

    uncertainty = {
        "primary_optimality_rate": map_level_bootstrap(
            primary["map_ids"],
            opt_flags,
            n_bootstrap=config.bootstrap_samples,
            seed=config.bootstrap_seed,
        ).to_dict(),
        "primary_mean_expansion_savings_vs_astar": map_level_bootstrap(
            primary["map_ids"],
            savings,
            n_bootstrap=config.bootstrap_samples,
            seed=config.bootstrap_seed,
        ).to_dict(),
        "primary_minus_secondary_mean_expansion_savings": map_level_bootstrap(
            primary["map_ids"],
            diff,
            n_bootstrap=config.bootstrap_samples,
            seed=config.bootstrap_seed,
        ).to_dict(),
    }

    oracle_comparison = []
    for name in (
        "always_astar",
        "always_gbfs",
        primary_key,
        dt_key,
        "oracle",
    ):
        m = summary_metrics[name]
        oracle_comparison.append(
            {
                "approach": name,
                "optimality_rate": m["optimality_rate"],
                "mean_expansions": m["mean_expansions"],
                "mean_expansion_savings_vs_astar": m["mean_expansion_savings_vs_astar"],
                "mean_total_runtime": m["mean_total_runtime"],
                "deployable": name != "oracle",
            }
        )

    runtime_summary = {
        "timing_repeats": config.timing_repeats,
        "python_version": platform.python_version(),
        "platform_system": platform.system(),
        "processor": platform.processor(),
        "sklearn_version": sklearn.__version__,
        "package_version": __version__,
        "notes": [
            "Per-query totals for selectors include feature extraction + inference + selected search.",
            "Model loading and process startup are excluded from per-query times.",
            "Runtime values vary across machines and loads; deterministic metrics should match.",
            "Oracle has no deployable per-query runtime (uses recorded outcomes of both searches).",
        ],
        "mean_total_runtime_by_approach": {
            k: v["mean_total_runtime"] for k, v in summary_metrics.items()
        },
        "mean_search_runtime_by_approach": {
            k: v["mean_search_runtime"] for k, v in summary_metrics.items()
        },
    }

    evaluation_manifest = {
        "experiment_id": config.experiment_id,
        "partition": config.partition,
        "package_version": __version__,
        "dataset_csv": Path(config.dataset_csv).as_posix(),
        "dataset_sha256": dataset.dataset_sha256,
        "split_manifest": Path(split_path).as_posix(),
        "models_dir": Path(config.models_dir).as_posix(),
        "frozen_selectors": [
            {"model": m, "threshold": t} for m, t in FROZEN_SELECTORS
        ],
        "primary": {"model": PRIMARY_MODEL, "threshold": PRIMARY_THRESHOLD},
        "secondary": {"model": SECONDARY_MODEL, "threshold": SECONDARY_THRESHOLD},
        "n_instances": len(rows),
        "environment_counts": {
            env: sum(1 for r in rows if r["environment_type"] == env)
            for env in sorted({r["environment_type"] for r in rows})
        },
        "bootstrap_samples": config.bootstrap_samples,
        "bootstrap_seed": config.bootstrap_seed,
        "timing_repeats": config.timing_repeats,
        "feature_names": list(FEATURE_NAMES),
        "output_files": [
            "test_results.csv",
            "summary_metrics.json",
            "environment_metrics.csv",
            "oracle_comparison.csv",
            "runtime_summary.json",
            "evaluation_manifest.json",
            "uncertainty.json",
        ],
        "integrity": {
            "no_map_leakage": True,
            "labels_not_used_for_selection": True,
            "thresholds_frozen": True,
        },
    }

    # Exports
    instance_fields = sorted({k for row in instance_rows for k in row.keys()})
    write_csv(out / "test_results.csv", instance_rows, instance_fields)
    write_json(out / "summary_metrics.json", summary_metrics)
    env_fields = sorted({k for row in env_rows for k in row.keys()})
    write_csv(out / "environment_metrics.csv", env_rows, env_fields)
    write_csv(
        out / "oracle_comparison.csv",
        oracle_comparison,
        [
            "approach",
            "optimality_rate",
            "mean_expansions",
            "mean_expansion_savings_vs_astar",
            "mean_total_runtime",
            "deployable",
        ],
    )
    write_json(out / "runtime_summary.json", runtime_summary)
    write_json(out / "uncertainty.json", uncertainty)
    write_json(out / "evaluation_manifest.json", evaluation_manifest)

    return {
        "manifest": evaluation_manifest,
        "summary_metrics": summary_metrics,
        "uncertainty": uncertainty,
        "oracle_comparison": oracle_comparison,
        "runtime_summary": runtime_summary,
        "n_instances": len(rows),
    }


def _empty_acc(*, learned: bool = False) -> dict[str, list]:
    acc: dict[str, list] = {
        "map_ids": [],
        "envs": [],
        "expansions": [],
        "astar_expansions": [],
        "costs": [],
        "opt_costs": [],
        "search_runtimes": [],
        "total_runtimes": [],
        "feature_runtimes": [],
        "inference_runtimes": [],
        "chose_gbfs": [],
        "y_true": [],
        "y_pred": [],
        "learned": [learned],
    }
    return acc


def _push(
    acc: dict[str, list],
    *,
    map_id: str,
    env: str,
    expansions: float,
    astar_expansions: float,
    cost: float,
    opt_cost: float,
    search_runtime: float | None,
    total_runtime: float | None,
    feature_runtime: float | None = None,
    inference_runtime: float | None = None,
    chose_gbfs: bool | None = None,
    y_true: int | None = None,
    y_pred: int | None = None,
    note: str | None = None,
) -> None:
    acc["map_ids"].append(map_id)
    acc["envs"].append(env)
    acc["expansions"].append(expansions)
    acc["astar_expansions"].append(astar_expansions)
    acc["costs"].append(cost)
    acc["opt_costs"].append(opt_cost)
    if search_runtime is not None:
        acc["search_runtimes"].append(search_runtime)
    if total_runtime is not None:
        acc["total_runtimes"].append(total_runtime)
    if feature_runtime is not None:
        acc["feature_runtimes"].append(feature_runtime)
    if inference_runtime is not None:
        acc["inference_runtimes"].append(inference_runtime)
    if chose_gbfs is not None:
        acc["chose_gbfs"].append(chose_gbfs)
    if y_true is not None and y_pred is not None:
        acc["y_true"].append(y_true)
        acc["y_pred"].append(y_pred)


def _mask_acc(acc: dict[str, list], mask: list[bool]) -> dict[str, list]:
    out: dict[str, list] = {"learned": acc["learned"]}
    for key, values in acc.items():
        if key == "learned":
            continue
        if not values:
            out[key] = []
            continue
        if len(values) != len(mask):
            # optional arrays may be shorter/empty
            out[key] = []
            continue
        out[key] = [v for v, m in zip(values, mask) if m]
    return out


def _summarize(name: str, acc: dict[str, list]):
    learned = bool(acc.get("learned", [False])[0])
    return summarize_approach(
        name=name,
        selected_expansions=acc["expansions"],
        astar_expansions=acc["astar_expansions"],
        selected_costs=acc["costs"],
        optimal_costs=acc["opt_costs"],
        search_runtimes=acc["search_runtimes"] or None,
        feature_runtimes=(acc["feature_runtimes"] or None) if learned else None,
        inference_runtimes=(acc["inference_runtimes"] or None) if learned else None,
        total_runtimes=acc["total_runtimes"] or None,
        chose_gbfs=acc["chose_gbfs"] or None,
        y_true_gbfs_optimal=(acc["y_true"] or None) if (learned or name.startswith("always_gbfs")) else None,
        y_pred_gbfs=(acc["y_pred"] or None) if (learned or name.startswith("always_gbfs")) else None,
        notes=("hindsight oracle; not deployable",) if name == "oracle" or name.startswith("oracle::") else (),
    )
