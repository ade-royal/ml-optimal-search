"""Command-line interface for map and dataset generation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from ml_optimal_search.dataset.config import DatasetConfig, smoke_config
from ml_optimal_search.dataset.pipeline import DatasetGenerationError, run_dataset_generation
from ml_optimal_search.maps.maze import generate_maze
from ml_optimal_search.maps.random_obstacles import DEFAULT_DENSITIES, generate_random_obstacles
from ml_optimal_search.maps.render import LEGEND, render_grid
from ml_optimal_search.maps.rooms import generate_rooms
from ml_optimal_search.maps.sampling import PairSamplingError, sample_start_goal
from ml_optimal_search.maps.types import GeneratedMap, derive_seed
from ml_optimal_search.analysis.diagnostic import run_diagnostic
from ml_optimal_search.analysis.io_utils import load_eval_artifacts
from ml_optimal_search.analysis.run import AnalysisConfig, run_analysis
from ml_optimal_search.eval.evaluate import EvalConfig, EvaluationError, run_evaluation
from ml_optimal_search.ml.serialize import load_model_metadata
from ml_optimal_search.ml.train import TrainConfig, run_training

MAP_TYPES = ("random", "maze", "rooms")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m ml_optimal_search",
        description=(
            "Adaptive heuristic search research utilities. "
            "Phases 1-6 plus post-hoc diagnostics: search, maps, datasets, training, evaluation, analysis."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser(
        "generate",
        help="Generate a seeded map, print an ASCII preview, optionally write a JSON manifest",
    )
    gen.add_argument(
        "--type",
        dest="map_type",
        required=True,
        choices=MAP_TYPES,
        help="Map generator type",
    )
    gen.add_argument("--width", type=int, required=True, help="Requested grid width")
    gen.add_argument("--height", type=int, required=True, help="Requested grid height")
    gen.add_argument("--seed", type=int, required=True, help="Layout seed (local RNG)")
    gen.add_argument(
        "--density",
        type=float,
        default=0.20,
        help=f"Obstacle probability for type=random (planned levels: {list(DEFAULT_DENSITIES)})",
    )
    gen.add_argument("--num-rooms", type=int, default=6, help="Target rooms for type=rooms")
    gen.add_argument("--min-room-size", type=int, default=3, help="Min room side for type=rooms")
    gen.add_argument("--max-room-size", type=int, default=7, help="Max room side for type=rooms")
    gen.add_argument(
        "--pair-seed",
        type=int,
        default=None,
        help="Start/goal sampling seed (default: derived from --seed)",
    )
    gen.add_argument(
        "--sample-pair",
        action="store_true",
        help="Sample a distinct start/goal pair and mark S/G on the ASCII preview",
    )
    gen.add_argument(
        "--require-solvable",
        action="store_true",
        help="With --sample-pair, require a BFS-reachable pair (bounded attempts)",
    )
    gen.add_argument(
        "--max-pair-attempts",
        type=int,
        default=100,
        help="Max attempts for --require-solvable (default: 100)",
    )
    gen.add_argument(
        "--write-manifest",
        type=Path,
        default=None,
        help="Write a JSON manifest (and optional pair fields) to this path",
    )
    gen.add_argument(
        "--no-ascii",
        action="store_true",
        help="Suppress ASCII grid preview (manifest/metadata still printed)",
    )

    ds = sub.add_parser(
        "dataset",
        help="Generate a labeled pathfinding dataset (features + A*/GBFS labels)",
    )
    ds.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Master seed for deterministic map/pair seed derivation (default: 0)",
    )
    ds.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/dataset"),
        help="Directory for dataset.csv and manifest.json (default: artifacts/dataset)",
    )
    ds.add_argument(
        "--experiment-id",
        type=str,
        default=None,
        help="Experiment identifier stored in the manifest",
    )
    ds.add_argument(
        "--smoke",
        action="store_true",
        help="Generate a tiny dataset suitable for quick checks (not the full 3000)",
    )
    ds.add_argument(
        "--instances-per-env",
        type=int,
        default=None,
        help="Accepted solvable instances per environment (default: 1000 full / 2 smoke)",
    )
    ds.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=None,
        help="Requested square sizes (default: 32 64 full / 8 10 smoke)",
    )
    ds.add_argument(
        "--environments",
        nargs="+",
        choices=MAP_TYPES,
        default=None,
        help="Environment types to include (default: random maze rooms)",
    )
    ds.add_argument(
        "--densities",
        type=float,
        nargs="+",
        default=None,
        help="Random-obstacle densities (default: 0.1 0.2 0.3)",
    )
    ds.add_argument(
        "--pairs-per-map",
        type=int,
        default=None,
        help="Max accepted start/goal pairs drawn from each map",
    )
    ds.add_argument(
        "--max-pair-attempts",
        type=int,
        default=None,
        help="Bounded solvable-pair sampling attempts per pair seed",
    )
    ds.add_argument(
        "--bfs-verify-count",
        type=int,
        default=None,
        help="Number of accepted instances to cross-check A* cost with BFS",
    )

    train = sub.add_parser(
        "train",
        help="Train Decision Tree / Random Forest with grouped map_id splits (validation-only selection)",
    )
    train.add_argument(
        "--dataset",
        type=Path,
        default=Path("artifacts/dataset/dataset.csv"),
        help="Path to Phase 3 dataset.csv",
    )
    train.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional dataset manifest.json (default: sibling of --dataset)",
    )
    train.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/models"),
        help="Directory for split manifest, models, and training_report.json",
    )
    train.add_argument("--split-seed", type=int, default=0, help="Seed for grouped map split")
    train.add_argument("--train-seed", type=int, default=0, help="random_state for sklearn models")
    train.add_argument(
        "--optimality-target",
        type=float,
        default=0.95,
        help="Validation offline selected-optimality target for recommendation (default: 0.95)",
    )
    train.add_argument(
        "--experiment-id",
        type=str,
        default="phase4-train",
        help="Experiment id stored in training artifacts",
    )

    inspect_cmd = sub.add_parser(
        "inspect-model",
        help="Print metadata for a saved model directory (trusted sources only)",
    )
    inspect_cmd.add_argument(
        "model_dir",
        type=Path,
        help="Directory containing model_metadata.json and model.joblib",
    )

    ev = sub.add_parser(
        "evaluate",
        help="Evaluate frozen adaptive selectors (default: held-out test partition)",
    )
    ev.add_argument(
        "--dataset",
        type=Path,
        default=Path("artifacts/dataset/dataset.csv"),
        help="Phase 3 dataset.csv",
    )
    ev.add_argument(
        "--dataset-manifest",
        type=Path,
        default=None,
        help="Optional dataset manifest.json",
    )
    ev.add_argument(
        "--models-dir",
        type=Path,
        default=Path("artifacts/models"),
        help="Directory with split_manifest.json and model subfolders",
    )
    ev.add_argument(
        "--split-manifest",
        type=Path,
        default=None,
        help="Split manifest (default: <models-dir>/split_manifest.json)",
    )
    ev.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/eval"),
        help="Directory for evaluation artifacts",
    )
    ev.add_argument(
        "--partition",
        choices=("test", "validation"),
        default="test",
        help="Which split to evaluate (use validation for smoke tests)",
    )
    ev.add_argument("--bootstrap-samples", type=int, default=1000)
    ev.add_argument("--bootstrap-seed", type=int, default=0)
    ev.add_argument(
        "--timing-repeats",
        type=int,
        default=1,
        help="Timed repetitions per instance (mean reported)",
    )
    ev.add_argument(
        "--force",
        action="store_true",
        help="Allow writing into a non-empty output directory",
    )
    ev.add_argument("--experiment-id", type=str, default="phase5-eval")

    an = sub.add_parser(
        "analyze",
        help="Phase 6: verify held-out metrics, tables, figures, exploratory rule baseline",
    )
    an.add_argument(
        "--eval-dir",
        type=Path,
        default=Path("artifacts/eval"),
        help="Directory with Phase 5 evaluation artifacts (read-only)",
    )
    an.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/analysis"),
        help="Directory for Phase 6 tables/figures/findings (default: artifacts/analysis)",
    )
    an.add_argument(
        "--models-dir",
        type=Path,
        default=Path("artifacts/models"),
        help="Saved models for feature-importance figures",
    )
    an.add_argument(
        "--dataset-manifest",
        type=Path,
        default=Path("artifacts/dataset/manifest.json"),
        help="Optional dataset manifest for Table 1 notes",
    )
    an.add_argument(
        "--training-report",
        type=Path,
        default=Path("artifacts/models/training_report.json"),
        help="Optional training report for Table 2 validation metrics",
    )

    diag = sub.add_parser(
        "diagnose",
        help="Post-hoc diagnostic: oracle headroom vs RF opportunity capture (no retrain)",
    )
    diag.add_argument(
        "--eval-dir",
        type=Path,
        default=Path("artifacts/eval"),
        help="Phase 5 evaluation artifacts (read-only)",
    )
    diag.add_argument(
        "--dataset",
        type=Path,
        default=Path("artifacts/dataset/dataset.csv"),
        help="Dataset CSV for random size/density breakdown",
    )
    diag.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/analysis/diagnostic"),
        help="Diagnostic outputs (separate from frozen Phase 5 artifacts)",
    )
    return parser


def _generate(args: argparse.Namespace) -> GeneratedMap:
    if args.map_type == "random":
        return generate_random_obstacles(
            args.width, args.height, args.seed, density=args.density
        )
    if args.map_type == "maze":
        return generate_maze(args.width, args.height, args.seed)
    if args.map_type == "rooms":
        return generate_rooms(
            args.width,
            args.height,
            args.seed,
            num_rooms=args.num_rooms,
            min_room_size=args.min_room_size,
            max_room_size=args.max_room_size,
        )
    raise ValueError(f"unknown map type: {args.map_type}")


def _manifest_payload(
    generated: GeneratedMap,
    *,
    pair: dict[str, Any] | None,
) -> dict[str, Any]:
    payload = generated.to_manifest_dict()
    if pair is not None:
        payload["pair"] = pair
    return payload


def run_generate(args: argparse.Namespace, *, file=sys.stdout) -> int:
    generated = _generate(args)

    pair_info: dict[str, Any] | None = None
    start = goal = None
    if args.sample_pair:
        pair_seed = (
            args.pair_seed
            if args.pair_seed is not None
            else derive_seed("pair", args.seed)
        )
        try:
            sampled = sample_start_goal(
                generated.grid,
                pair_seed,
                require_solvable=args.require_solvable,
                max_attempts=args.max_pair_attempts,
            )
        except PairSamplingError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        start, goal = sampled.start, sampled.goal
        pair_info = {
            "pair_seed": sampled.pair_seed,
            "start": list(sampled.start),
            "goal": list(sampled.goal),
            "require_solvable": sampled.require_solvable,
            "attempts": sampled.attempts,
            "rejections": sampled.rejections,
            "solvable": sampled.solvable,
        }

    meta = _manifest_payload(generated, pair=pair_info)
    print(json.dumps(meta, indent=2, sort_keys=True), file=file)
    print(file=file)
    print(LEGEND, file=file)
    if not args.no_ascii:
        print(render_grid(generated.grid, start=start, goal=goal), file=file)

    if args.write_manifest is not None:
        args.write_manifest.parent.mkdir(parents=True, exist_ok=True)
        args.write_manifest.write_text(
            json.dumps(meta, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(f"\nWrote manifest: {args.write_manifest}", file=file)

    return 0


def _dataset_config_from_args(args: argparse.Namespace) -> DatasetConfig:
    from dataclasses import replace

    if args.smoke:
        cfg = smoke_config(
            args.output_dir,
            master_seed=args.seed,
            experiment_id=args.experiment_id or "phase3-smoke",
        )
    else:
        cfg = DatasetConfig(
            master_seed=args.seed,
            output_dir=args.output_dir,
            experiment_id=args.experiment_id or "phase3-full-3000",
        )

    updates: dict[str, Any] = {}
    if args.instances_per_env is not None:
        updates["instances_per_environment"] = args.instances_per_env
    if args.sizes is not None:
        updates["sizes"] = tuple(args.sizes)
    if args.environments is not None:
        updates["environments"] = tuple(args.environments)
    if args.densities is not None:
        updates["random_densities"] = tuple(args.densities)
    if args.pairs_per_map is not None:
        updates["pairs_per_map"] = args.pairs_per_map
    if args.max_pair_attempts is not None:
        updates["max_pair_attempts"] = args.max_pair_attempts
    if args.bfs_verify_count is not None:
        updates["bfs_verify_count"] = args.bfs_verify_count
    if not updates:
        return cfg

    cfg = replace(cfg, **updates)
    data = cfg.to_dict()
    data["output_dir"] = Path(cfg.output_dir)
    data["environments"] = tuple(data["environments"])
    data["sizes"] = tuple(data["sizes"])
    data["random_densities"] = tuple(data["random_densities"])
    return DatasetConfig(**data)


def run_dataset(args: argparse.Namespace, *, file=sys.stdout) -> int:
    try:
        config = _dataset_config_from_args(args)
        manifest = run_dataset_generation(config)
    except (ValueError, DatasetGenerationError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    csv_path = Path(config.output_dir) / config.dataset_filename
    manifest_path = Path(config.output_dir) / config.manifest_filename
    print(json.dumps({
        "experiment_id": manifest["experiment_id"],
        "accepted_instances": manifest["stats"]["accepted"],
        "by_environment": manifest["stats"]["by_environment"],
        "distinct_maps": manifest["stats"]["distinct_map_ids"],
        "pair_rejections": manifest["stats"]["pair_rejections"],
        "map_rejections": manifest["stats"]["map_rejections"],
        "dataset_csv": csv_path.as_posix(),
        "manifest_json": manifest_path.as_posix(),
        "dataset_sha256": manifest["dataset_sha256"],
    }, indent=2, sort_keys=True), file=file)
    return 0


def run_train(args: argparse.Namespace, *, file=sys.stdout) -> int:
    try:
        config = TrainConfig(
            dataset_csv=args.dataset,
            output_dir=args.output_dir,
            split_seed=args.split_seed,
            train_seed=args.train_seed,
            manifest_path=args.manifest,
            optimality_target=args.optimality_target,
            experiment_id=args.experiment_id,
        )
        report = run_training(config)
    except Exception as exc:  # noqa: BLE001 - surface as CLI error
        print(f"error: {exc}", file=sys.stderr)
        return 2

    summary = {
        "experiment_id": report["experiment_id"],
        "output_dir": Path(args.output_dir).as_posix(),
        "split_instance_counts": report["split"]["instance_counts"],
        "split_map_counts": report["split"]["map_counts"],
        "decision_tree_hyperparameters": report["decision_tree"]["hyperparameters"],
        "random_forest_hyperparameters": report["random_forest"]["hyperparameters"],
        "recommendation": report["recommendation"],
        "training_report": (Path(args.output_dir) / "training_report.json").as_posix(),
    }
    print(json.dumps(summary, indent=2, sort_keys=True), file=file)
    return 0


def run_inspect_model(args: argparse.Namespace, *, file=sys.stdout) -> int:
    try:
        meta = load_model_metadata(args.model_dir)
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(meta, indent=2, sort_keys=True), file=file)
    return 0


def run_evaluate(args: argparse.Namespace, *, file=sys.stdout) -> int:
    try:
        result = run_evaluation(
            EvalConfig(
                dataset_csv=args.dataset,
                models_dir=args.models_dir,
                output_dir=args.output_dir,
                split_manifest=args.split_manifest,
                dataset_manifest=args.dataset_manifest,
                partition=args.partition,
                bootstrap_samples=args.bootstrap_samples,
                bootstrap_seed=args.bootstrap_seed,
                timing_repeats=args.timing_repeats,
                force=args.force,
                experiment_id=args.experiment_id,
            )
        )
    except (EvaluationError, ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    summary = {
        "experiment_id": result["manifest"]["experiment_id"],
        "partition": result["manifest"]["partition"],
        "n_instances": result["n_instances"],
        "environment_counts": result["manifest"]["environment_counts"],
        "primary": result["manifest"]["primary"],
        "secondary": result["manifest"]["secondary"],
        "output_dir": Path(args.output_dir).as_posix(),
        "oracle_comparison": result["oracle_comparison"],
        "uncertainty": result["uncertainty"],
    }
    print(json.dumps(summary, indent=2, sort_keys=True), file=file)
    return 0


def run_analyze(args: argparse.Namespace, *, file=sys.stdout) -> int:
    try:
        result = run_analysis(
            AnalysisConfig(
                eval_dir=args.eval_dir,
                output_dir=args.output_dir,
                models_dir=args.models_dir,
                dataset_manifest=args.dataset_manifest,
                training_report=args.training_report,
            )
        )
    except (FileNotFoundError, KeyError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(result, indent=2, sort_keys=True), file=file)
    return 0



def run_diagnose(args: argparse.Namespace, *, file=sys.stdout) -> int:
    try:
        artifacts = load_eval_artifacts(args.eval_dir)
        result = run_diagnostic(
            artifacts,
            dataset_csv=args.dataset,
            output_dir=args.output_dir,
        )
    except (FileNotFoundError, KeyError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True), file=file)
    return 0



def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "generate":
        try:
            return run_generate(args)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    if args.command == "dataset":
        return run_dataset(args)
    if args.command == "train":
        return run_train(args)
    if args.command == "inspect-model":
        return run_inspect_model(args)
    if args.command == "evaluate":
        return run_evaluate(args)
    if args.command == "analyze":
        return run_analyze(args)
    if args.command == "diagnose":
        return run_diagnose(args)
    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
