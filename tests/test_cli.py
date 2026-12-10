"""Subprocess smoke tests for the documented CLI."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    return subprocess.run(
        [sys.executable, "-m", "ml_optimal_search", *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )


def test_cli_help() -> None:
    result = _run_cli("--help")
    assert result.returncode == 0
    assert "generate" in result.stdout
    assert "map" in result.stdout.lower() or "Phase 2" in result.stdout


def test_cli_generate_help_lists_types() -> None:
    result = _run_cli("generate", "--help")
    assert result.returncode == 0
    for map_type in ("random", "maze", "rooms"):
        assert map_type in result.stdout


@pytest.mark.parametrize(
    "args",
    [
        ("generate", "--type", "random", "--width", "12", "--height", "10", "--seed", "42", "--density", "0.2"),
        ("generate", "--type", "maze", "--width", "11", "--height", "11", "--seed", "7"),
        (
            "generate",
            "--type",
            "rooms",
            "--width",
            "16",
            "--height",
            "16",
            "--seed",
            "3",
            "--num-rooms",
            "4",
        ),
    ],
)
def test_cli_generate_each_type_smoke(args: tuple[str, ...]) -> None:
    result = _run_cli(*args)
    assert result.returncode == 0, result.stderr
    assert "map_id" in result.stdout
    assert "Legend:" in result.stdout
    # ASCII body should contain open or blocked markers.
    assert "#" in result.stdout or "." in result.stdout


def test_cli_reproducibility_identical_runs() -> None:
    args = (
        "generate",
        "--type",
        "maze",
        "--width",
        "13",
        "--height",
        "13",
        "--seed",
        "99",
        "--sample-pair",
        "--require-solvable",
    )
    a = _run_cli(*args)
    b = _run_cli(*args)
    assert a.returncode == 0, a.stderr
    assert b.returncode == 0, b.stderr
    assert a.stdout == b.stdout


def test_cli_write_manifest(tmp_path: Path) -> None:
    manifest = tmp_path / "example.manifest.json"
    result = _run_cli(
        "generate",
        "--type",
        "random",
        "--width",
        "8",
        "--height",
        "8",
        "--seed",
        "1",
        "--density",
        "0.1",
        "--sample-pair",
        "--write-manifest",
        str(manifest),
    )
    assert result.returncode == 0, result.stderr
    assert manifest.is_file()
    data = json.loads(manifest.read_text(encoding="utf-8"))
    assert data["map_type"] == "random"
    assert data["seed"] == 1
    assert "map_id" in data
    assert "pair" in data
    assert data["pair"]["start"] != data["pair"]["goal"]
    # No timestamps in deterministic artifacts.
    assert "timestamp" not in data
    assert "created_at" not in data


def test_cli_invalid_args_nonzero() -> None:
    result = _run_cli(
        "generate", "--type", "maze", "--width", "2", "--height", "5", "--seed", "1"
    )
    assert result.returncode != 0
    assert "error:" in result.stderr.lower() or "error:" in result.stderr


def test_cli_dataset_help() -> None:
    result = _run_cli("dataset", "--help")
    assert result.returncode == 0
    assert "--smoke" in result.stdout
    assert "--seed" in result.stdout
    assert "--output-dir" in result.stdout


def test_cli_dataset_smoke(tmp_path: Path) -> None:
    out = tmp_path / "cli_ds"
    result = _run_cli(
        "dataset",
        "--smoke",
        "--seed",
        "0",
        "--output-dir",
        str(out),
    )
    assert result.returncode == 0, result.stderr
    assert (out / "dataset.csv").is_file()
    assert (out / "manifest.json").is_file()
    assert "dataset_sha256" in result.stdout


def test_cli_train_help() -> None:
    result = _run_cli("train", "--help")
    assert result.returncode == 0
    assert "--dataset" in result.stdout
    assert "--split-seed" in result.stdout


def test_cli_train_and_inspect_smoke(tmp_path: Path) -> None:
    # Build a tiny dataset via dataset --smoke, then train.
    data_dir = tmp_path / "data"
    model_dir = tmp_path / "models"
    gen = _run_cli(
        "dataset",
        "--smoke",
        "--seed",
        "0",
        "--output-dir",
        str(data_dir),
        "--instances-per-env",
        "4",
        "--sizes",
        "8",
        "--pairs-per-map",
        "2",
    )
    assert gen.returncode == 0, gen.stderr
    train = _run_cli(
        "train",
        "--dataset",
        str(data_dir / "dataset.csv"),
        "--output-dir",
        str(model_dir),
        "--split-seed",
        "0",
        "--train-seed",
        "0",
    )
    assert train.returncode == 0, train.stderr
    assert (model_dir / "training_report.json").is_file()
    inspect = _run_cli("inspect-model", str(model_dir / "random_forest"))
    assert inspect.returncode == 0, inspect.stderr
    assert "feature_names" in inspect.stdout
    assert "hyperparameters" in inspect.stdout


def test_cli_evaluate_help() -> None:
    result = _run_cli("evaluate", "--help")
    assert result.returncode == 0
    assert "--partition" in result.stdout
    assert "--models-dir" in result.stdout


def test_cli_evaluate_validation_smoke(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    models_dir = tmp_path / "models"
    eval_dir = tmp_path / "eval"
    gen = _run_cli(
        "dataset",
        "--smoke",
        "--seed",
        "1",
        "--output-dir",
        str(data_dir),
        "--instances-per-env",
        "6",
        "--sizes",
        "8",
        "--pairs-per-map",
        "2",
    )
    assert gen.returncode == 0, gen.stderr
    train = _run_cli(
        "train",
        "--dataset",
        str(data_dir / "dataset.csv"),
        "--output-dir",
        str(models_dir),
        "--split-seed",
        "0",
        "--train-seed",
        "0",
    )
    assert train.returncode == 0, train.stderr
    ev = _run_cli(
        "evaluate",
        "--dataset",
        str(data_dir / "dataset.csv"),
        "--models-dir",
        str(models_dir),
        "--output-dir",
        str(eval_dir),
        "--partition",
        "validation",
        "--bootstrap-samples",
        "20",
        "--experiment-id",
        "cli-eval-smoke",
    )
    assert ev.returncode == 0, ev.stderr
    assert (eval_dir / "summary_metrics.json").is_file()
    assert "oracle_comparison" in ev.stdout
