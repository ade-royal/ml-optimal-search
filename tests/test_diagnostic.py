"""Post-hoc diagnostic tests (no full experiment rerun)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from ml_optimal_search.analysis.diagnostic import (
    diagnose_by_environment,
    environment_ml_capture,
    environment_oracle_headroom,
    is_oracle_beneficial,
    missed_and_false_gbfs,
    opportunity_capture,
    recover_configured_density,
    run_diagnostic,
    savings_percentage,
)
from ml_optimal_search.analysis.io_utils import load_eval_artifacts
from ml_optimal_search.cli import main
from ml_optimal_search.maps.types import compute_map_id


def _row(**kwargs):
    base = {
        "instance_id": "i",
        "map_id": "m",
        "environment_type": "random",
        "astar_expansions": 100,
        "greedy_expansions": 60,
        "greedy_optimal": 1,
        "astar_cost": 10,
        "greedy_cost": 10,
        "oracle_expansions": 60,
        "oracle_selected": "gbfs",
        "random_forest_expansions": 100,
        "random_forest_cost": 10,
        "random_forest_selected": "astar",
    }
    base.update(kwargs)
    return base


def test_oracle_beneficial_and_savings():
    good = _row()
    assert is_oracle_beneficial(good) is True
    assert is_oracle_beneficial(_row(greedy_optimal=0, oracle_expansions=100, oracle_selected="astar")) is False
    assert is_oracle_beneficial(_row(greedy_expansions=100, oracle_expansions=100, oracle_selected="astar")) is False

    rows = [
        _row(astar_expansions=100, greedy_expansions=60, oracle_expansions=60),
        _row(
            instance_id="j",
            astar_expansions=50,
            greedy_expansions=80,
            greedy_optimal=0,
            greedy_cost=12,
            oracle_expansions=50,
            oracle_selected="astar",
            random_forest_expansions=50,
            random_forest_selected="astar",
        ),
    ]
    head = environment_oracle_headroom(rows)
    assert head["n_instances"] == 2
    assert head["mean_astar_expansions"] == pytest.approx(75.0)
    assert head["mean_oracle_expansions"] == pytest.approx(55.0)
    assert head["oracle_mean_savings_vs_astar"] == pytest.approx(20.0)
    assert head["oracle_savings_pct_vs_astar"] == pytest.approx(100.0 * 20.0 / 75.0)
    assert head["n_oracle_beneficial"] == 1
    assert head["pct_oracle_beneficial"] == pytest.approx(50.0)


def test_opportunity_capture_and_zero_headroom():
    assert opportunity_capture(10.0, 20.0) == pytest.approx(50.0)
    assert opportunity_capture(30.0, 20.0) == pytest.approx(150.0)  # can exceed 100
    assert opportunity_capture(-5.0, 20.0) == pytest.approx(-25.0)  # can be negative
    assert opportunity_capture(10.0, 0.0) is None
    assert opportunity_capture(10.0, -1.0) is None
    assert savings_percentage(0.0, 0.0) is None

    # Zero oracle headroom environment
    rows = [
        _row(
            greedy_expansions=100,
            oracle_expansions=100,
            oracle_selected="astar",
            random_forest_expansions=100,
        )
    ]
    cap = environment_ml_capture(rows)
    assert cap["oracle_mean_savings_vs_astar"] == pytest.approx(0.0)
    assert cap["opportunity_capture_pct"] is None


def test_missed_opportunities_and_suboptimal_gbfs():
    rows = [
        # missed: oracle wants GBFS, RF chose A*
        _row(instance_id="miss"),
        # captured
        _row(
            instance_id="hit",
            random_forest_expansions=60,
            random_forest_selected="gbfs",
        ),
        # suboptimal GBFS selection
        _row(
            instance_id="bad",
            greedy_optimal=0,
            greedy_cost=15,
            greedy_expansions=40,
            oracle_expansions=100,
            oracle_selected="astar",
            random_forest_expansions=40,
            random_forest_cost=15,
            random_forest_selected="gbfs",
        ),
    ]
    miss = missed_and_false_gbfs(rows)
    assert miss["n_oracle_beneficial"] == 2
    assert miss["n_missed_opportunities"] == 1
    assert miss["pct_of_oracle_beneficial_missed"] == pytest.approx(50.0)
    assert miss["total_expansions_missed"] == pytest.approx(40.0)
    assert miss["n_suboptimal_gbfs_selections"] == 1


def test_environment_aggregation():
    rows = [
        _row(environment_type="maze", instance_id="m1"),
        _row(
            environment_type="random",
            instance_id="r1",
            greedy_optimal=0,
            greedy_cost=12,
            greedy_expansions=40,
            oracle_expansions=100,
            oracle_selected="astar",
            random_forest_expansions=100,
            random_forest_selected="astar",
        ),
    ]
    table = diagnose_by_environment(rows)
    assert {r["environment_type"] for r in table} == {"maze", "random"}
    maze = next(r for r in table if r["environment_type"] == "maze")
    assert maze["n_oracle_beneficial"] == 1
    assert maze["opportunity_capture_pct"] == pytest.approx(0.0)  # RF saved 0 of 40


def test_recover_density():
    mid = compute_map_id(
        "random",
        width=32,
        height=32,
        seed=123,
        parameters={"density": 0.2, "process": "independent_bernoulli"},
    )
    assert recover_configured_density(mid) == pytest.approx(0.2)


def _mini_eval_and_dataset(tmp_path: Path):
    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()
    dens = 0.1
    seed = 99
    w = h = 32
    map_id = compute_map_id(
        "random",
        width=w,
        height=h,
        seed=seed,
        parameters={"density": dens, "process": "independent_bernoulli"},
    )
    rows = [
        _row(
            instance_id="rand-p0000",
            map_id=map_id,
            environment_type="random",
            astar_expansions=80,
            greedy_expansions=50,
            oracle_expansions=50,
            random_forest_expansions=80,
            random_forest_selected="astar",
        ),
        _row(
            instance_id="maze-p0000",
            map_id="maze-x",
            environment_type="maze",
            astar_expansions=200,
            greedy_expansions=150,
            oracle_expansions=150,
            random_forest_expansions=150,
            random_forest_selected="gbfs",
        ),
    ]
    fields = list(rows[0].keys())
    with (eval_dir / "test_results.csv").open("w", encoding="utf-8", newline="") as f:
        wri = csv.DictWriter(f, fieldnames=fields)
        wri.writeheader()
        wri.writerows(rows)

    summary = {
        "always_astar": {
            "mean_expansions": 140.0,
            "mean_expansion_savings_vs_astar": 0.0,
            "n": 2,
        },
        "always_gbfs": {
            "mean_expansions": 100.0,
            "mean_expansion_savings_vs_astar": 40.0,
            "n": 2,
        },
        "oracle": {
            "mean_expansions": 100.0,
            "mean_expansion_savings_vs_astar": 40.0,
            "n": 2,
        },
        "selector_random_forest_0.70": {
            "mean_expansions": 115.0,
            "mean_expansion_savings_vs_astar": 25.0,
            "n": 2,
        },
        "selector_decision_tree_0.70": {
            "mean_expansions": 115.0,
            "mean_expansion_savings_vs_astar": 25.0,
            "n": 2,
        },
    }
    (eval_dir / "summary_metrics.json").write_text(json.dumps(summary) + "\n", encoding="utf-8")
    with (eval_dir / "environment_metrics.csv").open("w", encoding="utf-8", newline="") as f:
        wri = csv.DictWriter(
            f,
            fieldnames=[
                "environment_type",
                "approach",
                "n",
                "optimality_rate",
                "mean_expansions",
                "mean_expansion_savings_vs_astar",
                "mean_total_runtime",
            ],
        )
        wri.writeheader()
        wri.writerow({
            "environment_type": "random",
            "approach": "selector_random_forest_0.70",
            "n": 1,
            "optimality_rate": 1.0,
            "mean_expansions": 80.0,
            "mean_expansion_savings_vs_astar": 0.0,
            "mean_total_runtime": 0.001,
        })
        wri.writerow({
            "environment_type": "maze",
            "approach": "selector_random_forest_0.70",
            "n": 1,
            "optimality_rate": 1.0,
            "mean_expansions": 150.0,
            "mean_expansion_savings_vs_astar": 50.0,
            "mean_total_runtime": 0.001,
        })
    (eval_dir / "oracle_comparison.csv").write_text("approach,n\noracle,2\n", encoding="utf-8")
    (eval_dir / "uncertainty.json").write_text("{}\n", encoding="utf-8")
    (eval_dir / "runtime_summary.json").write_text("{}\n", encoding="utf-8")
    (eval_dir / "evaluation_manifest.json").write_text(
        json.dumps({"n_instances": 2, "environment_counts": {"random": 1, "maze": 1}}) + "\n",
        encoding="utf-8",
    )

    ds = tmp_path / "dataset.csv"
    with ds.open("w", encoding="utf-8", newline="") as f:
        wri = csv.DictWriter(
            f,
            fieldnames=[
                "instance_id",
                "map_id",
                "grid_width",
                "grid_height",
                "requested_width",
                "requested_height",
                "obstacle_density",
            ],
        )
        wri.writeheader()
        wri.writerow({
            "instance_id": "rand-p0000",
            "map_id": map_id,
            "grid_width": w,
            "grid_height": h,
            "requested_width": w,
            "requested_height": h,
            "obstacle_density": 0.1,
        })
        wri.writerow({
            "instance_id": "maze-p0000",
            "map_id": "maze-x",
            "grid_width": 31,
            "grid_height": 31,
            "requested_width": 32,
            "requested_height": 32,
            "obstacle_density": 0.5,
        })
    return eval_dir, ds


def test_run_diagnostic_exports(tmp_path: Path):
    eval_dir, ds = _mini_eval_and_dataset(tmp_path)
    artifacts = load_eval_artifacts(eval_dir)
    out = tmp_path / "diagnostic"
    manifest = run_diagnostic(artifacts, dataset_csv=ds, output_dir=out)
    assert manifest["crosscheck_phase5_all_match"] is True
    assert (out / "DIAGNOSTIC_REPORT.md").is_file()
    assert (out / "environment_oracle_ml.csv").is_file()
    assert (out / "random_obstacle_breakdown.csv").is_file()
    assert (out / "missed_opportunities.json").is_file()
    assert (out / "paper_relevant_findings.md").is_file()
    # Phase 5 artifacts untouched
    assert (eval_dir / "summary_metrics.json").is_file()


def test_cli_diagnose(tmp_path: Path):
    eval_dir, ds = _mini_eval_and_dataset(tmp_path)
    out = tmp_path / "diag-out"
    code = main([
        "diagnose",
        "--eval-dir",
        str(eval_dir),
        "--dataset",
        str(ds),
        "--output-dir",
        str(out),
    ])
    assert code == 0
    assert (out / "diagnostic_manifest.json").is_file()
