"""Phase 6 analysis tests (no full experiment rerun)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from ml_optimal_search.analysis.contribution import environment_contribution
from ml_optimal_search.analysis.figures import generate_figures
from ml_optimal_search.analysis.io_utils import EvalArtifacts, load_eval_artifacts
from ml_optimal_search.analysis.rule_baseline import LABEL, evaluate_maze_rule_baseline
from ml_optimal_search.analysis.run import AnalysisConfig, run_analysis
from ml_optimal_search.analysis.tables import generate_tables
from ml_optimal_search.analysis.verify import verify_summary_metrics
from ml_optimal_search.cli import main


def _write_mini_eval(tmp_path: Path) -> Path:
    """Tiny deterministic held-out-like artifacts for unit tests."""
    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()
    rows = [
        # maze: GBFS optimal and fewer expansions
        {
            "instance_id": "i0",
            "map_id": "maze_a",
            "environment_type": "maze",
            "astar_cost": 10,
            "astar_expansions": 40,
            "greedy_cost": 10,
            "greedy_expansions": 20,
            "greedy_optimal": 1,
            "always_astar_expansions": 40,
            "always_astar_runtime": 0.001,
            "always_gbfs_expansions": 20,
            "always_gbfs_runtime": 0.0005,
            "oracle_expansions": 20,
            "oracle_selected": "gbfs",
            "random_forest_expansions": 20,
            "random_forest_cost": 10,
            "random_forest_selected": "gbfs",
            "random_forest_total_runtime": 0.003,
            "decision_tree_expansions": 20,
            "decision_tree_cost": 10,
            "decision_tree_selected": "gbfs",
            "decision_tree_total_runtime": 0.002,
        },
        # random: GBFS suboptimal; selectors choose A*
        {
            "instance_id": "i1",
            "map_id": "rand_a",
            "environment_type": "random",
            "astar_cost": 8,
            "astar_expansions": 30,
            "greedy_cost": 12,
            "greedy_expansions": 15,
            "greedy_optimal": 0,
            "always_astar_expansions": 30,
            "always_astar_runtime": 0.001,
            "always_gbfs_expansions": 15,
            "always_gbfs_runtime": 0.0004,
            "oracle_expansions": 30,
            "oracle_selected": "astar",
            "random_forest_expansions": 30,
            "random_forest_cost": 8,
            "random_forest_selected": "astar",
            "random_forest_total_runtime": 0.004,
            "decision_tree_expansions": 30,
            "decision_tree_cost": 8,
            "decision_tree_selected": "astar",
            "decision_tree_total_runtime": 0.0025,
        },
        # rooms: GBFS optimal; RF chooses GBFS
        {
            "instance_id": "i2",
            "map_id": "rooms_a",
            "environment_type": "rooms",
            "astar_cost": 6,
            "astar_expansions": 25,
            "greedy_cost": 6,
            "greedy_expansions": 18,
            "greedy_optimal": 1,
            "always_astar_expansions": 25,
            "always_astar_runtime": 0.0009,
            "always_gbfs_expansions": 18,
            "always_gbfs_runtime": 0.0003,
            "oracle_expansions": 18,
            "oracle_selected": "gbfs",
            "random_forest_expansions": 18,
            "random_forest_cost": 6,
            "random_forest_selected": "gbfs",
            "random_forest_total_runtime": 0.0035,
            "decision_tree_expansions": 25,
            "decision_tree_cost": 6,
            "decision_tree_selected": "astar",
            "decision_tree_total_runtime": 0.0022,
        },
    ]
    fieldnames = list(rows[0].keys())
    with (eval_dir / "test_results.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    def approach(name, expansions, costs, runtimes, opt, savings, overhead):
        n = len(expansions)
        return {
            "name": name,
            "n": n,
            "optimality_rate": sum(opt) / n,
            "mean_expansions": sum(expansions) / n,
            "median_expansions": sorted(expansions)[n // 2],
            "mean_expansion_savings_vs_astar": sum(savings) / n,
            "mean_path_cost_overhead": sum(overhead) / n,
            "max_path_cost_overhead": max(overhead),
            "mean_total_runtime": (sum(runtimes) / n) if runtimes else None,
            "mean_search_runtime": (sum(runtimes) / n) if runtimes else None,
            "mean_feature_extraction_runtime": None,
            "mean_inference_runtime": None,
        }

    summary = {
        "always_astar": approach(
            "always_astar", [40, 30, 25], [10, 8, 6], [0.001, 0.001, 0.0009],
            [1, 1, 1], [0, 0, 0], [0, 0, 0],
        ),
        "always_gbfs": approach(
            "always_gbfs", [20, 15, 18], [10, 12, 6], [0.0005, 0.0004, 0.0003],
            [1, 0, 1], [20, 15, 7], [0, 4, 0],
        ),
        "selector_random_forest_0.70": approach(
            "selector_random_forest_0.70", [20, 30, 18], [10, 8, 6],
            [0.003, 0.004, 0.0035], [1, 1, 1], [20, 0, 7], [0, 0, 0],
        ),
        "selector_decision_tree_0.70": approach(
            "selector_decision_tree_0.70", [20, 30, 25], [10, 8, 6],
            [0.002, 0.0025, 0.0022], [1, 1, 1], [20, 0, 0], [0, 0, 0],
        ),
        "oracle": approach(
            "oracle", [20, 30, 18], [10, 8, 6], [], [1, 1, 1], [20, 0, 7], [0, 0, 0],
        ),
    }
    (eval_dir / "summary_metrics.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    env_rows = []
    for env in ("maze", "random", "rooms"):
        for approach_name in summary:
            env_rows.append({
                "environment_type": env,
                "approach": approach_name,
                "n": 1,
                "optimality_rate": 1.0,
                "mean_expansions": 10.0,
                "mean_expansion_savings_vs_astar": 0.0,
                "mean_total_runtime": 0.001,
            })
    with (eval_dir / "environment_metrics.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(env_rows[0].keys()))
        w.writeheader()
        w.writerows(env_rows)

    (eval_dir / "oracle_comparison.csv").write_text(
        "approach,mean_expansions\nalways_astar,31.6667\n", encoding="utf-8"
    )
    (eval_dir / "uncertainty.json").write_text("{}\n", encoding="utf-8")
    (eval_dir / "runtime_summary.json").write_text("{}\n", encoding="utf-8")
    (eval_dir / "evaluation_manifest.json").write_text(
        json.dumps({
            "n_instances": 3,
            "environment_counts": {"maze": 1, "random": 1, "rooms": 1},
            "dataset_sha256": "abc123deadbeef",
            "partition": "test",
            "primary": {"model": "random_forest", "threshold": 0.7},
            "secondary": {"model": "decision_tree", "threshold": 0.7},
        }) + "\n",
        encoding="utf-8",
    )
    return eval_dir


def test_load_and_verify_matches(tmp_path: Path) -> None:
    eval_dir = _write_mini_eval(tmp_path)
    artifacts = load_eval_artifacts(eval_dir)
    assert len(artifacts.rows) == 3
    result = verify_summary_metrics(artifacts)
    assert result["all_match"] is True
    assert result["n_instances"] == 3
    assert result["environment_counts"] == {"maze": 1, "random": 1, "rooms": 1}


def test_missing_artifacts_raise(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError):
        load_eval_artifacts(empty)


def test_malformed_summary_detected(tmp_path: Path) -> None:
    eval_dir = _write_mini_eval(tmp_path)
    summary = json.loads((eval_dir / "summary_metrics.json").read_text(encoding="utf-8"))
    summary["always_astar"]["mean_expansions"] = 999.0
    (eval_dir / "summary_metrics.json").write_text(json.dumps(summary) + "\n", encoding="utf-8")
    artifacts = load_eval_artifacts(eval_dir)
    result = verify_summary_metrics(artifacts)
    assert result["all_match"] is False
    assert result["n_mismatches"] >= 1


def test_environment_contribution_percentages(tmp_path: Path) -> None:
    artifacts = load_eval_artifacts(_write_mini_eval(tmp_path))
    contrib = environment_contribution(artifacts)
    rf = contrib["by_environment"]["random_forest"]
    pcts = [v["pct_of_total_aggregate_savings"] for v in rf["environments"].values()]
    assert abs(sum(pcts) - 100.0) < 1e-9
    # maze savings 20, rooms 7, random 0 -> maze dominates
    assert rf["environments"]["maze"]["aggregate_savings"] == 20.0
    assert rf["environments"]["random"]["aggregate_savings"] == 0.0
    assert rf["environments"]["rooms"]["aggregate_savings"] == 7.0


def test_rule_baseline_behavior_and_optimality(tmp_path: Path) -> None:
    artifacts = load_eval_artifacts(_write_mini_eval(tmp_path))
    rule = evaluate_maze_rule_baseline(artifacts)
    assert rule["label"] == LABEL
    assert "Post-hoc" in rule["label"]
    assert rule["equal_information_comparison"] is False
    # maze->GBFS(20), random->A*(30), rooms->A*(25) => mean 25
    assert rule["mean_expansions"] == pytest.approx(25.0)
    assert rule["optimality_rate"] == pytest.approx(1.0)
    assert rule["gbfs_assignment_rate"] == pytest.approx(1 / 3)


def test_tables_export_and_calculations(tmp_path: Path) -> None:
    artifacts = load_eval_artifacts(_write_mini_eval(tmp_path))
    out = tmp_path / "tables"
    paths = generate_tables(artifacts, output_dir=out)
    assert paths["table3"].is_file()
    assert paths["table6"].is_file()
    assert paths["contribution"].is_file()
    t3 = list(csv.DictReader(paths["table3"].open(encoding="utf-8")))
    rf_row = next(r for r in t3 if r["approach"] == "selector_random_forest_0.70")
    assert float(rf_row["optimality_rate"]) == pytest.approx(1.0)
    assert float(rf_row["mean_expansions"]) == pytest.approx((20 + 30 + 18) / 3, abs=0.01)
    t6 = list(csv.DictReader(paths["table6"].open(encoding="utf-8")))
    assert any(r["approach"] == "domain_aware_maze_rule" for r in t6)
    md = out / "table3_heldout_overall.md"
    assert md.is_file() and "Table 3" in md.read_text(encoding="utf-8")


def test_figures_smoke(tmp_path: Path) -> None:
    artifacts = load_eval_artifacts(_write_mini_eval(tmp_path))
    fig_dir = tmp_path / "figs"
    written = generate_figures(artifacts, output_dir=fig_dir, models_dir=None)
    assert "fig1" in written and written["fig1"].is_file()
    assert written["fig1"].with_suffix(".pdf").is_file()
    assert "fig6" not in written  # no models_dir


def test_run_analysis_deterministic_outputs(tmp_path: Path) -> None:
    eval_dir = _write_mini_eval(tmp_path)
    out1 = tmp_path / "analysis1"
    out2 = tmp_path / "analysis2"
    r1 = run_analysis(AnalysisConfig(eval_dir=eval_dir, output_dir=out1, models_dir=None,
                                     dataset_manifest=None, training_report=None))
    r2 = run_analysis(AnalysisConfig(eval_dir=eval_dir, output_dir=out2, models_dir=None,
                                     dataset_manifest=None, training_report=None))
    assert r1["verification_all_match"] is True
    assert (out1 / "FINDINGS.md").is_file()
    assert (out1 / "verification.json").read_text(encoding="utf-8") == (
        out2 / "verification.json"
    ).read_text(encoding="utf-8")
    assert (out1 / "rule_baseline.json").read_text(encoding="utf-8") == (
        out2 / "rule_baseline.json"
    ).read_text(encoding="utf-8")
    # Phase 5 artifacts untouched
    assert (eval_dir / "summary_metrics.json").is_file()


def test_cli_analyze_command(tmp_path: Path) -> None:
    eval_dir = _write_mini_eval(tmp_path)
    out = tmp_path / "cli-out"
    code = main([
        "analyze",
        "--eval-dir", str(eval_dir),
        "--output-dir", str(out),
        "--models-dir", str(tmp_path / "missing-models"),
        "--dataset-manifest", str(tmp_path / "no-manifest.json"),
        "--training-report", str(tmp_path / "no-report.json"),
    ])
    assert code == 0
    assert (out / "analysis_manifest.json").is_file()
    assert (out / "tables" / "table3_heldout_overall.csv").is_file()


def test_cli_analyze_missing_eval_dir(tmp_path: Path) -> None:
    code = main([
        "analyze",
        "--eval-dir", str(tmp_path / "does-not-exist"),
        "--output-dir", str(tmp_path / "out"),
    ])
    assert code == 2
