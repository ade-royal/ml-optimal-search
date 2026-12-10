"""Generate paper-ready tables from saved experiment artifacts."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from ml_optimal_search.analysis.contribution import environment_contribution
from ml_optimal_search.analysis.io_utils import EvalArtifacts
from ml_optimal_search.analysis.rule_baseline import evaluate_maze_rule_baseline


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def _write_markdown(path: Path, title: str, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"## {title}", ""]
    lines.append("| " + " | ".join(fieldnames) + " |")
    lines.append("| " + " | ".join(["---"] * len(fieldnames)) + " |")
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(k, "")) for k in fieldnames) + " |")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _fmt(value: Any, digits: int = 4) -> Any:
    if value is None or value == "":
        return ""
    if isinstance(value, float):
        return round(value, digits)
    return value


def generate_tables(
    artifacts: EvalArtifacts,
    *,
    output_dir: Path,
    dataset_manifest: dict[str, Any] | None = None,
    training_report: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """Create Tables 1–6 as CSV + Markdown from artifacts (no hardcoded numbers)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    # Table 1: dataset composition
    env_counts = artifacts.manifest.get("environment_counts", {})
    t1 = []
    for env, n in sorted(env_counts.items()):
        t1.append({
            "environment": env,
            "test_instances": n,
            "notes": (
                "Unique-path structure; GBFS always optimal on solvable instances"
                if env == "maze"
                else "GBFS may be suboptimal"
            ),
        })
    if dataset_manifest:
        t1_meta = {
            "environment": "ALL",
            "test_instances": artifacts.manifest.get("n_instances"),
            "notes": (
                f"full dataset accepted={dataset_manifest.get('stats', {}).get('accepted')}; "
                f"checksum={artifacts.manifest.get('dataset_sha256', '')[:12]}..."
            ),
        }
        t1.append(t1_meta)
    fields1 = ["environment", "test_instances", "notes"]
    _write_csv(output_dir / "table1_dataset_composition.csv", t1, fields1)
    _write_markdown(output_dir / "table1_dataset_composition.md", "Table 1. Dataset composition (held-out test)", t1, fields1)
    written["table1"] = output_dir / "table1_dataset_composition.csv"

    # Table 2: validation classification (from training report if available)
    t2 = []
    if training_report:
        baselines = training_report.get("baselines_validation", {})
        for name, metrics in baselines.items():
            t2.append({
                "model": name,
                "split": "validation",
                "accuracy": _fmt(metrics.get("accuracy")),
                "precision": _fmt(metrics.get("precision")),
                "recall": _fmt(metrics.get("recall")),
                "f1": _fmt(metrics.get("f1")),
            })
        for model_key, label in (
            ("decision_tree", "decision_tree"),
            ("random_forest", "random_forest"),
        ):
            overall = training_report[model_key]["validation_classification"]["overall"]
            t2.append({
                "model": label,
                "split": "validation",
                "accuracy": _fmt(overall.get("accuracy")),
                "precision": _fmt(overall.get("precision")),
                "recall": _fmt(overall.get("recall")),
                "f1": _fmt(overall.get("f1")),
            })
    fields2 = ["model", "split", "accuracy", "precision", "recall", "f1"]
    _write_csv(output_dir / "table2_validation_classification.csv", t2, fields2)
    _write_markdown(output_dir / "table2_validation_classification.md", "Table 2. Validation classification", t2, fields2)
    written["table2"] = output_dir / "table2_validation_classification.csv"

    # Table 3: held-out overall
    order = [
        "always_astar",
        "always_gbfs",
        "selector_random_forest_0.70",
        "selector_decision_tree_0.70",
        "oracle",
    ]
    t3 = []
    for name in order:
        m = artifacts.summary[name]
        t3.append({
            "approach": name,
            "n": m["n"],
            "optimality_rate": _fmt(m["optimality_rate"]),
            "mean_expansions": _fmt(m["mean_expansions"], 2),
            "median_expansions": _fmt(m["median_expansions"], 2),
            "mean_expansion_savings_vs_astar": _fmt(m["mean_expansion_savings_vs_astar"], 2),
            "mean_path_cost_overhead": _fmt(m["mean_path_cost_overhead"], 4),
            "mean_total_runtime_s": _fmt(m.get("mean_total_runtime"), 6),
            "deployable": name != "oracle",
        })
    fields3 = [
        "approach", "n", "optimality_rate", "mean_expansions", "median_expansions",
        "mean_expansion_savings_vs_astar", "mean_path_cost_overhead", "mean_total_runtime_s",
        "deployable",
    ]
    _write_csv(output_dir / "table3_heldout_overall.csv", t3, fields3)
    _write_markdown(output_dir / "table3_heldout_overall.md", "Table 3. Held-out test performance", t3, fields3)
    written["table3"] = output_dir / "table3_heldout_overall.csv"

    # Table 4: per-environment
    t4 = []
    for row in artifacts.environment_metrics:
        if row["approach"] not in {
            "always_astar",
            "always_gbfs",
            "selector_random_forest_0.70",
            "selector_decision_tree_0.70",
            "oracle",
        }:
            continue
        t4.append({
            "environment": row["environment_type"],
            "approach": row["approach"],
            "n": row["n"],
            "optimality_rate": _fmt(float(row["optimality_rate"])),
            "mean_expansions": _fmt(float(row["mean_expansions"]), 2),
            "mean_expansion_savings_vs_astar": _fmt(float(row["mean_expansion_savings_vs_astar"]), 2),
            "mean_total_runtime_s": _fmt(float(row["mean_total_runtime"])) if row.get("mean_total_runtime") not in ("", None) else "",
        })
    t4.sort(key=lambda r: (r["environment"], r["approach"]))
    fields4 = [
        "environment", "approach", "n", "optimality_rate", "mean_expansions",
        "mean_expansion_savings_vs_astar", "mean_total_runtime_s",
    ]
    _write_csv(output_dir / "table4_per_environment.csv", t4, fields4)
    _write_markdown(output_dir / "table4_per_environment.md", "Table 4. Per-environment selector performance", t4, fields4)
    written["table4"] = output_dir / "table4_per_environment.csv"

    # Table 5: runtime
    t5 = []
    for name in order:
        m = artifacts.summary[name]
        t5.append({
            "approach": name,
            "mean_search_runtime_s": _fmt(m.get("mean_search_runtime"), 6),
            "mean_feature_extraction_s": _fmt(m.get("mean_feature_extraction_runtime"), 6),
            "mean_inference_s": _fmt(m.get("mean_inference_runtime"), 6),
            "mean_total_runtime_s": _fmt(m.get("mean_total_runtime"), 6),
            "note": (
                "total includes features+inference+selected search"
                if name.startswith("selector_")
                else ("not deployable" if name == "oracle" else "search only")
            ),
        })
    fields5 = [
        "approach", "mean_search_runtime_s", "mean_feature_extraction_s",
        "mean_inference_s", "mean_total_runtime_s", "note",
    ]
    _write_csv(output_dir / "table5_runtime.csv", t5, fields5)
    _write_markdown(output_dir / "table5_runtime.md", "Table 5. Runtime comparison", t5, fields5)
    written["table5"] = output_dir / "table5_runtime.csv"

    # Table 6: exploratory rule baseline
    rule = evaluate_maze_rule_baseline(artifacts)
    t6 = [
        {
            "approach": "domain_aware_maze_rule",
            "label": rule["label"],
            "optimality_rate": _fmt(rule["optimality_rate"]),
            "mean_expansions": _fmt(rule["mean_expansions"], 2),
            "mean_expansion_savings_vs_astar": _fmt(rule["mean_expansion_savings_vs_astar"], 2),
            "equal_information_comparison": False,
        },
        {
            "approach": "selector_random_forest_0.70",
            "label": "Frozen primary ML selector",
            "optimality_rate": _fmt(rf := artifacts.summary["selector_random_forest_0.70"]["optimality_rate"]),
            "mean_expansions": _fmt(artifacts.summary["selector_random_forest_0.70"]["mean_expansions"], 2),
            "mean_expansion_savings_vs_astar": _fmt(
                artifacts.summary["selector_random_forest_0.70"]["mean_expansion_savings_vs_astar"], 2
            ),
            "equal_information_comparison": True,
        },
        {
            "approach": "selector_decision_tree_0.70",
            "label": "Frozen secondary ML selector",
            "optimality_rate": _fmt(artifacts.summary["selector_decision_tree_0.70"]["optimality_rate"]),
            "mean_expansions": _fmt(artifacts.summary["selector_decision_tree_0.70"]["mean_expansions"], 2),
            "mean_expansion_savings_vs_astar": _fmt(
                artifacts.summary["selector_decision_tree_0.70"]["mean_expansion_savings_vs_astar"], 2
            ),
            "equal_information_comparison": True,
        },
    ]
    fields6 = [
        "approach", "label", "optimality_rate", "mean_expansions",
        "mean_expansion_savings_vs_astar", "equal_information_comparison",
    ]
    _write_csv(output_dir / "table6_exploratory_rule_baseline.csv", t6, fields6)
    _write_markdown(
        output_dir / "table6_exploratory_rule_baseline.md",
        "Table 6. Exploratory domain-aware baseline (post-hoc)",
        t6,
        fields6,
    )
    written["table6"] = output_dir / "table6_exploratory_rule_baseline.csv"

    # Also dump contribution table helper
    contrib = environment_contribution(artifacts)
    contrib_rows = []
    for selector, payload in contrib["by_environment"].items():
        for env, stats in payload["environments"].items():
            contrib_rows.append({
                "selector": selector,
                "environment": env,
                **{k: _fmt(v, 4) if isinstance(v, float) else v for k, v in stats.items()},
            })
    fields_c = [
        "selector", "environment", "n", "astar_mean_expansions", "gbfs_mean_expansions",
        "selector_mean_expansions", "selector_optimality_rate", "mean_savings_vs_astar",
        "aggregate_savings", "pct_of_total_aggregate_savings",
    ]
    _write_csv(output_dir / "table_env_contribution.csv", contrib_rows, fields_c)
    written["contribution"] = output_dir / "table_env_contribution.csv"

    (output_dir / "tables_index.json").write_text(
        json.dumps({k: v.as_posix() for k, v in written.items()}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return written
