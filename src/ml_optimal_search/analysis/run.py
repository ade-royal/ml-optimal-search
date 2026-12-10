"""Orchestrate Phase 6 analysis from frozen evaluation artifacts."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ml_optimal_search.analysis.contribution import environment_contribution
from ml_optimal_search.analysis.figures import generate_figures
from ml_optimal_search.analysis.io_utils import load_eval_artifacts
from ml_optimal_search.analysis.report import write_findings
from ml_optimal_search.analysis.rule_baseline import evaluate_maze_rule_baseline
from ml_optimal_search.analysis.tables import generate_tables
from ml_optimal_search.analysis.verify import verify_summary_metrics


@dataclass(frozen=True)
class AnalysisConfig:
    eval_dir: Path = Path("artifacts/eval")
    output_dir: Path = Path("artifacts/analysis")
    models_dir: Path | None = Path("artifacts/models")
    dataset_manifest: Path | None = Path("artifacts/dataset/manifest.json")
    training_report: Path | None = Path("artifacts/models/training_report.json")
    # Never overwrite Phase 5 eval artifacts; analysis writes only under output_dir.


def _load_json(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    path = Path(path)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def run_analysis(config: AnalysisConfig) -> dict[str, Any]:
    """Verify Phase 5 metrics and export tables, figures, and findings."""
    eval_dir = Path(config.eval_dir)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    artifacts = load_eval_artifacts(eval_dir)
    verification = verify_summary_metrics(artifacts)
    (output_dir / "verification.json").write_text(
        json.dumps(verification, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    contrib = environment_contribution(artifacts)
    (output_dir / "environment_contribution.json").write_text(
        json.dumps(contrib, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    rule = evaluate_maze_rule_baseline(artifacts)
    (output_dir / "rule_baseline.json").write_text(
        json.dumps(rule, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    tables_dir = output_dir / "tables"
    table_paths = generate_tables(
        artifacts,
        output_dir=tables_dir,
        dataset_manifest=_load_json(config.dataset_manifest),
        training_report=_load_json(config.training_report),
    )

    figures_dir = output_dir / "figures"
    models_dir = Path(config.models_dir) if config.models_dir is not None else None
    figure_paths = generate_figures(
        artifacts,
        output_dir=figures_dir,
        models_dir=models_dir,
    )

    findings_path = write_findings(
        artifacts,
        output_path=output_dir / "FINDINGS.md",
        verification=verification,
    )

    # Preserve Phase 5 paths in a pointer file (do not copy/overwrite eval artifacts).
    pointer = {
        "phase": 6,
        "eval_dir": eval_dir.as_posix(),
        "eval_artifacts_preserved": True,
        "verification_all_match": verification["all_match"],
        "n_instances": verification["n_instances"],
        "environment_counts": verification["environment_counts"],
        "tables": {k: Path(v).as_posix() for k, v in table_paths.items()},
        "figures": {k: Path(v).as_posix() for k, v in figure_paths.items()},
        "findings": findings_path.as_posix(),
        "rule_baseline_label": rule["label"],
    }
    (output_dir / "analysis_manifest.json").write_text(
        json.dumps(pointer, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return pointer
