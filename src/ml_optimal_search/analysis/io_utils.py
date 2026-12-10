"""Load Phase 5 evaluation artifacts for Phase 6 analysis."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class EvalArtifacts:
    eval_dir: Path
    rows: list[dict[str, Any]]
    summary: dict[str, Any]
    environment_metrics: list[dict[str, Any]]
    oracle_comparison: list[dict[str, Any]]
    uncertainty: dict[str, Any]
    runtime_summary: dict[str, Any]
    manifest: dict[str, Any]


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _num(row: dict[str, Any], key: str) -> float:
    value = row[key]
    if value is None or value == "":
        raise KeyError(key)
    return float(value)


def load_eval_artifacts(eval_dir: Path) -> EvalArtifacts:
    eval_dir = Path(eval_dir)
    required = [
        "test_results.csv",
        "summary_metrics.json",
        "environment_metrics.csv",
        "oracle_comparison.csv",
        "uncertainty.json",
        "runtime_summary.json",
        "evaluation_manifest.json",
    ]
    missing = [name for name in required if not (eval_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"missing evaluation artifacts in {eval_dir}: {missing}")

    raw_rows = _read_csv(eval_dir / "test_results.csv")
    rows: list[dict[str, Any]] = []
    for raw in raw_rows:
        typed: dict[str, Any] = dict(raw)
        for key, value in raw.items():
            if key in {"instance_id", "map_id", "environment_type", "oracle_selected",
                       "random_forest_selected", "decision_tree_selected"}:
                continue
            if value == "" or value is None:
                typed[key] = None
                continue
            try:
                if key in {"greedy_optimal"} or key.endswith("_expansions") or key.endswith("_cost"):
                    typed[key] = int(float(value))
                else:
                    typed[key] = float(value)
            except ValueError:
                typed[key] = value
        rows.append(typed)

    return EvalArtifacts(
        eval_dir=eval_dir,
        rows=rows,
        summary=json.loads((eval_dir / "summary_metrics.json").read_text(encoding="utf-8")),
        environment_metrics=_read_csv(eval_dir / "environment_metrics.csv"),
        oracle_comparison=_read_csv(eval_dir / "oracle_comparison.csv"),
        uncertainty=json.loads((eval_dir / "uncertainty.json").read_text(encoding="utf-8")),
        runtime_summary=json.loads((eval_dir / "runtime_summary.json").read_text(encoding="utf-8")),
        manifest=json.loads((eval_dir / "evaluation_manifest.json").read_text(encoding="utf-8")),
    )


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def median(values: list[float]) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[mid])
    return float((ordered[mid - 1] + ordered[mid]) / 2)
