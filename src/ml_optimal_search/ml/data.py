"""Load and validate Phase 3 labeled datasets for ML training."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

from ml_optimal_search.dataset.io import read_dataset_csv, sha256_file
from ml_optimal_search.dataset.schema import DATASET_COLUMNS
from ml_optimal_search.features import FEATURE_NAMES

LABEL_COLUMN = "greedy_optimal"
META_COLUMNS = (
    "instance_id",
    "map_id",
    "environment_type",
    "astar_cost",
    "astar_expansions",
    "greedy_cost",
    "greedy_expansions",
)


class DatasetValidationError(ValueError):
    """Raised when a labeled dataset fails Phase 4 validation checks."""


@dataclass(frozen=True)
class LabeledDataset:
    """Validated in-memory dataset for training and evaluation."""

    rows: list[dict[str, Any]]
    feature_names: tuple[str, ...]
    csv_path: Path
    manifest: Optional[dict[str, Any]]
    dataset_sha256: str

    def __len__(self) -> int:
        return len(self.rows)

    def feature_matrix(self, indices: list[int] | None = None) -> np.ndarray:
        rows = self.rows if indices is None else [self.rows[i] for i in indices]
        data = [[float(r[name]) for name in self.feature_names] for r in rows]
        return np.asarray(data, dtype=np.float64)

    def labels(self, indices: list[int] | None = None) -> np.ndarray:
        rows = self.rows if indices is None else [self.rows[i] for i in indices]
        return np.asarray([int(r[LABEL_COLUMN]) for r in rows], dtype=np.int64)

    def environments(self, indices: list[int] | None = None) -> list[str]:
        rows = self.rows if indices is None else [self.rows[i] for i in indices]
        return [str(r["environment_type"]) for r in rows]

    def map_ids(self, indices: list[int] | None = None) -> list[str]:
        rows = self.rows if indices is None else [self.rows[i] for i in indices]
        return [str(r["map_id"]) for r in rows]


def _to_float(value: Any, column: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise DatasetValidationError(f"non-numeric value in column {column}: {value!r}") from exc
    if not math.isfinite(number):
        raise DatasetValidationError(f"non-finite value in column {column}: {value!r}")
    return number


def validate_rows(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Validate CSV rows and return typed dictionaries."""
    if not rows:
        raise DatasetValidationError("dataset is empty")

    required = set(DATASET_COLUMNS)
    missing = required - set(rows[0].keys())
    if missing:
        raise DatasetValidationError(f"missing required columns: {sorted(missing)}")

    parsed: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for i, raw in enumerate(rows):
        instance_id = str(raw["instance_id"])
        if instance_id in seen_ids:
            raise DatasetValidationError(f"duplicate instance_id: {instance_id}")
        seen_ids.add(instance_id)

        map_id = str(raw["map_id"]).strip()
        if not map_id:
            raise DatasetValidationError(f"row {i}: empty map_id")

        label = int(float(raw[LABEL_COLUMN]))
        if label not in (0, 1):
            raise DatasetValidationError(f"row {i}: label must be 0/1; got {raw[LABEL_COLUMN]!r}")

        astar_found = int(float(raw["astar_found"]))
        greedy_found = int(float(raw["greedy_found"]))
        if astar_found != 1 or greedy_found != 1:
            raise DatasetValidationError(
                f"row {i}: primary dataset rows must be solvable; "
                f"astar_found={astar_found}, greedy_found={greedy_found}"
            )

        astar_cost = int(float(raw["astar_cost"]))
        greedy_cost = int(float(raw["greedy_cost"]))
        if greedy_cost < astar_cost:
            raise DatasetValidationError(
                f"row {i}: greedy_cost {greedy_cost} < astar_cost {astar_cost}"
            )
        expected_label = 1 if greedy_cost == astar_cost else 0
        if label != expected_label:
            raise DatasetValidationError(
                f"row {i}: greedy_optimal={label} inconsistent with costs "
                f"(astar={astar_cost}, greedy={greedy_cost})"
            )

        astar_exp = int(float(raw["astar_expansions"]))
        greedy_exp = int(float(raw["greedy_expansions"]))
        savings = int(float(raw["greedy_expansion_savings"]))
        if savings != astar_exp - greedy_exp:
            raise DatasetValidationError(
                f"row {i}: greedy_expansion_savings={savings} != "
                f"astar_expansions-greedy_expansions={astar_exp - greedy_exp}"
            )

        typed: dict[str, Any] = dict(raw)
        typed["instance_id"] = instance_id
        typed["map_id"] = map_id
        typed["environment_type"] = str(raw["environment_type"])
        typed[LABEL_COLUMN] = label
        typed["astar_cost"] = astar_cost
        typed["greedy_cost"] = greedy_cost
        typed["astar_expansions"] = astar_exp
        typed["greedy_expansions"] = greedy_exp
        typed["greedy_expansion_savings"] = savings
        typed["astar_found"] = astar_found
        typed["greedy_found"] = greedy_found

        for name in FEATURE_NAMES:
            typed[name] = _to_float(raw[name], name)

        parsed.append(typed)

    return parsed


def load_labeled_dataset(
    csv_path: Path,
    *,
    manifest_path: Path | None = None,
    expect_sha256: bool = True,
) -> LabeledDataset:
    """Load CSV (+ optional manifest) and validate Phase 3 consistency."""
    csv_path = Path(csv_path)
    try:
        raw_rows = read_dataset_csv(csv_path)
    except ValueError as exc:
        raise DatasetValidationError(str(exc)) from exc
    rows = validate_rows(raw_rows)
    digest = sha256_file(csv_path)

    manifest: dict[str, Any] | None = None
    if manifest_path is None:
        candidate = csv_path.with_name("manifest.json")
        if candidate.is_file():
            manifest_path = candidate
    if manifest_path is not None:
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        if expect_sha256:
            declared = manifest.get("dataset_sha256")
            if declared != digest:
                raise DatasetValidationError(
                    f"manifest dataset_sha256 mismatch: manifest={declared} file={digest}"
                )
        accepted = manifest.get("stats", {}).get("accepted")
        if accepted is not None and int(accepted) != len(rows):
            raise DatasetValidationError(
                f"manifest accepted count {accepted} != csv rows {len(rows)}"
            )

    return LabeledDataset(
        rows=rows,
        feature_names=FEATURE_NAMES,
        csv_path=csv_path,
        manifest=manifest,
        dataset_sha256=digest,
    )
