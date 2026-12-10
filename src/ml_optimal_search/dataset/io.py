"""CSV and manifest I/O for labeled datasets."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from ml_optimal_search.dataset.schema import DATASET_COLUMNS, row_values


def sha256_file(path: Path) -> str:
    """Return hex SHA-256 of file contents."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_dataset_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Write rows as CSV with stable ``DATASET_COLUMNS`` header order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(DATASET_COLUMNS)
        for row in rows:
            writer.writerow(row_values(row))


def read_dataset_csv(path: Path) -> list[dict[str, str]]:
    """Read a dataset CSV as a list of string-valued dicts."""
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        if tuple(reader.fieldnames) != DATASET_COLUMNS:
            raise ValueError(
                f"unexpected CSV columns in {path}:\n"
                f"  got: {list(reader.fieldnames)}\n"
                f"  expected: {list(DATASET_COLUMNS)}"
            )
        return list(reader)


def write_manifest(path: Path, manifest: Mapping[str, Any]) -> None:
    """Write JSON manifest with sorted keys (no trailing path noise)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(dict(manifest), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def load_manifest(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))
