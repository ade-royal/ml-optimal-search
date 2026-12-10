"""Grouped train/validation/test splitting by map_id."""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ml_optimal_search.maps.types import derive_seed
from ml_optimal_search.ml.data import LABEL_COLUMN, LabeledDataset


class SplitError(ValueError):
    """Raised when a valid grouped split cannot be constructed."""


@dataclass(frozen=True)
class DataSplit:
    """Index partitions with no shared map_id across folds."""

    train_indices: tuple[int, ...]
    val_indices: tuple[int, ...]
    test_indices: tuple[int, ...]
    train_maps: tuple[str, ...]
    val_maps: tuple[str, ...]
    test_maps: tuple[str, ...]
    split_seed: int
    manifest: dict[str, Any]

    def assert_no_leakage(self) -> None:
        train, val, test = set(self.train_maps), set(self.val_maps), set(self.test_maps)
        if train & val or train & test or val & test:
            raise SplitError("map leakage detected across partitions")


def _class_dist(rows: list[dict[str, Any]], indices: list[int]) -> dict[str, int]:
    counts = Counter(int(rows[i][LABEL_COLUMN]) for i in indices)
    return {"neg_0": int(counts.get(0, 0)), "pos_1": int(counts.get(1, 0))}


def _env_dist(rows: list[dict[str, Any]], indices: list[int]) -> dict[str, int]:
    return dict(Counter(str(rows[i]["environment_type"]) for i in indices))


def _assign_maps_by_instance_quota(
    map_items: list[tuple[str, int]],
    *,
    train_frac: float,
    val_frac: float,
) -> tuple[list[str], list[str], list[str]]:
    """Assign shuffled maps using cumulative instance cuts (~70/15/15)."""
    total = sum(count for _, count in map_items)
    if total == 0 or not map_items:
        return [], [], []

    train_cut = total * train_frac
    val_cut = total * (train_frac + val_frac)

    train_maps: list[str] = []
    val_maps: list[str] = []
    test_maps: list[str] = []
    cumulative = 0

    for map_id, count in map_items:
        if cumulative < train_cut:
            train_maps.append(map_id)
        elif cumulative < val_cut:
            val_maps.append(map_id)
        else:
            test_maps.append(map_id)
        cumulative += count

    def _steal(donor: list[str], recipient: list[str]) -> None:
        if donor and not recipient:
            recipient.append(donor.pop())

    # Ensure non-empty partitions when enough maps exist.
    if len(map_items) >= 3:
        _steal(train_maps, val_maps)
        _steal(train_maps, test_maps)
        if not val_maps:
            _steal(test_maps, val_maps)
        if not test_maps:
            _steal(val_maps, test_maps)
    elif len(map_items) == 2:
        # Prefer train + val; leave test empty only if unavoidable.
        if not train_maps and val_maps:
            train_maps.append(val_maps.pop(0))
        if not train_maps and test_maps:
            train_maps.append(test_maps.pop(0))
        if not val_maps and test_maps:
            val_maps.append(test_maps.pop(0))
        if not val_maps and len(train_maps) > 1:
            val_maps.append(train_maps.pop())
    elif len(map_items) == 1:
        # Degenerate: put the only map in train.
        if not train_maps:
            train_maps = [map_items[0][0]]
            val_maps, test_maps = [], []

    return train_maps, val_maps, test_maps



def make_grouped_split(
    dataset: LabeledDataset,
    *,
    split_seed: int = 0,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
) -> DataSplit:
    """Split instances by map_id with per-environment balancing.

    Within each ``environment_type``, maps are shuffled with a derived seed and
    assigned greedily to approximate the requested instance fractions. Exact
    70/15/15 is not always possible because maps have unequal instance counts;
    actual sizes are recorded in the split manifest.
    """
    if abs(train_frac + val_frac + test_frac - 1.0) > 1e-9:
        raise SplitError("train_frac + val_frac + test_frac must equal 1")

    rows = dataset.rows
    maps_by_env: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for idx, row in enumerate(rows):
        maps_by_env[str(row["environment_type"])][str(row["map_id"])].append(idx)

    train_maps: list[str] = []
    val_maps: list[str] = []
    test_maps: list[str] = []
    train_indices: list[int] = []
    val_indices: list[int] = []
    test_indices: list[int] = []
    per_env_detail: dict[str, Any] = {}

    for env in sorted(maps_by_env.keys()):
        env_maps = maps_by_env[env]
        map_items = [(mid, len(indices)) for mid, indices in env_maps.items()]
        rng = random.Random(derive_seed(f"split:{env}", split_seed))
        rng.shuffle(map_items)

        env_train, env_val, env_test = _assign_maps_by_instance_quota(
            map_items, train_frac=train_frac, val_frac=val_frac
        )
        # Any leftover maps (should be none) go to test.
        assigned = set(env_train) | set(env_val) | set(env_test)
        for mid, _ in map_items:
            if mid not in assigned:
                env_test.append(mid)

        def _extend(maps: list[str], sink_maps: list[str], sink_idx: list[int]) -> int:
            n = 0
            for mid in maps:
                sink_maps.append(mid)
                idxs = env_maps[mid]
                sink_idx.extend(idxs)
                n += len(idxs)
            return n

        n_train = _extend(env_train, train_maps, train_indices)
        n_val = _extend(env_val, val_maps, val_indices)
        n_test = _extend(env_test, test_maps, test_indices)
        per_env_detail[env] = {
            "maps_train": list(env_train),
            "maps_val": list(env_val),
            "maps_test": list(env_test),
            "instances_train": n_train,
            "instances_val": n_val,
            "instances_test": n_test,
        }

    # Stable index order within each split.
    train_indices.sort()
    val_indices.sort()
    test_indices.sort()

    split = DataSplit(
        train_indices=tuple(train_indices),
        val_indices=tuple(val_indices),
        test_indices=tuple(test_indices),
        train_maps=tuple(sorted(set(train_maps))),
        val_maps=tuple(sorted(set(val_maps))),
        test_maps=tuple(sorted(set(test_maps))),
        split_seed=split_seed,
        manifest={},
    )
    split.assert_no_leakage()

    all_assigned = len(train_indices) + len(val_indices) + len(test_indices)
    if all_assigned != len(rows):
        raise SplitError(f"split lost instances: {all_assigned} != {len(rows)}")

    manifest = {
        "split_seed": split_seed,
        "fractions_requested": {
            "train": train_frac,
            "validation": val_frac,
            "test": test_frac,
        },
        "method": (
            "Per-environment shuffle of map_ids with derive_seed; greedy assignment "
            "to approximate instance quotas; no map appears in multiple partitions."
        ),
        "maps": {
            "train": list(split.train_maps),
            "validation": list(split.val_maps),
            "test": list(split.test_maps),
        },
        "instance_counts": {
            "train": len(split.train_indices),
            "validation": len(split.val_indices),
            "test": len(split.test_indices),
            "total": len(rows),
        },
        "map_counts": {
            "train": len(split.train_maps),
            "validation": len(split.val_maps),
            "test": len(split.test_maps),
        },
        "environment_counts": {
            "train": _env_dist(rows, list(split.train_indices)),
            "validation": _env_dist(rows, list(split.val_indices)),
            "test": _env_dist(rows, list(split.test_indices)),
        },
        "class_distributions": {
            "train": _class_dist(rows, list(split.train_indices)),
            "validation": _class_dist(rows, list(split.val_indices)),
            "test": _class_dist(rows, list(split.test_indices)),
            # Intentionally omit using test labels for model selection; counts only.
        },
        "per_environment": per_env_detail,
        "feature_names": list(dataset.feature_names),
        "dataset_sha256": dataset.dataset_sha256,
    }
    # Rebuild with manifest filled (frozen dataclass).
    return DataSplit(
        train_indices=split.train_indices,
        val_indices=split.val_indices,
        test_indices=split.test_indices,
        train_maps=split.train_maps,
        val_maps=split.val_maps,
        test_maps=split.test_maps,
        split_seed=split_seed,
        manifest=manifest,
    )


def write_split_manifest(path: Path, split: DataSplit) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split.manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
