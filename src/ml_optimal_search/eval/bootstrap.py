"""Map-level bootstrap uncertainty estimates."""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np


@dataclass(frozen=True)
class BootstrapCI:
    estimate: float
    low: float
    high: float
    n_bootstrap: int
    level: float
    unit: str = "map"

    def to_dict(self) -> dict[str, Any]:
        return {
            "estimate": self.estimate,
            "ci_low": self.low,
            "ci_high": self.high,
            "n_bootstrap": self.n_bootstrap,
            "level": self.level,
            "resampling_unit": self.unit,
            "note": (
                "Descriptive uncertainty from map-level bootstrap; "
                "not a formal guarantee."
            ),
        }


def map_level_bootstrap(
    map_ids: Sequence[str],
    values: Sequence[float],
    *,
    statistic: Callable[[np.ndarray], float] = lambda x: float(np.mean(x)),
    n_bootstrap: int = 1000,
    seed: int = 0,
    level: float = 0.95,
) -> BootstrapCI:
    """Bootstrap by resampling map IDs, aggregating member instance values.

    Instances that share a map are kept together, avoiding independence assumptions
    across start-goal pairs on the same map.
    """
    if len(map_ids) != len(values):
        raise ValueError("map_ids and values must have the same length")
    if not map_ids:
        raise ValueError("empty input")

    by_map: dict[str, list[float]] = defaultdict(list)
    for mid, val in zip(map_ids, values):
        by_map[str(mid)].append(float(val))
    unique_maps = sorted(by_map.keys())
    point = statistic(np.asarray(values, dtype=np.float64))

    rng = random.Random(seed)
    samples: list[float] = []
    for _ in range(n_bootstrap):
        drawn = [unique_maps[rng.randrange(len(unique_maps))] for _ in unique_maps]
        pooled: list[float] = []
        for mid in drawn:
            pooled.extend(by_map[mid])
        samples.append(statistic(np.asarray(pooled, dtype=np.float64)))

    alpha = (1.0 - level) / 2.0
    low = float(np.quantile(samples, alpha))
    high = float(np.quantile(samples, 1.0 - alpha))
    return BootstrapCI(
        estimate=point,
        low=low,
        high=high,
        n_bootstrap=n_bootstrap,
        level=level,
    )
