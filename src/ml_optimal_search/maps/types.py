"""Shared map metadata and stable identifiers."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Mapping

from ml_optimal_search.grid import Grid

# Canonical software tag for map_id; bump only when generator semantics change.
GENERATOR_VERSION = "phase2-v1"


def obstacle_density(grid: Grid) -> float:
    """Fraction of cells that are blocked: ``len(blocked) / (width * height)``."""
    total = grid.width * grid.height
    if total == 0:
        raise ValueError("cannot compute density for an empty grid")
    return len(grid.blocked) / total


def _canonical_params(params: Mapping[str, Any]) -> str:
    """Serialize parameters with sorted keys for stable hashing."""
    return json.dumps(params, sort_keys=True, separators=(",", ":"), default=str)


def compute_map_id(
    map_type: str,
    *,
    width: int,
    height: int,
    seed: int,
    parameters: Mapping[str, Any],
    generator_version: str = GENERATOR_VERSION,
) -> str:
    """Return a stable, deterministic map identifier (not Python ``hash()``).

    Format: ``{map_type}-w{width}h{height}-s{seed}-{digest12}`` where ``digest12``
    is the first 12 hex characters of SHA-256 over a canonical JSON payload.
    """
    payload = {
        "generator_version": generator_version,
        "map_type": map_type,
        "width": width,
        "height": height,
        "seed": seed,
        "parameters": dict(parameters),
    }
    digest = hashlib.sha256(_canonical_params(payload).encode("utf-8")).hexdigest()
    return f"{map_type}-w{width}h{height}-s{seed}-{digest[:12]}"


def derive_seed(label: str, base_seed: int) -> int:
    """Derive an independent 63-bit seed from ``base_seed`` and a string label.

    Used so map layout and start/goal sampling can share one user-facing seed
    while still drawing from separate RNG streams.
    """
    material = f"{GENERATOR_VERSION}:{label}:{base_seed}".encode("utf-8")
    digest = hashlib.sha256(material).digest()
    return int.from_bytes(digest[:8], "big") & (2**63 - 1)


@dataclass(frozen=True)
class GeneratedMap:
    """A generated layout with reproducibility metadata (no start/goal)."""

    map_id: str
    map_type: str
    grid: Grid
    seed: int
    parameters: Mapping[str, Any]
    actual_obstacle_density: float
    requested_width: int
    requested_height: int
    generator_version: str = GENERATOR_VERSION

    def to_manifest_dict(self) -> dict[str, Any]:
        """JSON-serializable manifest fields for this map (no timestamps)."""
        return {
            "map_id": self.map_id,
            "map_type": self.map_type,
            "generator_version": self.generator_version,
            "seed": self.seed,
            "requested_width": self.requested_width,
            "requested_height": self.requested_height,
            "width": self.grid.width,
            "height": self.grid.height,
            "actual_obstacle_density": self.actual_obstacle_density,
            "blocked_count": len(self.grid.blocked),
            "parameters": dict(self.parameters),
        }
