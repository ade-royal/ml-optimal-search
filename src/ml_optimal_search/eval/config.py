"""Frozen Phase 5 evaluation configuration (not retuned on test)."""

from __future__ import annotations

# Phase 4 validation-selected primary and secondary operating points.
# Do not change these using held-out test performance.
PRIMARY_MODEL = "random_forest"
PRIMARY_THRESHOLD = 0.70
SECONDARY_MODEL = "decision_tree"
SECONDARY_THRESHOLD = 0.70

FROZEN_SELECTORS: tuple[tuple[str, float], ...] = (
    (PRIMARY_MODEL, PRIMARY_THRESHOLD),
    (SECONDARY_MODEL, SECONDARY_THRESHOLD),
)

DEFAULT_BOOTSTRAP_SAMPLES = 1000
DEFAULT_BOOTSTRAP_SEED = 0
DEFAULT_TIMING_REPEATS = 1
