"""Publication-oriented figures from saved experiment artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ml_optimal_search.analysis.io_utils import EvalArtifacts, mean
from ml_optimal_search.features import FEATURE_NAMES
from ml_optimal_search.ml.serialize import load_estimator


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    # Vector companion
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _grayscale_bars(ax: plt.Axes, labels: list[str], values: list[float], ylabel: str, title: str) -> None:
    x = np.arange(len(labels))
    shades = np.linspace(0.2, 0.75, len(labels))[::-1]
    colors = [(s, s, s) for s in shades]
    ax.bar(x, values, color=colors, edgecolor="black", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def generate_figures(
    artifacts: EvalArtifacts,
    *,
    output_dir: Path,
    models_dir: Path | None = None,
) -> dict[str, Path]:
    """Create figures from held-out (and model) artifacts. No invented data."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    rows = artifacts.rows

    # 1. GBFS optimality by environment (test)
    envs = sorted({str(r["environment_type"]) for r in rows})
    opt_rates = []
    for env in envs:
        env_rows = [r for r in rows if r["environment_type"] == env]
        opt_rates.append(mean([float(r["greedy_optimal"]) for r in env_rows]))
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    _grayscale_bars(
        ax,
        envs,
        [100 * v for v in opt_rates],
        "GBFS optimal rate (%)",
        "Figure 1. Held-out GBFS optimality rate by environment",
    )
    path = output_dir / "fig1_gbfs_optimality_by_env.png"
    _save(fig, path)
    written["fig1"] = path

    # 2. Mean expansions by algorithm
    labels = ["Always A*", "Always GBFS", "RF@0.70", "DT@0.70", "Oracle"]
    keys = [
        "always_astar",
        "always_gbfs",
        "selector_random_forest_0.70",
        "selector_decision_tree_0.70",
        "oracle",
    ]
    values = [float(artifacts.summary[k]["mean_expansions"]) for k in keys]
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    _grayscale_bars(
        ax,
        labels,
        values,
        "Mean node expansions",
        "Figure 2. Held-out mean node expansions by approach",
    )
    path = output_dir / "fig2_mean_expansions.png"
    _save(fig, path)
    written["fig2"] = path

    # 3. Selector optimality vs expansion savings (scatter of approaches)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for label, key, marker in (
        ("Always A*", "always_astar", "o"),
        ("Always GBFS", "always_gbfs", "s"),
        ("RF@0.70", "selector_random_forest_0.70", "^"),
        ("DT@0.70", "selector_decision_tree_0.70", "D"),
        ("Oracle", "oracle", "x"),
    ):
        m = artifacts.summary[key]
        ax.scatter(
            100 * float(m["optimality_rate"]),
            float(m["mean_expansion_savings_vs_astar"]),
            label=label,
            marker=marker,
            s=70,
            c="black",
        )
    ax.set_xlabel("Path optimality rate (%)")
    ax.set_ylabel("Mean expansion savings vs always A*")
    ax.set_title("Figure 3. Held-out optimality vs expansion savings")
    ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.7)
    ax.legend(frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    path = output_dir / "fig3_optimality_vs_savings.png"
    _save(fig, path)
    written["fig3"] = path

    # 4. Per-environment expansion savings for RF
    rf_savings = []
    for env in envs:
        env_rows = [r for r in rows if r["environment_type"] == env]
        rf_savings.append(
            mean([float(r["astar_expansions"] - r["random_forest_expansions"]) for r in env_rows])
        )
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    _grayscale_bars(
        ax,
        envs,
        rf_savings,
        "Mean expansion savings vs A*",
        "Figure 4. Held-out RF@0.70 expansion savings by environment",
    )
    path = output_dir / "fig4_rf_savings_by_env.png"
    _save(fig, path)
    written["fig4"] = path

    # 5. End-to-end runtime comparison (exclude oracle)
    rt_labels = ["Always A*", "Always GBFS", "RF@0.70", "DT@0.70"]
    rt_keys = [
        "always_astar",
        "always_gbfs",
        "selector_random_forest_0.70",
        "selector_decision_tree_0.70",
    ]
    rt_values = [1000 * float(artifacts.summary[k]["mean_total_runtime"]) for k in rt_keys]
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    _grayscale_bars(
        ax,
        rt_labels,
        rt_values,
        "Mean end-to-end runtime (ms)",
        "Figure 5. Held-out mean end-to-end runtime (selectors include features+inference)",
    )
    path = output_dir / "fig5_runtime.png"
    _save(fig, path)
    written["fig5"] = path

    # 6. Feature importance (impurity-based; not causal)
    if models_dir is not None:
        models_dir = Path(models_dir)
        importances = {}
        for name in ("decision_tree", "random_forest"):
            model_path = models_dir / name
            if not (model_path / "model.joblib").is_file():
                continue
            try:
                est = load_estimator(model_path)
            except (OSError, FileNotFoundError, ValueError):
                continue
            if not hasattr(est, "feature_importances_"):
                continue
            importances[name] = list(map(float, est.feature_importances_))
        if importances:
            fig, axes = plt.subplots(1, len(importances), figsize=(10, 4.2), sharey=True)
            if len(importances) == 1:
                axes = [axes]
            for ax, (name, vals) in zip(axes, importances.items()):
                y = np.arange(len(FEATURE_NAMES))
                ax.barh(y, vals, color="0.5", edgecolor="black", linewidth=0.5)
                ax.set_yticks(y)
                ax.set_yticklabels(FEATURE_NAMES)
                ax.set_xlabel("Impurity-based importance")
                ax.set_title(name.replace("_", " "))
                ax.grid(axis="x", linestyle=":", linewidth=0.5, alpha=0.7)
            fig.suptitle(
                "Figure 6. Feature importance (impurity-based; not causal)\n"
                "Models trained on Phase 4 training split",
                fontsize=11,
            )
            fig.tight_layout()
            path = output_dir / "fig6_feature_importance.png"
            _save(fig, path)
            written["fig6"] = path

    return written
