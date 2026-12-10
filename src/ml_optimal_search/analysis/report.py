"""Concise research findings document from verified artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ml_optimal_search.analysis.contribution import environment_contribution
from ml_optimal_search.analysis.io_utils import EvalArtifacts
from ml_optimal_search.analysis.rule_baseline import evaluate_maze_rule_baseline
from ml_optimal_search.analysis.verify import verify_summary_metrics


def _pct(x: float) -> str:
    return f"{100.0 * x:.1f}%"


def write_findings(
    artifacts: EvalArtifacts,
    *,
    output_path: Path,
    verification: dict[str, Any] | None = None,
) -> Path:
    """Write FINDINGS.md from artifacts. Distinguishes facts vs interpretation."""
    verification = verification or verify_summary_metrics(artifacts)
    contrib = environment_contribution(artifacts)
    rule = evaluate_maze_rule_baseline(artifacts)
    s = artifacts.summary
    n = len(artifacts.rows)
    n_maps = len({str(r["map_id"]) for r in artifacts.rows})

    lines: list[str] = []
    lines.append("# Research Findings (Phase 6)")
    lines.append("")
    lines.append(
        "This document summarizes the locked Phase 5 held-out evaluation and "
        "Phase 6 post-hoc analyses. It is **not** a complete research paper. "
        "Numerical values are recomputed from saved evaluation artifacts."
    )
    lines.append("")
    lines.append("## 1. Research question")
    lines.append("")
    lines.append(
        "Can inexpensive pre-search map features predict when Greedy Best-First "
        "Search (GBFS) finds a shortest path on a four-neighbor, unit-cost grid, "
        "so that a classifier can select between GBFS and A* to reduce node "
        "expansions while retaining a high *empirical* optimality rate?"
    )
    lines.append("")
    lines.append(
        "**Important:** A probabilistic selector does **not** guarantee "
        "optimality. All optimality rates below are empirical on the held-out maps."
    )
    lines.append("")
    lines.append("## 2. Experimental methodology")
    lines.append("")
    lines.append(
        "- Grid search: 4-neighbor, unit cost, Manhattan heuristic, deterministic "
        "NESW neighbor order and tie-breaking (Phases 1–2)."
    )
    lines.append(
        "- Dataset: 3,000 solvable start–goal instances across random obstacles, "
        "perfect mazes, and rooms/corridors; features and labels recorded with "
        "reproducibility metadata (Phase 3)."
    )
    lines.append(
        "- Split: 70/15/15 by **map identity** (not by start–goal pair) to limit "
        "leakage (Phase 4)."
    )
    lines.append(
        "- Models: Decision Tree and Random Forest on seven pre-search features; "
        "thresholds examined on validation only."
    )
    lines.append(
        "- Frozen primary configuration (Phase 5): **Random Forest, threshold 0.70**. "
        "Secondary comparison: **Decision Tree, threshold 0.70**."
    )
    lines.append(
        "- Held-out test evaluation completed in Phase 5; Phase 6 does **not** "
        "retrain, retune, regenerate data, or alter the test split."
    )
    lines.append("")
    lines.append("## 3. Main findings (held-out test)")
    lines.append("")
    lines.append(
        f"- Test-set size: **{n}** instances across **{n_maps}** maps "
        f"(summary recomputation all_match={verification['all_match']})."
    )
    astar = s["always_astar"]
    gbfs = s["always_gbfs"]
    rf = s["selector_random_forest_0.70"]
    dt = s["selector_decision_tree_0.70"]
    ora = s["oracle"]
    lines.append(
        f"- Always A*: optimality {_pct(float(astar['optimality_rate']))}, "
        f"mean expansions {float(astar['mean_expansions']):.1f}, "
        f"mean runtime {float(astar['mean_total_runtime']):.5f} s."
    )
    lines.append(
        f"- Always GBFS: optimality {_pct(float(gbfs['optimality_rate']))}, "
        f"mean expansions {float(gbfs['mean_expansions']):.1f}, "
        f"mean runtime {float(gbfs['mean_total_runtime']):.5f} s."
    )
    lines.append(
        f"- RF@0.70: optimality {_pct(float(rf['optimality_rate']))}, "
        f"mean expansions {float(rf['mean_expansions']):.1f}, "
        f"mean runtime {float(rf['mean_total_runtime']):.5f} s "
        f"(includes feature extraction + inference)."
    )
    lines.append(
        f"- DT@0.70: optimality {_pct(float(dt['optimality_rate']))}, "
        f"mean expansions {float(dt['mean_expansions']):.1f}, "
        f"mean runtime {float(dt['mean_total_runtime']):.5f} s."
    )
    lines.append(
        f"- Hindsight oracle (non-deployable): optimality "
        f"{_pct(float(ora['optimality_rate']))}, "
        f"mean expansions {float(ora['mean_expansions']):.1f}."
    )
    lines.append("")
    lines.append(
        "**Observation (fact):** Relative to always A*, both learned selectors "
        "reduce mean expansions on the held-out set while remaining below 100% "
        "optimality. End-to-end mean runtime for selectors is **higher** than "
        "always A* on this implementation and hardware."
    )
    lines.append("")
    lines.append("## 4. Interpretation by environment")
    lines.append("")
    rf_block = contrib["by_environment"]["random_forest"]["environments"]
    dt_block = contrib["by_environment"]["decision_tree"]["environments"]
    for env in sorted(rf_block.keys()):
        rf_stats = rf_block[env]
        dt_stats = dt_block[env]
        lines.append(
            f"- **{env}** (n={rf_stats['n']}): "
            f"A* mean expansions {rf_stats['astar_mean_expansions']:.1f}; "
            f"GBFS {rf_stats['gbfs_mean_expansions']:.1f}; "
            f"RF {rf_stats['selector_mean_expansions']:.1f} "
            f"(opt {_pct(rf_stats['selector_optimality_rate'])}); "
            f"DT {dt_stats['selector_mean_expansions']:.1f} "
            f"(opt {_pct(dt_stats['selector_optimality_rate'])}); "
            f"RF share of aggregate savings "
            f"{rf_stats['pct_of_total_aggregate_savings']:.1f}%."
        )
    lines.append("")
    lines.append(
        "**Perfect mazes (structural fact under this implementation):** "
        "A perfect maze has a unique simple path between any two free cells. "
        "Under the implemented unit-cost 4-neighbor search, GBFS therefore "
        "returns an optimal path whenever a path exists. High maze optimality "
        "is a **structural guarantee**, not evidence that the classifier "
        "discovered maze topology from the seven features alone."
    )
    lines.append("")
    lines.append(
        "**Random / rooms (experimental observation):** GBFS can be suboptimal. "
        "Most overall expansion savings attributable to the RF selector come from "
        "mazes; random-obstacle maps show little expansion savings; rooms show "
        "smaller savings. See environment contribution tables for percentages."
    )
    for note in contrib.get("notes", []):
        lines.append(f"- {note}")
    lines.append("")
    lines.append("## 5. Classification limitations")
    lines.append("")
    lines.append(
        "- Features are inexpensive pre-search aggregates; they omit explicit "
        "environment type and full topology."
    )
    lines.append(
        "- Labels are GBFS-cost == verified optimal cost; near-miss suboptimal "
        "paths are treated the same as large detours."
    )
    lines.append(
        "- Validation-tuned thresholds were frozen before test evaluation; "
        "test metrics must not be used to retune."
    )
    lines.append(
        "- Impurity-based feature importances describe split usefulness in the "
        "trained trees; they are **not** causal effects."
    )
    lines.append("")
    lines.append("## 6. Optimality–efficiency trade-offs")
    lines.append("")
    lines.append(
        "Always GBFS minimizes expansions among deployable baselines but pays "
        "with substantially lower optimality. Learned selectors occupy an "
        "intermediate region: high (but imperfect) optimality with mean "
        "expansion savings relative to always A*. The hindsight oracle upper-"
        "bounds expansion reduction under perfect GBFS-optimality knowledge "
        "and is labeled non-deployable."
    )
    lines.append("")
    lines.append("## 7. Runtime overhead")
    lines.append("")
    lines.append(
        f"On the recorded held-out run, always A* mean end-to-end runtime was "
        f"{float(astar['mean_total_runtime']):.5f} s versus "
        f"{float(rf['mean_total_runtime']):.5f} s for RF@0.70 and "
        f"{float(dt['mean_total_runtime']):.5f} s for DT@0.70. "
        "Selector times include feature extraction and model inference. "
        "**We do not claim wall-clock speedups** when measured end-to-end "
        "runtime is worse. Expansion counts remain the primary efficiency metric "
        "in this experiment. Runtime may vary across machines and loads."
    )
    lines.append("")
    lines.append("## 8. Generalization limitations")
    lines.append("")
    lines.append(
        "The held-out maps are unseen map identities drawn from the **same** "
        "generator families (random / maze / rooms). This supports within-"
        "distribution map generalization but does **not** establish strong "
        "cross-distribution generalization. Optional leave-one-map-type-out "
        "analyses, if present, are separate from the main test claim."
    )
    lines.append("")
    lines.append("## 9. Threats to validity")
    lines.append("")
    lines.append(
        "- Implementation choices (neighbor order, heap ties, expansion "
        "definition) affect absolute expansion counts."
    )
    lines.append(
        "- Rejection sampling of solvable instances may bias start–goal "
        "difficulty relative to unrestricted sampling."
    )
    lines.append(
        "- Grouped map splits reduce but do not eliminate relatedness among "
        "instances that share generator parameters."
    )
    lines.append("- Runtime measurements are noisy and machine-dependent.")
    lines.append(
        "- Literature comparisons are out of scope here; placeholders only "
        "[Citation needed]."
    )
    lines.append("")
    lines.append("## 10. Future research directions")
    lines.append("")
    lines.append(
        "- Stronger topology-aware features without leaking environment labels."
    )
    lines.append(
        "- Explicit cost-sensitive or constrained optimization of the "
        "optimality–expansion trade-off."
    )
    lines.append(
        "- Broader map distributions and leave-one-type-out protocols as "
        "primary analyses."
    )
    lines.append(
        "- Faster feature pipelines if wall-clock deployment is a goal."
    )
    lines.append("")
    lines.append("## Post-hoc exploratory domain-aware baseline")
    lines.append("")
    lines.append(
        "**Label:** Post-hoc exploratory domain-aware baseline "
        "(not a prespecified Phase 5 baseline; not used to change the primary model)."
    )
    lines.append("")
    lines.append(
        "Rule: if `environment_type == \"maze\"` then select GBFS else select A*. "
        "This uses environment metadata **excluded** from the seven ML features "
        "and is therefore **not** an equal-information comparison."
    )
    lines.append("")
    lines.append(
        f"On the held-out per-instance outcomes: optimality "
        f"{_pct(rule['optimality_rate'])}, mean expansions "
        f"{rule['mean_expansions']:.1f}, mean savings vs A* "
        f"{rule['mean_expansion_savings_vs_astar']:.1f}."
    )
    lines.append("")
    lines.append(
        "**Interpretation:** Comparable or better expansion behavior with "
        "perfect empirical optimality under this rule would suggest that much "
        "of the practical gain comes from knowing maze structure, which GBFS "
        "exploits for free under unique-path mazes. ML may still be relevant "
        "when environment type is unavailable or when non-maze maps need "
        "selective GBFS use; those claims require equal-information designs."
    )
    lines.append("")
    lines.append("## Verification note")
    lines.append("")
    if verification["all_match"]:
        lines.append(
            "Phase 6 recomputation of summary metrics from `test_results.csv` "
            "agrees with the Phase 5 published summary within tolerance."
        )
    else:
        lines.append(
            "**Discrepancies detected** between Phase 5 summary JSON and "
            "recomputed metrics. See `verification.json`. Original Phase 5 "
            "artifacts were preserved and not overwritten."
        )
        for d in verification.get("mismatches", []):
            lines.append(
                f"- {d['name']}.{d['field']}: expected {d['expected']}, "
                f"recomputed {d['recomputed']}"
            )
    lines.append("")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path
