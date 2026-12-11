"""Post-hoc diagnostic: oracle headroom vs RF opportunity capture.

This analysis is exploratory. It does not retrain models, retune thresholds,
regenerate datasets, or modify frozen Phase 5 evaluation artifacts.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from ml_optimal_search.analysis.io_utils import EvalArtifacts, mean
from ml_optimal_search.maps.types import compute_map_id

MAP_ID_RE = re.compile(r"^(?P<type>[^-]+)-w(?P<w>\d+)h(?P<h>\d+)-s(?P<seed>\d+)-(?P<dig>[0-9a-f]+)$")
RANDOM_DENSITIES = (0.1, 0.2, 0.3)


def _f(row: Mapping[str, Any], key: str) -> float:
    return float(row[key])


def _i(row: Mapping[str, Any], key: str) -> int:
    return int(float(row[key]))


def is_oracle_beneficial(row: Mapping[str, Any]) -> bool:
    """True iff GBFS is optimal and expands strictly fewer nodes than A*.

    Matches the hindsight oracle GBFS-selection condition.
    """
    return int(row["greedy_optimal"]) == 1 and _i(row, "greedy_expansions") < _i(row, "astar_expansions")


def oracle_expansions_from_row(row: Mapping[str, Any]) -> int:
    """Prefer recorded oracle_expansions; recompute if needed for consistency checks."""
    if "oracle_expansions" in row and row["oracle_expansions"] not in (None, ""):
        return _i(row, "oracle_expansions")
    if is_oracle_beneficial(row):
        return _i(row, "greedy_expansions")
    return _i(row, "astar_expansions")


def savings_percentage(baseline: float, selected: float) -> float | None:
    """Percent reduction relative to baseline expansions; None if baseline <= 0."""
    if baseline <= 0:
        return None
    return 100.0 * (baseline - selected) / baseline


def opportunity_capture(rf_savings: float, oracle_savings: float) -> float | None:
    """RF savings / oracle savings × 100 when oracle savings > 0.

    May fall outside [0, 100] because the learned selector is not constrained to
    optimality (unlike the hindsight oracle).
    """
    if oracle_savings <= 0:
        return None
    return 100.0 * rf_savings / oracle_savings


def environment_oracle_headroom(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Task 1 metrics for one environment (or any row subset)."""
    n = len(rows)
    if n == 0:
        return {
            "n_instances": 0,
            "mean_astar_expansions": float("nan"),
            "mean_gbfs_expansions": float("nan"),
            "mean_oracle_expansions": float("nan"),
            "oracle_mean_savings_vs_astar": float("nan"),
            "oracle_savings_pct_vs_astar": None,
            "n_oracle_beneficial": 0,
            "pct_oracle_beneficial": float("nan"),
        }
    astar = [_f(r, "astar_expansions") for r in rows]
    gbfs = [_f(r, "greedy_expansions") for r in rows]
    oracle = [float(oracle_expansions_from_row(r)) for r in rows]
    mean_astar = mean(astar)
    mean_oracle = mean(oracle)
    beneficial = [r for r in rows if is_oracle_beneficial(r)]
    return {
        "n_instances": n,
        "mean_astar_expansions": mean_astar,
        "mean_gbfs_expansions": mean(gbfs),
        "mean_oracle_expansions": mean_oracle,
        "oracle_mean_savings_vs_astar": mean_astar - mean_oracle,
        "oracle_savings_pct_vs_astar": savings_percentage(mean_astar, mean_oracle),
        "n_oracle_beneficial": len(beneficial),
        "pct_oracle_beneficial": 100.0 * len(beneficial) / n,
    }


def environment_ml_capture(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Task 2: RF expansions/savings and opportunity capture vs oracle."""
    head = environment_oracle_headroom(rows)
    if not rows:
        return {
            **head,
            "mean_rf_expansions": float("nan"),
            "rf_mean_savings_vs_astar": float("nan"),
            "rf_savings_pct_vs_astar": None,
            "opportunity_capture_pct": None,
            "opportunity_capture_note": (
                "Opportunity capture is undefined when oracle savings are not positive. "
                "When defined, the ratio may fall outside [0, 100]% because the RF selector "
                "can choose suboptimal GBFS paths and is not bound by the oracle optimality constraint."
            ),
        }
    rf = [_f(r, "random_forest_expansions") for r in rows]
    mean_rf = mean(rf)
    mean_astar = head["mean_astar_expansions"]
    rf_savings = mean_astar - mean_rf
    oracle_savings = head["oracle_mean_savings_vs_astar"]
    return {
        **head,
        "mean_rf_expansions": mean_rf,
        "rf_mean_savings_vs_astar": rf_savings,
        "rf_savings_pct_vs_astar": savings_percentage(mean_astar, mean_rf),
        "opportunity_capture_pct": opportunity_capture(rf_savings, oracle_savings),
        "opportunity_capture_note": (
            "Opportunity capture = RF savings / oracle savings × 100 when oracle savings > 0. "
            "Values may exceed 100% or be negative because the learned selector can select "
            "suboptimal paths and is not subject to the oracle's optimality constraint."
        ),
    }


def missed_and_false_gbfs(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Task 3: missed oracle-beneficial cases and suboptimal GBFS selections."""
    beneficial = [r for r in rows if is_oracle_beneficial(r)]
    missed = [
        r
        for r in beneficial
        if str(r["random_forest_selected"]).lower() == "astar"
    ]
    false_gbfs = [
        r
        for r in rows
        if str(r["random_forest_selected"]).lower() == "gbfs" and int(r["greedy_optimal"]) != 1
    ]
    missed_savings = [
        _f(r, "astar_expansions") - _f(r, "greedy_expansions") for r in missed
    ]
    n_ben = len(beneficial)
    return {
        "n_oracle_beneficial": n_ben,
        "n_missed_opportunities": len(missed),
        "pct_of_oracle_beneficial_missed": (
            100.0 * len(missed) / n_ben if n_ben else None
        ),
        "total_expansions_missed": sum(missed_savings) if missed_savings else 0.0,
        "mean_expansions_missed_per_miss": mean(missed_savings) if missed_savings else 0.0,
        "n_suboptimal_gbfs_selections": len(false_gbfs),
        "pct_instances_suboptimal_gbfs": (
            100.0 * len(false_gbfs) / len(rows) if rows else None
        ),
    }


def recover_configured_density(map_id: str) -> float | None:
    """Recover Bernoulli density used to generate a random map from its map_id."""
    m = MAP_ID_RE.match(map_id)
    if m is None or m.group("type") != "random":
        return None
    w, h, seed = int(m.group("w")), int(m.group("h")), int(m.group("seed"))
    for dens in RANDOM_DENSITIES:
        candidate = compute_map_id(
            "random",
            width=w,
            height=h,
            seed=seed,
            parameters={"density": dens, "process": "independent_bernoulli"},
        )
        if candidate == map_id:
            return dens
    return None


def load_dataset_index(dataset_csv: Path) -> dict[str, dict[str, str]]:
    with Path(dataset_csv).open("r", encoding="utf-8", newline="") as f:
        return {row["instance_id"]: row for row in csv.DictReader(f)}


def enrich_random_rows(
    rows: Sequence[Mapping[str, Any]],
    dataset_index: Mapping[str, Mapping[str, str]],
) -> list[dict[str, Any]]:
    """Attach grid size and configured density for random-obstacle instances."""
    out: list[dict[str, Any]] = []
    for row in rows:
        if str(row["environment_type"]) != "random":
            continue
        enriched = dict(row)
        meta = dataset_index.get(str(row["instance_id"]))
        if meta is None:
            raise KeyError(f"instance_id not in dataset: {row['instance_id']}")
        enriched["grid_width"] = int(meta["grid_width"])
        enriched["grid_height"] = int(meta["grid_height"])
        enriched["requested_width"] = int(meta["requested_width"])
        enriched["requested_height"] = int(meta["requested_height"])
        dens = recover_configured_density(str(meta["map_id"]))
        if dens is None:
            raise ValueError(f"could not recover density for map_id={meta['map_id']}")
        enriched["configured_density"] = dens
        enriched["map_id_dataset"] = meta["map_id"]
        out.append(enriched)
    return out


def random_breakdown(enriched_random: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Task 4: random maps broken down by grid size and density."""
    groups: dict[tuple[Any, ...], list[Mapping[str, Any]]] = {}
    for row in enriched_random:
        key = (
            "all",
            int(row["grid_width"]),
            int(row["grid_height"]),
            float(row["configured_density"]),
        )
        # also accumulate overall and single-factor slices below
        groups.setdefault(("overall", None, None, None), []).append(row)
        groups.setdefault(
            ("by_size", int(row["grid_width"]), int(row["grid_height"]), None),
            [],
        ).append(row)
        groups.setdefault(
            ("by_density", None, None, float(row["configured_density"])),
            [],
        ).append(row)
        groups.setdefault(
            (
                "by_size_density",
                int(row["grid_width"]),
                int(row["grid_height"]),
                float(row["configured_density"]),
            ),
            [],
        ).append(row)

    results: list[dict[str, Any]] = []
    for (slice_kind, w, h, dens), group in sorted(
        groups.items(),
        key=lambda kv: (
            {"overall": 0, "by_size": 1, "by_density": 2, "by_size_density": 3}[kv[0][0]],
            kv[0][1] or 0,
            kv[0][2] or 0,
            kv[0][3] or 0,
        ),
    ):
        capture = environment_ml_capture(group)
        miss = missed_and_false_gbfs(group)
        gbfs_sel = [
            r for r in group if str(r["random_forest_selected"]).lower() == "gbfs"
        ]
        true_gbfs = [r for r in gbfs_sel if int(r["greedy_optimal"]) == 1]
        results.append({
            "slice": slice_kind,
            "grid_width": w if w is not None else "",
            "grid_height": h if h is not None else "",
            "configured_density": dens if dens is not None else "",
            "n_instances": capture["n_instances"],
            "gbfs_optimality_rate": mean([float(int(r["greedy_optimal"])) for r in group]),
            "n_oracle_beneficial": capture["n_oracle_beneficial"],
            "pct_oracle_beneficial": capture["pct_oracle_beneficial"],
            "oracle_mean_savings_vs_astar": capture["oracle_mean_savings_vs_astar"],
            "oracle_savings_pct_vs_astar": capture["oracle_savings_pct_vs_astar"],
            "rf_mean_savings_vs_astar": capture["rf_mean_savings_vs_astar"],
            "rf_savings_pct_vs_astar": capture["rf_savings_pct_vs_astar"],
            "opportunity_capture_pct": capture["opportunity_capture_pct"],
            "rf_gbfs_selection_rate": mean(
                [1.0 if str(r["random_forest_selected"]).lower() == "gbfs" else 0.0 for r in group]
            ),
            "rf_precision_when_selecting_gbfs": (
                len(true_gbfs) / len(gbfs_sel) if gbfs_sel else None
            ),
            "n_missed_opportunities": miss["n_missed_opportunities"],
            "pct_of_oracle_beneficial_missed": miss["pct_of_oracle_beneficial_missed"],
            "total_expansions_missed": miss["total_expansions_missed"],
            "n_suboptimal_gbfs_selections": miss["n_suboptimal_gbfs_selections"],
            "mean_astar_expansions": capture["mean_astar_expansions"],
            "mean_gbfs_expansions": capture["mean_gbfs_expansions"],
            "mean_oracle_expansions": capture["mean_oracle_expansions"],
            "mean_rf_expansions": capture["mean_rf_expansions"],
        })
    return results


def diagnose_by_environment(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    envs = sorted({str(r["environment_type"]) for r in rows})
    out: list[dict[str, Any]] = []
    for env in envs:
        env_rows = [r for r in rows if str(r["environment_type"]) == env]
        capture = environment_ml_capture(env_rows)
        miss = missed_and_false_gbfs(env_rows)
        out.append({
            "environment_type": env,
            **{k: capture[k] for k in capture if k != "opportunity_capture_note"},
            **miss,
            "opportunity_capture_note": capture["opportunity_capture_note"],
        })
    return out


def crosscheck_phase5(
    artifacts: EvalArtifacts,
    env_rows: Sequence[Mapping[str, Any]],
    *,
    atol: float = 1e-9,
) -> dict[str, Any]:
    """Confirm diagnostic aggregates agree with Phase 5 summary metrics."""
    checks: list[dict[str, Any]] = []

    def _check(name: str, expected: float, got: float) -> None:
        diff = abs(float(expected) - float(got))
        checks.append({
            "name": name,
            "expected": float(expected),
            "got": float(got),
            "abs_diff": diff,
            "ok": diff <= atol,
        })

    all_capture = environment_ml_capture(list(artifacts.rows))
    s = artifacts.summary
    _check("overall_mean_astar", s["always_astar"]["mean_expansions"], all_capture["mean_astar_expansions"])
    _check("overall_mean_gbfs", s["always_gbfs"]["mean_expansions"], all_capture["mean_gbfs_expansions"])
    _check("overall_mean_oracle", s["oracle"]["mean_expansions"], all_capture["mean_oracle_expansions"])
    _check(
        "overall_mean_rf",
        s["selector_random_forest_0.70"]["mean_expansions"],
        all_capture["mean_rf_expansions"],
    )
    _check(
        "overall_oracle_savings",
        s["oracle"]["mean_expansion_savings_vs_astar"],
        all_capture["oracle_mean_savings_vs_astar"],
    )
    _check(
        "overall_rf_savings",
        s["selector_random_forest_0.70"]["mean_expansion_savings_vs_astar"],
        all_capture["rf_mean_savings_vs_astar"],
    )

    # Per-environment RF means from Phase 5 environment_metrics if present
    for em in artifacts.environment_metrics:
        if em.get("approach") != "selector_random_forest_0.70":
            continue
        env = em["environment_type"]
        match = next(r for r in env_rows if r["environment_type"] == env)
        _check(
            f"{env}_rf_mean_expansions",
            float(em["mean_expansions"]),
            float(match["mean_rf_expansions"]),
        )
        _check(
            f"{env}_rf_savings",
            float(em["mean_expansion_savings_vs_astar"]),
            float(match["rf_mean_savings_vs_astar"]),
        )

    return {
        "n_checks": len(checks),
        "n_mismatches": sum(1 for c in checks if not c["ok"]),
        "all_match": all(c["ok"] for c in checks),
        "checks": checks,
    }


def run_diagnostic(
    artifacts: EvalArtifacts,
    *,
    dataset_csv: Path | None,
    output_dir: Path,
) -> dict[str, Any]:
    """Compute diagnostics and write report/CSV artifacts under output_dir."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    env_table = diagnose_by_environment(artifacts.rows)
    miss_overall = missed_and_false_gbfs(artifacts.rows)
    overall_capture = environment_ml_capture(artifacts.rows)

    random_table: list[dict[str, Any]] = []
    if dataset_csv is not None and Path(dataset_csv).is_file():
        index = load_dataset_index(Path(dataset_csv))
        enriched = enrich_random_rows(artifacts.rows, index)
        random_table = random_breakdown(enriched)

    cross = crosscheck_phase5(artifacts, env_table)

    _write_csv(
        output_dir / "environment_oracle_ml.csv",
        env_table,
        [
            "environment_type",
            "n_instances",
            "mean_astar_expansions",
            "mean_gbfs_expansions",
            "mean_oracle_expansions",
            "oracle_mean_savings_vs_astar",
            "oracle_savings_pct_vs_astar",
            "n_oracle_beneficial",
            "pct_oracle_beneficial",
            "mean_rf_expansions",
            "rf_mean_savings_vs_astar",
            "rf_savings_pct_vs_astar",
            "opportunity_capture_pct",
            "n_missed_opportunities",
            "pct_of_oracle_beneficial_missed",
            "total_expansions_missed",
            "n_suboptimal_gbfs_selections",
        ],
    )
    _write_csv(
        output_dir / "random_obstacle_breakdown.csv",
        random_table,
        [
            "slice",
            "grid_width",
            "grid_height",
            "configured_density",
            "n_instances",
            "gbfs_optimality_rate",
            "n_oracle_beneficial",
            "pct_oracle_beneficial",
            "oracle_mean_savings_vs_astar",
            "oracle_savings_pct_vs_astar",
            "rf_mean_savings_vs_astar",
            "rf_savings_pct_vs_astar",
            "opportunity_capture_pct",
            "rf_gbfs_selection_rate",
            "rf_precision_when_selecting_gbfs",
            "n_missed_opportunities",
            "pct_of_oracle_beneficial_missed",
            "total_expansions_missed",
            "n_suboptimal_gbfs_selections",
            "mean_astar_expansions",
            "mean_gbfs_expansions",
            "mean_oracle_expansions",
            "mean_rf_expansions",
        ],
    )
    (output_dir / "missed_opportunities.json").write_text(
        json.dumps(
            {
                "overall": miss_overall,
                "by_environment": {
                    row["environment_type"]: {
                        k: row[k]
                        for k in (
                            "n_oracle_beneficial",
                            "n_missed_opportunities",
                            "pct_of_oracle_beneficial_missed",
                            "total_expansions_missed",
                            "n_suboptimal_gbfs_selections",
                        )
                    }
                    for row in env_table
                },
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    (output_dir / "crosscheck_phase5.json").write_text(
        json.dumps(cross, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    findings = paper_relevant_findings(env_table, miss_overall, random_table, overall_capture)
    (output_dir / "paper_relevant_findings.md").write_text(
        findings + "\n", encoding="utf-8"
    )
    report = write_diagnostic_report(
        env_table=env_table,
        miss_overall=miss_overall,
        random_table=random_table,
        overall_capture=overall_capture,
        cross=cross,
        output_path=output_dir / "DIAGNOSTIC_REPORT.md",
    )

    manifest = {
        "label": "Post-hoc diagnostic: oracle headroom and RF opportunity capture",
        "frozen_primary": {"model": "random_forest", "threshold": 0.70},
        "eval_dir": str(artifacts.eval_dir),
        "dataset_csv": str(dataset_csv) if dataset_csv else None,
        "n_instances": len(artifacts.rows),
        "crosscheck_phase5_all_match": cross["all_match"],
        "outputs": {
            "report": report.as_posix(),
            "environment_csv": (output_dir / "environment_oracle_ml.csv").as_posix(),
            "random_csv": (output_dir / "random_obstacle_breakdown.csv").as_posix(),
            "missed_json": (output_dir / "missed_opportunities.json").as_posix(),
            "findings": (output_dir / "paper_relevant_findings.md").as_posix(),
        },
    }
    (output_dir / "diagnostic_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def paper_relevant_findings(
    env_table: Sequence[Mapping[str, Any]],
    miss_overall: Mapping[str, Any],
    random_table: Sequence[Mapping[str, Any]],
    overall: Mapping[str, Any],
) -> str:
    lines = [
        "# Paper-relevant diagnostic findings",
        "",
        "Post-hoc analysis only. Does not change the frozen RF@0.70 primary configuration.",
        "",
    ]
    by_env = {r["environment_type"]: r for r in env_table}
    maze = by_env.get("maze", {})
    rand = by_env.get("random", {})
    rooms = by_env.get("rooms", {})
    lines.append(
        f"1. Aggregate RF expansion savings are dominated by mazes "
        f"(maze opportunity capture "
        f"{_fmt_pct(maze.get('opportunity_capture_pct'))}; "
        f"oracle savings share is concentrated there)."
    )
    lines.append(
        f"2. Random-obstacle oracle headroom is "
        f"{_fmt_num(rand.get('oracle_savings_pct_vs_astar'))}% mean expansion "
        f"reduction vs A* "
        f"({_fmt_num(rand.get('n_oracle_beneficial'))}/"
        f"{_fmt_num(rand.get('n_instances'))} oracle-beneficial instances; "
        f"{_fmt_num(rand.get('pct_oracle_beneficial'))}% of random test cases)."
    )
    lines.append(
        f"3. On random maps, RF opportunity capture is "
        f"{_fmt_pct(rand.get('opportunity_capture_pct'))} "
        f"(RF mean savings {_fmt_num(rand.get('rf_mean_savings_vs_astar'))} vs "
        f"oracle {_fmt_num(rand.get('oracle_mean_savings_vs_astar'))})."
    )
    lines.append(
        f"4. Missed opportunities overall: "
        f"{miss_overall['n_missed_opportunities']} of "
        f"{miss_overall['n_oracle_beneficial']} oracle-beneficial instances "
        f"({_fmt_pct(miss_overall.get('pct_of_oracle_beneficial_missed'))}); "
        f"suboptimal GBFS selections by RF: "
        f"{miss_overall['n_suboptimal_gbfs_selections']}."
    )
    overall_rand = next((r for r in random_table if r.get("slice") == "overall"), None)
    if overall_rand is not None:
        lines.append(
            f"5. Random held-out GBFS optimality rate is "
            f"{_fmt_pct(100.0 * float(overall_rand['gbfs_optimality_rate']))} "
            f"(pilot historical rates ~51–54% on different sizes/densities; "
            f"not a controlled matched comparison)."
        )
    lines.append(
        "6. Rooms show modest oracle headroom; mazes have large headroom that is "
        "structurally easy because unique paths make GBFS always optimal."
    )
    lines.append(
        "7. Implication: limited RF savings on random/rooms may reflect both "
        "modest available headroom and incomplete capture of remaining "
        "oracle-beneficial cases—inspect missed-opportunity counts before "
        "attributing failure solely to model capacity."
    )
    lines.append(
        f"8. Overall oracle savings "
        f"{_fmt_num(overall.get('oracle_savings_pct_vs_astar'))}% vs RF "
        f"{_fmt_num(overall.get('rf_savings_pct_vs_astar'))}% "
        f"(aggregate figures remain maze-inflated)."
    )
    return "\n".join(lines)


def write_diagnostic_report(
    *,
    env_table: Sequence[Mapping[str, Any]],
    miss_overall: Mapping[str, Any],
    random_table: Sequence[Mapping[str, Any]],
    overall_capture: Mapping[str, Any],
    cross: Mapping[str, Any],
    output_path: Path,
) -> Path:
    lines: list[str] = []
    lines.append("# Post-hoc diagnostic report: oracle headroom vs RF capture")
    lines.append("")
    lines.append(
        "Label: **Post-hoc diagnostic analysis.** Frozen primary configuration "
        "remains Random Forest @ threshold 0.70. No retraining, retuning, "
        "dataset regeneration, or modification of Phase 5 artifacts."
    )
    lines.append("")
    lines.append("## Method notes")
    lines.append("")
    lines.append(
        "- Hindsight oracle selects GBFS only if GBFS is optimal **and** "
        "expands fewer nodes than A*; otherwise A*."
    )
    lines.append(
        "- Opportunity capture = RF mean savings / oracle mean savings × 100%, "
        "computed only when oracle mean savings > 0."
    )
    lines.append(
        "- Opportunity capture is **not** constrained to [0, 100]%: the RF "
        "selector may choose suboptimal GBFS paths, so its expansion totals "
        "are not an optimality-constrained lower bound like the oracle."
    )
    lines.append(
        f"- Phase 5 cross-check all_match={cross.get('all_match')} "
        f"({cross.get('n_mismatches')} mismatches / {cross.get('n_checks')} checks)."
    )
    lines.append("")
    lines.append("## Overall (held-out test)")
    lines.append("")
    lines.append(
        f"- n={overall_capture['n_instances']}; "
        f"A* mean expansions={_fmt_num(overall_capture['mean_astar_expansions'])}; "
        f"GBFS={_fmt_num(overall_capture['mean_gbfs_expansions'])}; "
        f"oracle={_fmt_num(overall_capture['mean_oracle_expansions'])}; "
        f"RF={_fmt_num(overall_capture['mean_rf_expansions'])}."
    )
    lines.append(
        f"- Oracle savings: {_fmt_num(overall_capture['oracle_mean_savings_vs_astar'])} "
        f"({_fmt_num(overall_capture['oracle_savings_pct_vs_astar'])}%)."
    )
    lines.append(
        f"- RF savings: {_fmt_num(overall_capture['rf_mean_savings_vs_astar'])} "
        f"({_fmt_num(overall_capture['rf_savings_pct_vs_astar'])}%); "
        f"opportunity capture {_fmt_pct(overall_capture.get('opportunity_capture_pct'))}."
    )
    lines.append(
        f"- Missed opportunities: {miss_overall['n_missed_opportunities']} / "
        f"{miss_overall['n_oracle_beneficial']} "
        f"({_fmt_pct(miss_overall.get('pct_of_oracle_beneficial_missed'))}); "
        f"total expansions left on the table: "
        f"{_fmt_num(miss_overall['total_expansions_missed'])}."
    )
    lines.append(
        f"- Suboptimal GBFS selections by RF: "
        f"{miss_overall['n_suboptimal_gbfs_selections']}."
    )
    lines.append("")
    lines.append("## Environment-level oracle headroom and ML capture")
    lines.append("")
    lines.append(
        "| Env | n | A* | GBFS | Oracle | Oracle save% | RF | RF save% | Capture% | "
        "Oracle-benef. | Missed | Subopt GBFS |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for row in env_table:
        lines.append(
            "| {env} | {n} | {a:.1f} | {g:.1f} | {o:.1f} | {osp} | {rf:.1f} | {rsp} | {cap} | "
            "{nb} ({pben:.1f}%) | {nm} ({pm}) | {ns} |".format(
                env=row["environment_type"],
                n=row["n_instances"],
                a=row["mean_astar_expansions"],
                g=row["mean_gbfs_expansions"],
                o=row["mean_oracle_expansions"],
                osp=_fmt_num(row["oracle_savings_pct_vs_astar"]),
                rf=row["mean_rf_expansions"],
                rsp=_fmt_num(row["rf_savings_pct_vs_astar"]),
                cap=_fmt_pct(row.get("opportunity_capture_pct")),
                nb=row["n_oracle_beneficial"],
                pben=row["pct_oracle_beneficial"],
                nm=row["n_missed_opportunities"],
                pm=_fmt_pct(row.get("pct_of_oracle_beneficial_missed")),
                ns=row["n_suboptimal_gbfs_selections"],
            )
        )
    lines.append("")
    lines.append("### Interpretation by environment")
    lines.append("")
    lines.append(
        "- **Mazes:** Unique-path structure makes GBFS always optimal when solvable. "
        "Large oracle headroom is structural; high RF capture here does not prove "
        "topology learning from the seven features alone."
    )
    lines.append(
        "- **Random / rooms:** GBFS can be suboptimal. Compare oracle headroom "
        "(are beneficial cases rare?) with missed opportunities and opportunity "
        "capture (did RF miss available cases?)."
    )
    lines.append("")
    lines.append("## Random-obstacle breakdown")
    lines.append("")
    if not random_table:
        lines.append("Dataset CSV not provided; random breakdown skipped.")
    else:
        lines.append(
            "Configured Bernoulli density recovered from `map_id` digests "
            "(0.10 / 0.20 / 0.30). Grid sizes are actual `grid_width` × `grid_height`."
        )
        lines.append("")
        lines.append(
            "| Slice | W | H | dens | n | GBFS opt | Oracle-benef% | Oracle save% | "
            "RF save% | Capture% | RF GBFS rate | Prec(GBFS) | Missed |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for row in random_table:
            if row["slice"] not in {"overall", "by_size", "by_density", "by_size_density"}:
                continue
            lines.append(
                "| {sl} | {w} | {h} | {d} | {n} | {go} | {ob} | {os} | {rs} | {cap} | {rr} | {pr} | {nm} |".format(
                    sl=row["slice"],
                    w=row["grid_width"],
                    h=row["grid_height"],
                    d=row["configured_density"],
                    n=row["n_instances"],
                    go=_fmt_pct(100.0 * float(row["gbfs_optimality_rate"])),
                    ob=_fmt_num(row["pct_oracle_beneficial"]),
                    os=_fmt_num(row["oracle_savings_pct_vs_astar"]),
                    rs=_fmt_num(row["rf_savings_pct_vs_astar"]),
                    cap=_fmt_pct(row.get("opportunity_capture_pct")),
                    rr=_fmt_pct(100.0 * float(row["rf_gbfs_selection_rate"])),
                    pr=_fmt_pct(
                        None
                        if row["rf_precision_when_selecting_gbfs"] is None
                        else 100.0 * float(row["rf_precision_when_selecting_gbfs"])
                    ),
                    nm=row["n_missed_opportunities"],
                )
            )
    lines.append("")
    lines.append("## Pilot comparison (historical context)")
    lines.append("")
    lines.append(
        "Pilot (historical; not re-executed here): uniformly random obstacle grids only; "
        "sizes 20×20, 40×40, 60×60; densities 10–40%; two samples of 204 solvable maps; "
        "GBFS optimality 51.0% / 54.4%; GBFS optimal and cheaper than A* 47.1% / 49.0%; "
        "constrained oracle savings 13.63% / 12.74%."
    )
    lines.append("")
    lines.append(
        "Final experiment random subset: requested 32×32 and 64×64; densities 10/20/30% "
        "(no 40%); mixed with mazes/rooms in the overall study; grouped map_id splits; "
        "this codebase's search conventions."
    )
    lines.append("")
    lines.append("**Directly comparable (qualitatively, same family):** random Bernoulli "
                "obstacles; question of whether GBFS is often optimal and cheaper than A*.")
    lines.append("")
    lines.append(
        "**Not directly comparable without caveats:** absolute optimality rates and "
        "oracle savings percentages (different sizes, density set, sampling, possible "
        "implementation differences, and different instance definitions). Do not "
        "attribute gaps to a single cause without matched controls."
    )
    lines.append("")
    lines.append("## Implications for the research question")
    lines.append("")
    lines.append(
        "If random/rooms oracle headroom is small, limited RF savings there primarily "
        "reflect scarce beneficial opportunities rather than pure recognition failure. "
        "If headroom is material but missed opportunities are high, the selector under-"
        "uses available GBFS wins. Both can be true simultaneously across environments."
    )
    lines.append("")
    lines.append("## Limitations")
    lines.append("")
    lines.append("- Post-hoc; not used to retune RF@0.70.")
    lines.append("- Opportunity capture is a descriptive ratio, not a causal effect.")
    lines.append("- Pilot numbers are historical context, not regenerated artifacts.")
    lines.append("- Maze headroom is structural (unique paths).")
    lines.append("")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            out = {}
            for k in fields:
                v = row.get(k, "")
                if isinstance(v, float):
                    out[k] = f"{v:.10g}"
                elif v is None:
                    out[k] = ""
                else:
                    out[k] = v
            writer.writerow(out)


def _fmt_num(value: Any, digits: int = 2) -> str:
    if value is None or value == "":
        return "n/a"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _fmt_pct(value: Any, digits: int = 1) -> str:
    if value is None or value == "":
        return "n/a"
    try:
        return f"{float(value):.{digits}f}%"
    except (TypeError, ValueError):
        return str(value)
