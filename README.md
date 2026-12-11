# ml-optimal-search

Undergraduate AI research experiment: can inexpensive pre-search map features predict when **Greedy Best-First Search (GBFS)** finds a shortest path on four-neighbor, unit-cost grids, so a learned selector can choose between GBFS and **A\*** to reduce node expansions while keeping a high *empirical* optimality rate?

A probabilistic selector does **not** guarantee optimality. Reported numbers come from frozen Phase 5 held-out evaluation artifacts; Phase 6 verifies and analyzes them without retuning.

A grader should be able to clone this repository, create a clean virtual environment, install dependencies, run tests, regenerate the reference experiment, and reproduce analytical outputs using only the commands below—no Cursor, private credentials, or machine-specific paths.

## Research question

Can a lightweight supervised classifier predict GBFS optimality from pre-search features well enough that adaptive GBFS/A\* selection reduces expansions versus always A\* while retaining high empirical path optimality on held-out maps?

## Algorithms

| Algorithm | Role |
| --- | --- |
| BFS | Independent optimal-cost reference in tests / verification subset |
| A\* | Optimal baseline (Manhattan heuristic) |
| GBFS | Greedy baseline (same heuristic); may be suboptimal |
| Adaptive selector | Features → \(P(\text{GBFS optimal})\) → GBFS if ≥ threshold else A\* |
| Hindsight oracle | Chooses GBFS only if optimal and fewer expansions (**not deployable**) |

Conventions: coordinates `(row, col)`; neighbors N,E,S,W; unit costs; expansions count non-stale frontier processing with neighbor examination; **goal not counted**.

## Dataset environments

- **Random obstacles:** Bernoulli blocked cells at densities 0.10 / 0.20 / 0.30
- **Perfect mazes:** DFS mazes (unique simple paths → GBFS always optimal when solvable)
- **Rooms / corridors:** rectangular rooms linked by corridors

Target: 3,000 solvable start–goal instances (1,000 per environment), sizes 32×32 and 64×64, grouped later by `map_id`.

## ML methodology

- **Features (7):** width, height, obstacle density, Manhattan start–goal distance, 5×5 local densities at start/goal, adjacent-blocked-pair clustering
- **Label:** `greedy_optimal` iff GBFS path cost equals A\* cost
- **Models:** Decision Tree, Random Forest (scikit-learn)
- **Split:** 70/15/15 by **map identity** (not by start–goal pair)
- **Thresholds (validation only):** 0.50, 0.70, 0.90, 0.95
- **Frozen test configuration:** primary **RF @ 0.70**; secondary **DT @ 0.70**

Do not retune using the held-out test set.

## Current scope

Phases **1–6** are implemented: search foundations, map generators, labeled dataset, grouped training, held-out adaptive evaluation, and final analysis (tables, figures, findings, reproducibility docs).

## Requirements

- Python **3.10+**
- Runtime: `scikit-learn`, `joblib`, `matplotlib` (`pyproject.toml`)
- Development: `pytest` via `.[dev]`

## Fresh clone setup

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
# source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

## Testing

```bash
python -m pytest -q
```

Automated tests use tiny fixtures. They do **not** regenerate the 3,000-instance dataset or retrain models.

## Reproduction commands (reference experiment)

Use seed **0** throughout for the documented reference run. See [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for exact/inexact outputs and timing caveats.

```bash
# 1. Tests
python -m pytest -q

# 2. Dataset (Phase 3; can take several minutes)
python -m ml_optimal_search dataset --seed 0 --output-dir artifacts/dataset

# 3. Train (Phase 4; validation-only selection)
python -m ml_optimal_search train --dataset artifacts/dataset/dataset.csv --output-dir artifacts/models --split-seed 0 --train-seed 0

# 4. Held-out evaluation (Phase 5; frozen RF/DT @ 0.70)
python -m ml_optimal_search evaluate --dataset artifacts/dataset/dataset.csv --models-dir artifacts/models --partition test --output-dir artifacts/eval --force

# 5. Analysis (Phase 6; does not retrain or retune)
python -m ml_optimal_search analyze --eval-dir artifacts/eval --output-dir artifacts/analysis --models-dir artifacts/models
```

Smoke shortcuts (not the paper reference):

```bash
python -m ml_optimal_search dataset --smoke --seed 0 --output-dir artifacts/dataset-smoke
python -m ml_optimal_search train --dataset artifacts/dataset-smoke/dataset.csv --output-dir artifacts/models-smoke --split-seed 0 --train-seed 0
python -m ml_optimal_search evaluate --dataset artifacts/dataset-smoke/dataset.csv --models-dir artifacts/models-smoke --partition validation --output-dir artifacts/eval-smoke --force
python -m ml_optimal_search analyze --eval-dir artifacts/eval-smoke --output-dir artifacts/analysis-smoke --models-dir artifacts/models-smoke
```

## Expected Phase 6 outputs

Under `artifacts/analysis/` (gitignored):

| Artifact | Contents |
| --- | --- |
| `verification.json` | Recomputed vs published Phase 5 summary checks |
| `environment_contribution.json` | Per-env savings share |
| `rule_baseline.json` | Post-hoc maze→GBFS else A\* baseline |
| `tables/*.csv` + `*.md` | Paper-ready Tables 1–6 |
| `figures/*.png` + `*.pdf` | Publication figures |
| `FINDINGS.md` | Concise research interpretation |
| `analysis_manifest.json` | Pointers; Phase 5 eval dir left intact |

## Main findings (held-out test; verify from artifacts)

On the frozen Phase 5 test set (**413** instances, **22** maps), recomputed from `artifacts/eval`:

| Approach | Optimality | Mean expansions | Mean end-to-end runtime (s) |
| --- | --- | --- | --- |
| Always A\* | 100% | ~299.5 | ~0.00089 |
| Always GBFS | ~73.1% | ~234.6 | ~0.00068 |
| RF @ 0.70 | ~96.6% | ~246.6 | ~0.00594 |
| DT @ 0.70 | ~97.6% | ~246.6 | ~0.00222 |
| Oracle (non-deployable) | 100% | ~241.2 | — |

Key observations: most RF expansion savings come from **perfect mazes** (structural unique paths); random maps show little savings; rooms show smaller savings; selectors are **slower wall-clock** than always A\* because of features + inference. A post-hoc domain-aware rule (maze→GBFS else A\*) is exploratory and **not** equal-information with the ML features.

## Limitations

- Selectors do not guarantee optimality.
- Maze GBFS optimality is structural, not proof of learned topology awareness.
- Held-out maps are unseen identities from familiar generator families—not strong cross-distribution generalization.
- End-to-end runtime can be worse than always A\* even when expansions fall.
- Runtime fields are machine-dependent; deterministic columns should match across machines for the same package version and seeds.
- Oracle and post-hoc domain-aware rule are not deployable / not prespecified primary baselines.
- Load `model.joblib` only from trusted sources.

## Repository structure

```
src/ml_optimal_search/
  grid.py, search/     # Phase 1
  maps/                # Phase 2
  features.py          # Phase 3 features
  dataset/             # Phase 3 pipeline
  ml/                  # Phase 4 models / split / train
  eval/                # Phase 5 adaptive evaluation
  analysis/            # Phase 6 verification / tables / figures
  cli.py
tests/
docs/REPRODUCIBILITY.md
artifacts/             # local outputs (gitignored)
AGENTS.md
```

## CLI overview

```bash
python -m ml_optimal_search --help
python -m ml_optimal_search generate --help
python -m ml_optimal_search dataset --help
python -m ml_optimal_search train --help
python -m ml_optimal_search evaluate --help
python -m ml_optimal_search analyze --help
python -m ml_optimal_search diagnose --help
```

### Post-hoc diagnostic (oracle headroom)

Read-only analysis of frozen Phase 5 held-out outcomes. Does **not** retrain or retune.

```bash
python -m ml_optimal_search diagnose --eval-dir artifacts/eval --dataset artifacts/dataset/dataset.csv --output-dir artifacts/analysis/diagnostic
```

Writes a Markdown report plus CSV/JSON summaries under `artifacts/analysis/diagnostic/` without modifying `artifacts/eval/`.

## License

MIT — see [LICENSE](LICENSE).
