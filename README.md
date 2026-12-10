# ml-optimal-search

Undergraduate AI research experiment: investigate whether inexpensive pre-search map features can predict when **Greedy Best-First Search (GBFS)** finds a shortest path on four-neighbor, unit-cost grids, so a learned selector can choose between GBFS and **A\*** to reduce expansions while keeping a high empirical optimality rate.

This repository does **not** claim that a probabilistic selector guarantees optimality. Results will be reported only after experiments are run.

A grader should be able to clone this repository, create a clean virtual environment, install dependencies, run tests, generate maps/datasets, and inspect artifacts using only the commands below—no Cursor, private credentials, or access to the author’s machine.

## Current scope

**Phase 1:** grid representation; BFS; A\*; GBFS; structured results; audits.

**Phase 2:** seeded map generators (random / maze / rooms); start/goal sampling; ASCII CLI.

**Phase 3:** pre-search feature extraction; reproducible benchmark runs; labeled CSV dataset; experiment manifests.

**Phase 4:** grouped `map_id` splits; Decision Tree / Random Forest; validation thresholds; model serialization.

**Not yet implemented:** deployable adaptive selector evaluation, generalization experiments, or paper figures (Phases 5–6).

## Requirements

- Python **3.10+**
- Runtime: `scikit-learn`, `joblib` (declared in `pyproject.toml`)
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

## Run tests

```bash
python -m pytest -q
```

Expected: all Phase 1–4 tests pass. Automated tests use tiny fixtures only (not full training on 3,000 instances).

## Map generation CLI (Phase 2)

```bash
python -m ml_optimal_search --help
python -m ml_optimal_search generate --help
```

Examples:

```bash
python -m ml_optimal_search generate --type random --width 16 --height 16 --seed 42 --density 0.20 --sample-pair --require-solvable
python -m ml_optimal_search generate --type maze --width 15 --height 15 --seed 7 --sample-pair --require-solvable
python -m ml_optimal_search generate --type rooms --width 24 --height 24 --seed 3 --num-rooms 5 --sample-pair --require-solvable
```

ASCII legend: `.` open, `#` blocked, `S` start, `G` goal.

## Dataset generation CLI (Phase 3)

```bash
python -m ml_optimal_search dataset --help
```

### Smoke dataset (quick check)

```bash
python -m ml_optimal_search dataset --smoke --seed 0 --output-dir artifacts/dataset-smoke
```

### Full 3,000-instance dataset

Default: 1,000 solvable instances × {random, maze, rooms}; sizes 32 and 64; random densities 0.10/0.20/0.30; multiple maps per category; up to 20 pairs per map.

```bash
python -m ml_optimal_search dataset --seed 0 --output-dir artifacts/dataset
```

Configurable options include `--instances-per-env`, `--sizes`, `--environments`, `--densities`, `--pairs-per-map`, `--bfs-verify-count`, and `--experiment-id`.

Outputs (gitignored under `artifacts/`):

| File | Contents |
| --- | --- |
| `dataset.csv` | One row per accepted solvable instance |
| `manifest.json` | Config, seeds, stats, feature definitions, SHA-256 of CSV |

### Inspect and verify checksum

```bash
# Preview
python -c "import csv; print(next(csv.reader(open('artifacts/dataset/dataset.csv', encoding='utf-8'))))"

# Verify SHA-256 matches the manifest
python -c "import json,hashlib; from pathlib import Path; m=json.loads(Path('artifacts/dataset/manifest.json').read_text()); h=hashlib.sha256(Path('artifacts/dataset/dataset.csv').read_bytes()).hexdigest(); print(h==m['dataset_sha256'], h)"
```

### Reproducibility notes

- **Deterministic:** map layouts, `map_id` / `instance_id`, features, search costs/expansions, `greedy_optimal`, and other non-runtime fields (same package version + config + `--seed`).
- **Non-deterministic across machines/runs:** `astar_runtime`, `greedy_runtime`. Therefore the **whole CSV SHA-256 may differ** between runs even when labels match. The manifest lists `deterministic_columns` vs `runtime_columns`.
- Seeds use SHA-256 derivation (`derive_seed`), not Python’s salted `hash()`.

## Dataset columns

Identity / geometry: `instance_id`, `map_id`, `environment_type`, `map_seed`, `pair_seed`, `requested_width`, `requested_height`, `start_row`, `start_col`, `goal_row`, `goal_col`.

Features (pre-search only): `grid_width`, `grid_height`, `obstacle_density`, `manhattan_distance`, `start_local_density`, `goal_local_density`, `obstacle_clustering`.

Search outcomes: `astar_found`, `astar_cost`, `astar_expansions`, `astar_runtime`, `greedy_found`, `greedy_cost`, `greedy_expansions`, `greedy_runtime`.

Labels / extras: `greedy_optimal` (1 iff `greedy_cost == astar_cost`), `greedy_expansion_savings` (`astar_expansions - greedy_expansions`, may be negative), `bfs_verified`, `bfs_cost`.

Feature definitions (denominators / edge handling) are documented in `ml_optimal_search/features.py` and copied into the manifest.

## Search conventions (unchanged)

| Topic | Choice |
| --- | --- |
| Coordinates | `(row, col)` |
| Neighbors | N, E, S, W |
| Heuristic | Manhattan |
| Expansions | Non-stale dequeue and neighbor exam; **goal not counted** |
| Optimal cost label reference | A\* (BFS used on a configurable verification subset) |


## Model training CLI (Phase 4)

Train Decision Tree and Random Forest with **grouped splits by `map_id`** (no map appears in more than one of train/validation/test). Hyperparameters and probability thresholds are selected using **validation data only**. The held-out test partition is recorded but not used for selection in Phase 4.

```bash
python -m ml_optimal_search train --help

# After generating artifacts/dataset (Phase 3):
python -m ml_optimal_search train --dataset artifacts/dataset/dataset.csv --output-dir artifacts/models --split-seed 0 --train-seed 0

# Inspect saved metadata (load model files only from trusted sources)
python -m ml_optimal_search inspect-model artifacts/models/random_forest
```

Outputs under `--output-dir`:

| Artifact | Purpose |
| --- | --- |
| `split_manifest.json` | Map IDs and counts per partition |
| `decision_tree/` / `random_forest/` | `model.joblib` + `model_metadata.json` |
| `training_report.json` | Validation metrics, baselines, thresholds, recommendation |

Input features are exactly the seven Phase 3 pre-search features. `environment_type` is used for reporting only.

Validation probability thresholds evaluated: 0.50, 0.70, 0.90, 0.95. A conservative recommendation prefers offline selected path-optimality ≥ 95% on validation, then maximizes mean expansion savings vs always-A*. This is an experimental operating criterion, **not** a formal optimality guarantee.

Classification baselines (always-positive / always-negative) are reported because overall positive rate is ~70%.

## Known limitations

- Random maps may be disconnected; the dataset pipeline only accepts BFS-solvable pairs.
- Maze even-size requests shrink to the largest odd ≤ request (32→31, 64→63); both requested and actual sizes are stored.
- Room placement may yield fewer than the requested room count on crowded grids.
- Perfect mazes have unique paths, so GBFS is always optimal there; overall accuracy can look strong while random maps remain harder—always read per-environment metrics.
- Probability thresholds do not guarantee optimality.
- Phase 4 does not evaluate the held-out test set for model selection and does not deploy an online adaptive selector yet.
- Serialized `model.joblib` files must be loaded only from trusted sources.

## License

MIT — see [LICENSE](LICENSE).
