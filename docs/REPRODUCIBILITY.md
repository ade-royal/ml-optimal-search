# Reproducibility guide

This guide is for independent verification (e.g., a course grader) without Cursor or private credentials.

## Reference configuration

| Setting | Value |
| --- | --- |
| Python | 3.10+ |
| Package install | `pip install -e ".[dev]"` |
| Dataset master seed | `0` |
| Split seed | `0` |
| Train seed | `0` |
| Frozen primary selector | Random Forest, threshold **0.70** |
| Frozen secondary selector | Decision Tree, threshold **0.70** |
| Test partition | held-out maps from Phase 4 split |

Do **not** retune thresholds or models using the held-out test set.

## Workflow

1. **Clone** the repository.
2. **Create** a virtual environment (`python -m venv .venv` and activate it).
3. **Install** `python -m pip install -e ".[dev]"`.
4. **Test** `python -m pytest -q`.
5. **Generate dataset** `python -m ml_optimal_search dataset --seed 0 --output-dir artifacts/dataset`.
6. **Train** `python -m ml_optimal_search train --dataset artifacts/dataset/dataset.csv --output-dir artifacts/models --split-seed 0 --train-seed 0`.
7. **Evaluate** frozen selectors `python -m ml_optimal_search evaluate --dataset artifacts/dataset/dataset.csv --models-dir artifacts/models --partition test --output-dir artifacts/eval --force`.
8. **Analyze** `python -m ml_optimal_search analyze --eval-dir artifacts/eval --output-dir artifacts/analysis --models-dir artifacts/models`.

## What should reproduce exactly

Given the same package version, seeds, and configuration:

- Map layouts, `map_id` / `instance_id`, feature values
- Search path costs and expansion counts
- `greedy_optimal` labels
- Grouped split membership
- Trained model structure under fixed `train_seed` (bit-identical `model.joblib` may still depend on sklearn/OS/BLAS; classification decisions on the dataset should match)
- Phase 6 analytical metrics derived from a fixed `test_results.csv` (tables, contribution percentages, rule baseline)

## What may vary

- Wall-clock runtimes (`*_runtime` columns)
- Bootstrap confidence interval Monte Carlo noise if seeds differ
- Exact floating display rounding in plots
- Full CSV SHA-256 when runtime columns differ across machines

The dataset manifest documents `deterministic_columns` vs `runtime_columns`.

## Phase 6 verification

`analyze` recomputes summary metrics from `test_results.csv` and writes `verification.json`. It does **not** overwrite Phase 5 files under `artifacts/eval/`.

## Post-hoc analyses

The maze→GBFS / else A\* rule is labeled **Post-hoc exploratory domain-aware baseline.** It uses `environment_type`, which was excluded from the seven ML features, and must not be treated as a fair equal-information competitor or used to change the frozen primary model.

## Independent verification performed (Phase 6 authoring)

In a fresh virtual environment on the authoring machine:

- Installed with `pip install -e ".[dev]"`.
- Ran the full automated test suite (**114 passed**).
- Re-ran `analyze` against the existing Phase 5 `artifacts/eval` artifacts; `verification_all_match` was **true**.

**Not independently regenerated in that clean-venv check** (expensive; existing frozen artifacts retained):

- Full 3,000-instance `dataset` generation
- Full `train` of Decision Tree / Random Forest
- Full held-out `evaluate` (Phase 5)

A grader who needs bit-level regeneration should run steps 5–7 in the workflow above; analytical Phase 6 outputs should then be regenerated with step 8.

