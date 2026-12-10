# Agent Instructions: Adaptive Heuristic Search Research

## Project purpose
This is a reproducible undergraduate AI research experiment, not a production pathfinding app. Investigate whether a lightweight supervised classifier can predict when Greedy Best-First Search (GBFS) finds a shortest path on a four-neighbor, unit-cost grid, enabling selection between GBFS and A* to reduce node expansions while retaining a high empirical optimality rate.

Research questions:
1. Can inexpensive pre-search map features predict GBFS optimality?
2. Does a learned selector reduce expansions compared with always using A*?
3. Does prediction generalize to unseen maps and map types?

Do not claim that a probabilistic selector guarantees optimality. Do not fabricate experimental results or literature citations.

## Working rules for Cursor
- Inspect existing files, README, tests, and Git status before changing anything. Preserve existing work.
- Implement incrementally, one phase per user prompt. Do not implement future phases without permission.
- Prefer readable, typed, documented Python with small testable functions. Keep dependencies minimal.
- Use deterministic random seeds and record configuration needed to reproduce results.
- Write automated tests for core logic, including edge cases. Run relevant tests and report actual outcomes.
- Do not silently change the experimental protocol; explain proposed changes first.
- Do not commit, push, publish, or delete user work unless explicitly requested.
- Update README when behavior or setup changes. Explain commands and expected output.
- If a design choice is underspecified, choose the simplest defensible option, document it, and flag material decisions.

## Locked initial experiment (subject to evidence-driven revision)
- Python 3; 4-neighbor movement; unit step costs; blocked cells impassable; no diagonals.
- Manhattan distance heuristic for both A* and GBFS.
- Deterministic neighbor order and priority-queue tie breaking, documented and tested.
- A* must support improved g-scores and skip stale heap entries; use BFS as independent optimal-cost reference in tests.
- Count a node expansion when a valid frontier node is processed and its neighbors are examined; exclude stale entries. Define whether the goal counts and use the same convention for both algorithms.
- Both algorithms return structured results including found status, path, path cost, expansions, and optionally elapsed time. Validate input and handle no-path cases.
- Environments planned: random obstacles, mazes, rooms/corridors; sizes 32x32 and 64x64. Start with small test grids first.
- Initial target: 3,000 solvable start-goal instances across map types, generated with recorded seeds; retain rejection statistics. Multiple distinct maps per category.
- Initial pre-search features: width, height, obstacle density, Manhattan start-goal distance, 5x5 local obstacle density around start, 5x5 local obstacle density around goal, and adjacent-blocked-pair clustering. Define denominators and edge handling explicitly.
- Label GBFS optimal iff its path cost equals verified optimal cost. Record A*/GBFS costs, expansions, and runtimes.
- Models planned: Decision Tree and Random Forest; split 70/15/15 by **map identity** (not by start-goal pair), with balanced map types when practical.
- Thresholds to examine on validation data: 0.50, 0.70, 0.90, 0.95. Never tune using the held-out test set.
- Compare always-A*, always-GBFS, learned selector, and a hindsight oracle that chooses GBFS only if optimal and fewer expansions. Clearly label oracle as non-deployable.
- Report classification precision/recall/F1, optimality rate, path-cost overhead, mean/median expansions, and total runtime including feature extraction and inference.
- Generalization: unseen maps from familiar distributions; optional leave-one-map-type-out analysis, kept separate from the main test.

## Implementation phases
1. Repository inspection and foundation: verify Git setup; implement and test grid representation, BFS reference, A*, and GBFS on small fixtures. Stop here after phase 1.
2. Seeded map generators and validation; sample inspection.
3. Feature extraction, benchmark execution, labeled dataset, reproducibility metadata.
4. Grouped train/validation/test split; simple ML baselines and model selection.
5. Thresholded selector, oracle, metrics, runtime accounting, and generalization experiments.
6. Analysis, plots, limitations, and paper-ready tables; do not write conclusions before results exist.

## Phase 1 acceptance criteria
- Small, explicit fixtures cover trivial path, blocked path, detour, and no-path cases.
- A* costs agree with BFS on multiple seeded small maps.
- Returned paths start/end correctly, use only legal steps, avoid blocked cells, and have cost equal to path length minus one.
- GBFS can be suboptimal; tests should not assert universal optimality.
- Both algorithms are deterministic for the same inputs.
- Tests pass and README documents how to run them.

## Scientific integrity
Keep a clear distinction between prior literature, hypotheses, implementation decisions, and measured results. Record algorithm versions, hardware/software environment where relevant, seeds, dataset-generation parameters, and failed/unsolvable-instance handling. Avoid leakage across maps. Do not optimize on the final test set. No invented references, claims, measurements, or completed features.
