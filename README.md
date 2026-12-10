# ml-optimal-search

Undergraduate AI research experiment: investigate whether inexpensive pre-search map features can predict when **Greedy Best-First Search (GBFS)** finds a shortest path on four-neighbor, unit-cost grids, so a learned selector can choose between GBFS and **A\*** to reduce expansions while keeping a high empirical optimality rate.

This repository does **not** claim that a probabilistic selector guarantees optimality. Results will be reported only after experiments are run.

## Current scope (Phase 1)

Implemented and tested:

- Immutable rectangular grid (`Grid`) with blocked cells and deterministic 4-neighbor order (North, East, South, West)
- **BFS** as an independent optimal unit-cost reference
- **A\*** with Manhattan heuristic, g-score improvements, and stale heap-entry skipping
- **GBFS** with Manhattan heuristic (may be suboptimal)
- Structured `SearchResult`: `found`, `path`, `cost`, `expansions`, optional `elapsed_seconds`

Not yet implemented (later phases): map generators, feature extraction, labeled datasets, ML models, selector evaluation.

## Requirements

- Python 3.10+
- Development dependency: `pytest`

## Installation

From the repository root:

```bash
python -m pip install -e ".[dev]"
```

Or, without editable install:

```bash
python -m pip install pytest
```

and set `PYTHONPATH=src` when running tests (or rely on `pyproject.toml` pytest `pythonpath` after `pip install -e .`).

## Run tests

```bash
python -m pytest -q
```

Expected: all Phase 1 tests pass.

## Small example

```python
from ml_optimal_search import Grid, astar, bfs, gbfs

grid = Grid.from_blocked(5, 3, blocked=[(1, 1), (1, 2)])
start, goal = (0, 0), (2, 4)

print(bfs(grid, start, goal))
print(astar(grid, start, goal))
print(gbfs(grid, start, goal))  # path cost may exceed optimal
```

## Search conventions (Phase 1 decisions)

| Topic | Choice |
| --- | --- |
| Coordinates | `(row, col)`; rows increase downward |
| Neighbors | North, East, South, West |
| Step cost | 1 per orthogonal move; blocked cells impassable |
| Heuristic | Manhattan distance |
| A\* ties | `(f, h, row, col)` — smaller first |
| GBFS ties | `(h, row, col)` — smaller first |
| Expansions | Counted when a non-stale frontier node is dequeued **and** its neighbors are examined; stale entries skipped; **goal is not counted**; `start == goal` yields `expansions == 0` |
| No path | `found=False`, `path=None`, `cost=None` |

## License

MIT — see [LICENSE](LICENSE).
