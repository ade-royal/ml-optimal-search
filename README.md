# ml-optimal-search

Undergraduate AI research experiment: investigate whether inexpensive pre-search map features can predict when **Greedy Best-First Search (GBFS)** finds a shortest path on four-neighbor, unit-cost grids, so a learned selector can choose between GBFS and **A\*** to reduce expansions while keeping a high empirical optimality rate.

This repository does **not** claim that a probabilistic selector guarantees optimality. Results will be reported only after experiments are run.

A grader or other reviewer should be able to clone this repository, create a clean virtual environment, install dependencies, run tests, and regenerate deterministic sample maps using only the commands below—no Cursor, private credentials, or access to the author’s machine.

## Current scope

**Phase 1 (complete):** grid representation; BFS reference; A\*; GBFS; structured search results; unit tests and A\*↔BFS audits.

**Phase 2 (this release):** seeded map generators (random obstacles, perfect mazes, rooms/corridors); start/goal sampling separate from layout; ASCII CLI; JSON manifests.

**Not yet implemented:** feature extraction, 3,000-instance dataset labeling, ML training, selector evaluation, or result plots.

## Requirements

- Python **3.10+**
- Development dependency: `pytest` (via `.[dev]`)

## Fresh clone setup

From the repository root:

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

Expected: all Phase 1 and Phase 2 tests pass.

## Map generation CLI

Entry point (either works after editable install):

```bash
python -m ml_optimal_search --help
python -m ml_optimal_search generate --help
# or: ml-optimal-search generate --help
```

### Sample commands (small maps)

```bash
# Random obstacles (planned densities include 0.10, 0.20, 0.30)
python -m ml_optimal_search generate --type random --width 16 --height 16 --seed 42 --density 0.20 --sample-pair --require-solvable

# Perfect maze (even sizes are reduced to the largest odd ≤ request; 16→15)
python -m ml_optimal_search generate --type maze --width 15 --height 15 --seed 7 --sample-pair --require-solvable

# Rooms and corridors
python -m ml_optimal_search generate --type rooms --width 24 --height 24 --seed 3 --num-rooms 5 --sample-pair --require-solvable
```

Planned research sizes **32×32** and **64×64** are supported the same way (mazes use 31×31 / 63×63 after odd-parity adjustment).

### Write a manifest (kept out of git by default)

```bash
mkdir artifacts
python -m ml_optimal_search generate --type maze --width 15 --height 15 --seed 7 --sample-pair --require-solvable --write-manifest artifacts/maze_s7.manifest.json
```

Re-running the same command yields **byte-identical** stdout and manifest content (no timestamps). Output directories such as `artifacts/` are gitignored.

### ASCII legend

```
Legend: '.' open  '#' blocked  'S' start  'G' goal  '*' start=goal
```

## Seeds and `map_id`

| Concept | Role |
| --- | --- |
| Layout `--seed` | Seeds a **local** `random.Random` for map carving/placement only |
| `--pair-seed` | Independent seed for start/goal sampling; if omitted, derived via SHA-256 from the layout seed (`derive_seed("pair", seed)`) |
| `map_id` | Stable ID: `{type}-w{W}h{H}-s{seed}-{sha256_12}` over canonical generator parameters (not Python’s salted `hash()`) |

Layout generation never silently regenerates maps until a path exists. Solvable start/goal pairs are optional (`--require-solvable`) with bounded attempts and recorded rejections.

Actual obstacle density is always recorded. Maze and room maps are **not** forced to match random-grid density targets.

## Generator summary

| Type | Behavior |
| --- | --- |
| `random` | Each cell blocked i.i.d. with probability `density` |
| `maze` | Perfect maze (DFS recursive backtracking); open cells form a tree; even dimensions → largest odd ≤ request |
| `rooms` | Non-overlapping rectangular rooms linked by L-shaped corridors along a spanning path of room centers (one connected open component) |

## Search conventions (Phase 1; unchanged)

| Topic | Choice |
| --- | --- |
| Coordinates | `(row, col)`; rows increase downward |
| Neighbors | North, East, South, West |
| Step cost | 1 per orthogonal move; blocked cells impassable |
| Heuristic | Manhattan distance |
| A\* ties | `(f, h, row, col)` — smaller first |
| GBFS ties | `(h, row, col)` — smaller first |
| Expansions | Non-stale dequeue **and** neighbor examination; **goal not counted** |
| No path | `found=False`, `path=None`, `cost=None` |

## Small Python example

```python
from ml_optimal_search import (
    generate_maze,
    sample_start_goal,
    bfs,
    astar,
    gbfs,
)

m = generate_maze(15, 15, seed=7)
pair = sample_start_goal(m.grid, pair_seed=7, require_solvable=True)
print(m.map_id, pair.start, pair.goal)
print(bfs(m.grid, pair.start, pair.goal).cost)
print(astar(m.grid, pair.start, pair.goal).cost)
print(gbfs(m.grid, pair.start, pair.goal).cost)  # may exceed optimal
```

## Known limitations (Phase 2)

- Random maps may be disconnected; use `--require-solvable` when sampling pairs, or filter later during dataset construction (Phase 3).
- Maze even-size requests shrink by one; recorded as `requested_*` vs actual `width`/`height`.
- Room placement may return fewer than `num_rooms` if the grid is crowded; connectivity still holds among placed rooms.
- No GUI or image exports—ASCII preview only.

## License

MIT — see [LICENSE](LICENSE).
