"""Command-line interface for map generation and inspection."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from ml_optimal_search.maps.maze import generate_maze
from ml_optimal_search.maps.random_obstacles import DEFAULT_DENSITIES, generate_random_obstacles
from ml_optimal_search.maps.render import LEGEND, render_grid
from ml_optimal_search.maps.rooms import generate_rooms
from ml_optimal_search.maps.sampling import PairSamplingError, sample_start_goal
from ml_optimal_search.maps.types import GeneratedMap, derive_seed

MAP_TYPES = ("random", "maze", "rooms")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m ml_optimal_search",
        description=(
            "Adaptive heuristic search research utilities. "
            "Phase 2: reproducible grid map generation and start/goal sampling."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser(
        "generate",
        help="Generate a seeded map, print an ASCII preview, optionally write a JSON manifest",
    )
    gen.add_argument(
        "--type",
        dest="map_type",
        required=True,
        choices=MAP_TYPES,
        help="Map generator type",
    )
    gen.add_argument("--width", type=int, required=True, help="Requested grid width")
    gen.add_argument("--height", type=int, required=True, help="Requested grid height")
    gen.add_argument("--seed", type=int, required=True, help="Layout seed (local RNG)")
    gen.add_argument(
        "--density",
        type=float,
        default=0.20,
        help=f"Obstacle probability for type=random (planned levels: {list(DEFAULT_DENSITIES)})",
    )
    gen.add_argument("--num-rooms", type=int, default=6, help="Target rooms for type=rooms")
    gen.add_argument("--min-room-size", type=int, default=3, help="Min room side for type=rooms")
    gen.add_argument("--max-room-size", type=int, default=7, help="Max room side for type=rooms")
    gen.add_argument(
        "--pair-seed",
        type=int,
        default=None,
        help="Start/goal sampling seed (default: derived from --seed)",
    )
    gen.add_argument(
        "--sample-pair",
        action="store_true",
        help="Sample a distinct start/goal pair and mark S/G on the ASCII preview",
    )
    gen.add_argument(
        "--require-solvable",
        action="store_true",
        help="With --sample-pair, require a BFS-reachable pair (bounded attempts)",
    )
    gen.add_argument(
        "--max-pair-attempts",
        type=int,
        default=100,
        help="Max attempts for --require-solvable (default: 100)",
    )
    gen.add_argument(
        "--write-manifest",
        type=Path,
        default=None,
        help="Write a JSON manifest (and optional pair fields) to this path",
    )
    gen.add_argument(
        "--no-ascii",
        action="store_true",
        help="Suppress ASCII grid preview (manifest/metadata still printed)",
    )
    return parser


def _generate(args: argparse.Namespace) -> GeneratedMap:
    if args.map_type == "random":
        return generate_random_obstacles(
            args.width, args.height, args.seed, density=args.density
        )
    if args.map_type == "maze":
        return generate_maze(args.width, args.height, args.seed)
    if args.map_type == "rooms":
        return generate_rooms(
            args.width,
            args.height,
            args.seed,
            num_rooms=args.num_rooms,
            min_room_size=args.min_room_size,
            max_room_size=args.max_room_size,
        )
    raise ValueError(f"unknown map type: {args.map_type}")


def _manifest_payload(
    generated: GeneratedMap,
    *,
    pair: dict[str, Any] | None,
) -> dict[str, Any]:
    payload = generated.to_manifest_dict()
    if pair is not None:
        payload["pair"] = pair
    return payload


def run_generate(args: argparse.Namespace, *, file=sys.stdout) -> int:
    generated = _generate(args)

    pair_info: dict[str, Any] | None = None
    start = goal = None
    if args.sample_pair:
        pair_seed = (
            args.pair_seed
            if args.pair_seed is not None
            else derive_seed("pair", args.seed)
        )
        try:
            sampled = sample_start_goal(
                generated.grid,
                pair_seed,
                require_solvable=args.require_solvable,
                max_attempts=args.max_pair_attempts,
            )
        except PairSamplingError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        start, goal = sampled.start, sampled.goal
        pair_info = {
            "pair_seed": sampled.pair_seed,
            "start": list(sampled.start),
            "goal": list(sampled.goal),
            "require_solvable": sampled.require_solvable,
            "attempts": sampled.attempts,
            "rejections": sampled.rejections,
            "solvable": sampled.solvable,
        }

    meta = _manifest_payload(generated, pair=pair_info)
    print(json.dumps(meta, indent=2, sort_keys=True), file=file)
    print(file=file)
    print(LEGEND, file=file)
    if not args.no_ascii:
        print(render_grid(generated.grid, start=start, goal=goal), file=file)

    if args.write_manifest is not None:
        args.write_manifest.parent.mkdir(parents=True, exist_ok=True)
        args.write_manifest.write_text(
            json.dumps(meta, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(f"\nWrote manifest: {args.write_manifest}", file=file)

    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "generate":
        try:
            return run_generate(args)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
