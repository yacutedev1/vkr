"""CLI: бенчмарк vector env (`g1-env-bench`)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .benchmark import run_benchmark, write_benchmark_json
from .scenario import ScenarioConfig


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="g1-env-bench",
        description="Throughput MuJoCo: sync vs SubprocVectorEnv на одном компьютере.",
    )
    p.add_argument("--steps", type=int, default=120, help="шагов в sync-режиме")
    p.add_argument(
        "--envs",
        type=str,
        default="2,4",
        help="список n_envs для vector (через запятую), минимум 2",
    )
    p.add_argument("--task", choices=("stand_balance", "avoid_obstacles"), default="stand_balance")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("-o", "--out", type=Path, default=None, help="benchmark.json")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.steps < 1:
        print("steps must be >= 1", file=sys.stderr)
        return 2
    n_list: list[int] = []
    for part in args.envs.split(","):
        part = part.strip()
        if part:
            n_list.append(int(part))
    scenario = ScenarioConfig(task=args.task, seed=args.seed, max_episode_steps=50_000)
    results = run_benchmark(
        total_steps=args.steps,
        n_envs_list=tuple(n_list) if n_list else (2, 4),
        scenario=scenario,
    )
    for r in results:
        print(
            f"mode={r.mode} n_envs={r.n_envs} steps={r.total_steps} "
            f"wall={r.wall_seconds:.3f}s throughput={r.steps_per_second:.1f} steps/s"
        )
    if args.out is not None:
        out = Path(args.out)
        write_benchmark_json(out, results)
        print(f"wrote {out}")
        try:
            from .plot_benchmark import write_benchmark_svg

            svg = out.with_suffix(".svg")
            write_benchmark_svg(
                svg,
                results,
                title=f"Throughput: {args.task} (steps/s)",
            )
            print(f"wrote {svg}")
        except Exception as exc:
            print(f"note: svg plot skipped: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())