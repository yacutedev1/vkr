"""CLI короткого эпизода: запись журнала и replay с диска."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from g1_sim.episode import run_episode
from g1_sim.sim import load_scene
from g1_task import TaskContract
from g1_twin import load_run, replay_run, save_run, trajectories_close


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="g1-episode",
        description=(
            "Короткий эпизод G1: reset → наблюдение → open-loop действие → "
            "шаг → RunLog на диск. Replay из NPZ."
        ),
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=10,
        help="max_steps эпизода / критерий конца (по умолчанию 10)",
    )
    parser.add_argument(
        "--log",
        type=Path,
        default=Path("run.npz"),
        help="путь к NPZ-журналу (запись или источник replay)",
    )
    parser.add_argument(
        "--policy",
        choices=("zeros", "hold"),
        default="zeros",
        help="open-loop: нули ctrl или hold текущего ctrl после reset",
    )
    parser.add_argument(
        "--replay",
        action="store_true",
        help="загрузить --log и повторить прогон на свежем MjData",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="с --replay: сверить replay с загруженным журналом",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.steps < 0:
        print("steps must be >= 0", file=sys.stderr)
        return 2

    model, data = load_scene()

    if args.replay:
        run = load_run(args.log)
        replayed = replay_run(model, run)
        print(f"loaded={args.log}")
        print(f"n_steps={run.n_steps}")
        print(f"nu={run.nu}")
        print(f"time={replayed.times[-1] if replayed.n_steps else 0.0}")
        if args.check:
            ok = trajectories_close(run, replayed)
            print(f"trajectories_close={ok}")
            return 0 if ok else 1
        return 0

    contract = TaskContract(model)
    run = run_episode(
        model,
        data,
        contract,
        max_steps=args.steps,
        policy=args.policy,
    )
    path = save_run(args.log, run)
    print(f"saved={path}")
    print(f"n_steps={run.n_steps}")
    print(f"nq={run.nq}")
    print(f"nv={run.nv}")
    print(f"nu={run.nu}")
    print(f"policy={args.policy}")
    print(f"time={run.times[-1] if run.n_steps else 0.0}")
    return 0
