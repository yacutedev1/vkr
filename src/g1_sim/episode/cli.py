"""CLI короткого эпизода: запись журнала и replay с диска."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from g1_sim.episode import run_episode
from g1_sim.sim import load_scene
from g1_task import StandBalance, TaskContract
from g1_twin import (
    compare_run_to_model,
    format_text_report,
    load_run,
    save_run,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="g1-episode",
        description=(
            "Короткий эпизод G1: reset → наблюдение → open-loop действие → "
            "шаг → RunLog на диск. Опционально MVP StandBalance (награда/падение). "
            "Replay из NPZ."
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
        "--task",
        choices=("none", "stand_balance"),
        default="none",
        help="none: только max_steps; stand_balance: награда и done по падению",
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
        replayed, metrics, report = compare_run_to_model(
            model,
            run,
            log_path=str(args.log),
        )
        print(f"loaded={args.log}")
        print(f"n_steps={run.n_steps}")
        print(f"nu={run.nu}")
        print(f"time={replayed.times[-1] if replayed.n_steps else 0.0}")
        if args.check:
            print(format_text_report(report))
            print(f"trajectories_close={report['trajectories_close']}")
            print(metrics.summary_line())
            return 0 if report["trajectories_close"] else 1
        return 0

    contract = TaskContract(model)
    task = StandBalance(model, contract=contract) if args.task == "stand_balance" else None
    result = run_episode(
        model,
        data,
        contract,
        max_steps=args.steps,
        policy=args.policy,
        task=task,
        task_name=args.task,
    )
    path = save_run(args.log, result.run)
    print(f"saved={path}")
    print(f"n_steps={result.steps}")
    print(f"nq={result.run.nq}")
    print(f"nv={result.run.nv}")
    print(f"nu={result.run.nu}")
    print(f"policy={args.policy}")
    print(f"task={result.task}")
    print(f"status={result.status}")
    print(f"return={result.episode_return:.4f}")
    print(f"time={result.run.times[-1] if result.steps else 0.0}")
    return 0
