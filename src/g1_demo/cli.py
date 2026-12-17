"""CLI визуального демо G1."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="g1-demo",
        description=(
            "Визуальное демо Unitree G1 29 DOF: MuJoCo viewer / панель управления, "
            "Start/Pause/Reset, RunLog NPZ, replay. Без ROS/Warp/RL."
        ),
    )
    parser.add_argument(
        "--mode",
        choices=("native", "embedded", "snapshot"),
        default="native",
        help=(
            "native: mujoco.viewer + панель; "
            "embedded: одно окно dearpygui с кадром; "
            "snapshot: offscreen PNG без GUI"
        ),
    )
    parser.add_argument(
        "--no-panel",
        action="store_true",
        help="для --mode native: только viewer и горячие клавиши",
    )
    parser.add_argument(
        "--log",
        type=Path,
        default=Path("demo_run.npz"),
        help="путь к NPZ RunLog",
    )
    parser.add_argument(
        "--policy",
        choices=("zeros", "hold"),
        default="zeros",
        help="open-loop политика",
    )
    parser.add_argument(
        "--task",
        choices=("none", "stand_balance"),
        default="none",
        help="MVP-задача: none или stand_balance (награда/падение в UI)",
    )
    parser.add_argument(
        "--run-mode",
        choices=("continuous", "steps"),
        default="continuous",
        dest="run_mode",
        help="continuous или фиксированное число шагов",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=100,
        help="steps_target при --run-mode steps",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=Path("g1_demo_snapshot.png"),
        help="путь PNG для --mode snapshot",
    )
    parser.add_argument(
        "--snapshot-steps",
        type=int,
        default=0,
        help="сколько mj_step перед snapshot",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.mode == "snapshot":
        from g1_demo.snapshot import render_snapshot

        path = render_snapshot(args.output, steps=args.snapshot_steps)
        print(f"saved={path}")
        return 0

    if args.mode == "embedded":
        from g1_demo.panel import run_embedded_app

        return run_embedded_app(
            log_path=args.log,
            policy=args.policy,
            mode=args.run_mode,
            task=args.task,
            steps_target=args.steps,
        )

    from g1_demo.viewer import run_native_viewer

    return run_native_viewer(
        log_path=args.log,
        policy=args.policy,
        mode=args.run_mode,
        task=args.task,
        steps_target=args.steps,
        panel=not args.no_panel,
    )


if __name__ == "__main__":
    sys.exit(main())
