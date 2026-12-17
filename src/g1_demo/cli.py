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
            "Start/Pause/Restart, RunLog NPZ, replay, загрузка MLP-политики. "
            "Без ROS/Warp."
        ),
    )
    parser.add_argument(
        "--mode",
        choices=("native", "embedded", "snapshot", "eval"),
        default="native",
        help=(
            "native: mujoco.viewer + панель; "
            "embedded: одно окно dearpygui с кадром; "
            "snapshot: offscreen PNG без GUI; "
            "eval: headless прогон политики, печать return"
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
        choices=("zeros", "hold", "mlp"),
        default="zeros",
        help="zeros/hold open-loop или mlp (нужен --checkpoint)",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="чекпоинт g1_train (.npz); включает policy=mlp",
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
        help="steps_target при --run-mode steps / --mode eval",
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

    if args.checkpoint is not None and args.policy == "zeros":
        args.policy = "mlp"
    if args.policy == "mlp" and args.checkpoint is None:
        print("policy=mlp requires --checkpoint", file=sys.stderr)
        return 2

    if args.mode == "snapshot":
        from g1_demo.snapshot import render_snapshot

        path = render_snapshot(args.output, steps=args.snapshot_steps)
        print(f"saved={path}")
        return 0

    if args.mode == "eval":
        from g1_demo.controller import DemoController

        task = args.task if args.task != "none" else "stand_balance"
        ctrl = DemoController(
            log_path=args.log,
            policy="zeros",
            mode="steps",
            task=task,
            steps_target=args.steps,
        )
        ctrl.load()
        if args.checkpoint is not None:
            ctrl.load_checkpoint(args.checkpoint)
        elif args.policy == "hold":
            ctrl.set_policy("hold")
        st = ctrl.run_eval(max_steps=args.steps)
        print(f"task={st.task}")
        print(f"policy={st.policy}")
        if st.checkpoint_path:
            print(f"checkpoint={st.checkpoint_path}")
        print(f"status={st.episode_status}")
        print(f"steps={st.steps_done}")
        print(f"return={st.episode_return:.4f}")
        print(f"upright={st.upright:.4f}")
        print(f"height={st.height:.4f}")
        return 0

    if args.mode == "embedded":
        from g1_demo.panel import run_embedded_app

        return run_embedded_app(
            log_path=args.log,
            policy=args.policy,
            mode=args.run_mode,
            task=args.task,
            steps_target=args.steps,
            checkpoint_path=args.checkpoint,
        )

    from g1_demo.viewer import run_native_viewer

    return run_native_viewer(
        log_path=args.log,
        policy=args.policy,
        mode=args.run_mode,
        task=args.task,
        steps_target=args.steps,
        panel=not args.no_panel,
        checkpoint_path=args.checkpoint,
    )


if __name__ == "__main__":
    sys.exit(main())
