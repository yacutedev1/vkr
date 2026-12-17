"""CLI демонстрационного CPU-обучения StandBalance."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .policy import MlpPolicy
from .reinforce import (
    TrainConfig,
    eval_avoid_obstacles,
    eval_stand_balance,
    train_avoid_obstacles,
    train_stand_balance,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="g1-train",
        description=(
            "Демонстрационный CPU-trainer (REINFORCE + baseline, numpy MLP) "
            "для StandBalance. Не SOTA: короткий smoke / показ для ВКР. "
            "Без Warp/GPU/torch."
        ),
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=500,
        help="бюджет env-шагов обучения (по умолчанию 500, smoke)",
    )
    parser.add_argument(
        "--max-episode-steps",
        type=int,
        default=100,
        dest="max_episode_steps",
        help="лимит шагов одного эпизода",
    )
    parser.add_argument(
        "--out",
        "-o",
        type=Path,
        default=Path("stand_balance_policy.npz"),
        help="путь к чекпоинту .npz",
    )
    parser.add_argument(
        "--hidden",
        type=int,
        default=64,
        help="ширина скрытого слоя MLP",
    )
    parser.add_argument(
        "--action-scale",
        type=float,
        default=10.0,
        dest="action_scale",
        help="масштаб tanh(mean) для torque ctrl",
    )
    parser.add_argument(
        "--lr-actor",
        type=float,
        default=3e-3,
        dest="lr_actor",
    )
    parser.add_argument(
        "--lr-critic",
        type=float,
        default=1e-2,
        dest="lr_critic",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=0.99,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--eval",
        type=Path,
        default=None,
        help="вместо обучения: загрузить чекпоинт и прогнать один эпизод",
    )
    parser.add_argument(
        "--eval-steps",
        type=int,
        default=200,
        dest="eval_steps",
        help="max_steps при --eval",
    )
    parser.add_argument(
        "--task",
        choices=("stand_balance", "avoid_obstacles"),
        default="stand_balance",
        help="задача обучения: стойка или обход",
    )
    parser.add_argument(
        "--eval-task",
        choices=("stand_balance", "avoid_obstacles"),
        default=None,
        dest="eval_task",
        help="задача при --eval (по умолчанию = --task)",
    )
    parser.add_argument(
        "--goal-x",
        type=float,
        default=2.0,
        dest="goal_x",
        help="цель X для avoid_obstacles",
    )
    parser.add_argument(
        "--goal-y",
        type=float,
        default=0.0,
        dest="goal_y",
        help="цель Y для avoid_obstacles",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    eval_task = args.eval_task or args.task
    goal_xy = (float(args.goal_x), float(args.goal_y))

    if args.eval is not None:
        policy, meta = MlpPolicy.load(args.eval)
        if eval_task == "avoid_obstacles":
            ep_return, status, steps = eval_avoid_obstacles(
                policy,
                max_steps=args.eval_steps,
                deterministic=True,
                goal_xy=goal_xy,
            )
        else:
            ep_return, status, steps = eval_stand_balance(
                policy, max_steps=args.eval_steps, deterministic=True
            )
        print(f"checkpoint={args.eval}")
        print(f"format={meta.get('format')}")
        print(f"task={eval_task}")
        print(f"status={status}")
        print(f"steps={steps}")
        print(f"return={ep_return:.4f}")
        return 0

    if args.steps < 0:
        print("steps must be >= 0", file=sys.stderr)
        return 2

    cfg = TrainConfig(
        total_env_steps=args.steps,
        max_episode_steps=args.max_episode_steps,
        gamma=args.gamma,
        lr_actor=args.lr_actor,
        lr_critic=args.lr_critic,
        hidden=args.hidden,
        action_scale=args.action_scale,
        seed=args.seed,
    )
    if args.task == "avoid_obstacles":
        out = args.out
        if out == Path("stand_balance_policy.npz"):
            out = Path("avoid_obstacles_policy.npz")
        result = train_avoid_obstacles(
            cfg, checkpoint_path=out, goal_xy=goal_xy
        )
    else:
        result = train_stand_balance(cfg, checkpoint_path=args.out)
    print(f"task={args.task}")
    print(f"saved={result.checkpoint}")
    print(f"episodes={result.episodes}")
    print(f"env_steps={result.env_steps}")
    print(f"mean_return={result.mean_return:.4f}")
    print(f"last_return={result.last_return:.4f}")
    print(f"last_status={result.last_status}")
    print("note=demo trainer (REINFORCE+baseline), not SOTA")
    return 0


if __name__ == "__main__":
    sys.exit(main())
