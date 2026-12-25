"""CLI: PPO train и CPU-eval."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from g1_rl.campaign import refresh_stage2_campaign, train_seeds
from g1_rl.cpu_eval import eval_policy_cpu
from g1_rl.ppo import PpoConfig, train_ppo
from g1_twin.gates import run_gates, write_gate_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="g1-rl", description="PPO (Warp) + CPU eval для StandBalance")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_train = sub.add_parser("train", help="Обучение PPO на StandBalanceVecEnv")
    p_train.add_argument("--steps", type=int, default=50_000, help="Целевое число шагов среды")
    p_train.add_argument("--nworld", type=int, default=16)
    p_train.add_argument("--rollout", type=int, default=128)
    p_train.add_argument("--max-episode-steps", type=int, default=400)
    p_train.add_argument("--seed", type=int, default=0)
    p_train.add_argument(
        "-o",
        "--out",
        type=Path,
        default=Path("artifacts/ppo_stand_balance.pt"),
    )

    p_eval = sub.add_parser("eval-cpu", help="Прогон чекпоинта на CPU MuJoCo")
    p_eval.add_argument("checkpoint", type=Path)
    p_eval.add_argument("--episodes", type=int, default=5)
    p_eval.add_argument("--max-steps", type=int, default=400)
    p_eval.add_argument("--seed", type=int, default=0)

    p_campaign = sub.add_parser("train-seeds", help="PPO на сидах 0,1,2 + CPU-eval + сводка")
    p_campaign.add_argument("--seeds", type=str, default="0,1,2")
    p_campaign.add_argument("--steps", type=int, default=50_000)
    p_campaign.add_argument("--nworld", type=int, default=16)
    p_campaign.add_argument("--artifacts", type=Path, default=Path("artifacts"))

    p_refresh = sub.add_parser("refresh-campaign", help="CPU-eval по существующим чекпоинтам")
    p_refresh.add_argument("--seeds", type=str, default="0,1,2")
    p_refresh.add_argument("--artifacts", type=Path, default=Path("artifacts"))

    p_gate = sub.add_parser("gate", help="Ворота этапа 3 для чекпоинта")
    p_gate.add_argument("checkpoint", type=Path)
    p_gate.add_argument("-o", "--out", type=Path, default=Path("artifacts/gate_report.json"))
    p_gate.add_argument("--artifacts", type=Path, default=Path("artifacts"))

    args = parser.parse_args(argv)
    if args.cmd == "train":
        result = train_ppo(
            PpoConfig(
                total_env_steps=args.steps,
                nworld=args.nworld,
                rollout_steps=args.rollout,
                max_episode_steps=args.max_episode_steps,
                seed=args.seed,
                checkpoint_path=args.out,
            )
        )
        print(json.dumps({"checkpoint": str(result.checkpoint), "env_steps": result.env_steps}, indent=2))
        return 0

    if args.cmd == "eval-cpu":
        result = eval_policy_cpu(
            args.checkpoint,
            episodes=args.episodes,
            max_steps=args.max_steps,
            seed=args.seed,
        )
        print(
            json.dumps(
                {
                    "mean_return": result.mean_return,
                    "success_rate": result.success_rate,
                    "statuses": list(result.statuses),
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    if args.cmd == "refresh-campaign":
        seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
        summary = refresh_stage2_campaign(seeds, artifacts_dir=args.artifacts)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "train-seeds":
        seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
        summary = train_seeds(
            seeds,
            artifacts_dir=args.artifacts,
            total_env_steps=args.steps,
            nworld=args.nworld,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "gate":
        report = run_gates(args.checkpoint, artifacts_dir=args.artifacts)
        write_gate_report(args.out, report)
        print(json.dumps({"overall_pass": report.overall_pass, "out": str(args.out)}, indent=2))
        return 0

    raise RuntimeError(f"unknown cmd {args.cmd!r}")


if __name__ == "__main__":
    raise SystemExit(main())