"""CLI деплоя: политика в CPU-симуляции по контракту."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from g1_deploy.runner import run_policy_in_sim
from g1_deploy.sim_transport import SimCpuTransport


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="g1-deploy", description="Deploy stub: политика → sim CPU → RunLog")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_contract = sub.add_parser("contract", help="Показать DeployContract для симуляции")
    p_run = sub.add_parser("run", help="Прогнать чекпоинт в CPU MuJoCo")
    p_run.add_argument("checkpoint", type=Path)
    p_run.add_argument("-o", "--log", type=Path, default=Path("artifacts/deploy_run.npz"))
    p_run.add_argument("--steps", type=int, default=400)
    p_run.add_argument("--stochastic", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "contract":
        t = SimCpuTransport()
        try:
            print(t.contract.describe())
        finally:
            t.close()
        return 0

    if args.cmd == "run":
        result = run_policy_in_sim(
            args.checkpoint,
            args.log,
            max_steps=args.steps,
            deterministic=not args.stochastic,
        )
        print(
            json.dumps(
                {
                    "log": str(result.log_path),
                    "steps": result.steps,
                    "stop_reason": result.stop_reason,
                    "episode_return": result.episode_return,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    raise RuntimeError(f"unknown cmd {args.cmd!r}")


if __name__ == "__main__":
    raise SystemExit(main())