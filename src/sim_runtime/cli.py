"""Единая точка входа: train / bench / job / report / twin."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from g1_orchestrate import load_manifest, run_job

from .catalog import get_robot, list_robot_ids
from .report import build_index_html


def configure_stdio() -> None:
    """UTF-8 на Windows/CI — иначе --help с кириллицей падает на cp1252."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except (AttributeError, OSError, ValueError):
            pass


def _cmd_train(args: argparse.Namespace) -> int:
    from sim_runtime.catalog import is_simple_loco
    from sim_runtime.lab import TrainRequest, train_robot

    robot = get_robot(args.robot)
    if robot.id == "ant" or is_simple_loco(robot.id):
        try:
            import torch  # noqa: F401
        except ImportError:
            print("pip install -e '.[ppo]'", file=sys.stderr)
            return 2
        modes = {m.strip() for m in (args.view or "").split(",") if m.strip()}
        path = train_robot(
            TrainRequest(
                robot=robot.id,
                timesteps=args.timesteps,
                n_envs=args.envs,
                n_steps=256,
                lr=3e-4,
                seed=args.seed,
                out_dir=args.out,
                view_every=args.view_every,
                view_live="live" in modes,
            )
        )
        print(f"done robot={robot.id} checkpoint={path}")
        return 0
    if robot.id == "g1":
        algo = getattr(args, "algo", "ppo")
        if algo == "ppo":
            try:
                import torch  # noqa: F401
            except ImportError:
                print("pip install -e '.[ppo]'", file=sys.stderr)
                return 2
            from g1_train.ppo_g1 import G1PPOConfig, train_g1_ppo

            modes = {m.strip() for m in (args.view or "").split(",") if m.strip()}
            train_g1_ppo(
                G1PPOConfig(
                    total_timesteps=args.timesteps,
                    n_envs=args.envs,
                    seed=args.seed,
                    task=args.task,  # type: ignore[arg-type]
                    max_episode_steps=args.max_episode_steps,
                    log_dir=args.out,
                    checkpoint=args.out / "g1_ppo.pt",
                ),
                view_modes=modes,
                view_every=args.view_every,
            )
            print(f"done robot=g1 algo=ppo out={args.out}")
            return 0

        from g1_train.distributed import train_distributed
        from g1_train.reinforce import TrainConfig

        if args.workers > 1:
            train_distributed(
                TrainConfig(
                    total_env_steps=args.timesteps,
                    max_episode_steps=args.max_episode_steps,
                    seed=args.seed,
                    log_every=0,
                ),
                num_workers=args.workers,
                task=args.task,
                checkpoint_path=args.out / "g1_policy.npz",
            )
        else:
            from g1_train.reinforce import train_stand_balance

            train_stand_balance(
                TrainConfig(
                    total_env_steps=args.timesteps,
                    max_episode_steps=args.max_episode_steps,
                    seed=args.seed,
                ),
                checkpoint_path=args.out / "g1_policy.npz",
            )
        print(f"done robot=g1 out={args.out}")
        return 0
    return 2


def _cmd_bench(args: argparse.Namespace) -> int:
    if args.robot == "ant":
        from ant_env import AntWalkEnv
        import time
        import numpy as np

        env = AntWalkEnv()
        n = args.steps
        t0 = time.perf_counter()
        obs = env.reset()
        for _ in range(n):
            out = env.step(np.zeros(env.action_dim))
            obs = out.obs
            if out.terminated or out.truncated:
                obs = env.reset()
        wall = time.perf_counter() - t0
        print(f"ant sync steps={n} steps/s={n/wall:.1f}")
        return 0
    from g1_env import ScenarioConfig, run_benchmark, write_benchmark_json

    sc = ScenarioConfig(task=args.task, seed=args.seed)
    res = run_benchmark(total_steps=args.steps, n_envs_list=tuple(args.envs), scenario=sc)
    if args.out:
        write_benchmark_json(args.out, res)
    for r in res:
        print(f"g1 {r.mode} n={r.n_envs} {r.steps_per_second:.0f} steps/s")
    return 0


def _cmd_job(args: argparse.Namespace) -> int:
    manifest = load_manifest(args.manifest)
    result = run_job(manifest)
    print(f"job {result.mode} wall={result.wall_seconds:.2f}s -> {result.out_dir}")
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    path = build_index_html(out=args.out)
    print(f"report {path}")
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    from sim_runtime.policy_loader import load_policy

    policy = load_policy(args.policy, robot=args.robot)
    if args.robot == "ant":
        from ant_env import AntWalkEnv

        env = AntWalkEnv(max_episode_steps=args.steps)
        obs = env.reset(seed=args.seed)
        total = 0.0
        for _ in range(args.steps):
            act = policy(obs)
            out = env.step(act)
            total += out.reward
            obs = out.obs
            if out.terminated or out.truncated:
                obs = env.reset()
        print(f"return={total:.3f}")
        return 0

    from g1_env import G1Env, ScenarioConfig

    sc = ScenarioConfig(task="stand_balance", max_episode_steps=args.steps)
    env = G1Env(sc)
    obs = env.reset(seed=args.seed)
    total = 0.0
    for _ in range(args.steps):
        act = policy(obs)
        out = env.step(act)
        total += out.reward
        obs = out.obs
        if out.terminated or out.truncated:
            obs = env.reset(seed=args.seed)
    print(f"return={total:.3f}")
    return 0


def _cmd_twin(args: argparse.Namespace) -> int:
    if args.robot == "ant":
        from ant_twin import compare_ant_log

        report = compare_ant_log(args.log, out_json=args.out)
        print(f"trajectories_close={report.get('trajectories_close')}")
        return 0
    from g1_sim import load_scene
    from g1_twin import compare_run_to_model, load_run, write_report

    model, _ = load_scene()
    recorded = load_run(args.log)
    _pred, _metrics, rep = compare_run_to_model(model, recorded, log_path=str(args.log))
    out = args.out or Path(args.log).with_suffix(".twin.json")
    write_report(rep, out)
    print(f"wrote {out}")
    return 0


def _cmd_ui(_args: argparse.Namespace) -> int:
    from sim_runtime.ui import run_ui

    return run_ui()


def build_parser() -> argparse.ArgumentParser:
    # Help text ASCII-safe: GitHub Actions Windows console is often cp1252.
    robots = tuple(list_robot_ids())
    p = argparse.ArgumentParser(prog="sim-runtime", description="Sim Lab runtime CLI (Ant/loco/G1).")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("ui", help="Sim Lab GUI window")

    train = sub.add_parser("train", help="train PPO (ant/loco) or G1 PPO/REINFORCE")
    train.add_argument("--robot", choices=robots, default="ant")
    train.add_argument("--timesteps", type=int, default=50_000)
    train.add_argument("--envs", type=int, default=8)
    train.add_argument("--workers", type=int, default=1)
    train.add_argument("--task", default="stand_balance", choices=("stand_balance", "avoid_obstacles"))
    train.add_argument("--algo", default="ppo", choices=("ppo", "reinforce"))
    train.add_argument("--max-episode-steps", type=int, default=100)
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--out", type=Path, default=Path("train_out"))
    train.add_argument("--view", default="")
    train.add_argument("--view-every", type=int, default=0)

    bench = sub.add_parser("bench", help="throughput benchmark")
    bench.add_argument("--robot", choices=robots, default="g1")
    bench.add_argument("--steps", type=int, default=80)
    bench.add_argument("--envs", type=int, nargs="+", default=[2, 4])
    bench.add_argument("--task", default="stand_balance")
    bench.add_argument("--seed", type=int, default=0)
    bench.add_argument("--out", type=Path, default=None)

    job = sub.add_parser("job", help="run g1_orchestrate manifest")
    job.add_argument("manifest", type=Path)

    report = sub.add_parser("report", help="build HTML artifact index")
    report.add_argument("--out", type=Path, default=Path("reports"))

    ev = sub.add_parser("eval", help="headless policy eval (.pt/.npz/.onnx/.py)")
    ev.add_argument("--robot", choices=robots, default="ant")
    ev.add_argument("--policy", type=Path, required=True)
    ev.add_argument("--steps", type=int, default=500)
    ev.add_argument("--seed", type=int, default=0)

    twin = sub.add_parser("twin", help="replay report from RunLog")
    twin.add_argument("--robot", choices=robots, default="g1")
    twin.add_argument("--log", type=Path, required=True)
    twin.add_argument("--out", type=Path, default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    configure_stdio()
    args = build_parser().parse_args(argv)
    handlers = {
        "ui": _cmd_ui,
        "train": _cmd_train,
        "bench": _cmd_bench,
        "job": _cmd_job,
        "report": _cmd_report,
        "eval": _cmd_eval,
        "twin": _cmd_twin,
    }
    return handlers[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())