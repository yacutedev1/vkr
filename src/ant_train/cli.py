"""CLI: ant-train (PPO + графики + viewer)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ant_assets.runtime import is_frozen
from ant_env import ACTION_DIM, OBSERVATION_DIM

from .train import PPOConfig, train_ppo
from .viewer import watch_checkpoint


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ant-train",
        description="Ant locomotion PPO (PyTorch). В exe без аргументов — режим --demo.",
    )
    p.add_argument(
        "--demo",
        action="store_true",
        help="короткое обучение (1 среда) и просмотр; удобно при двойном клике по exe",
    )
    p.add_argument("--timesteps", type=int, default=100_000)
    # В frozen на Windows subprocess vector env (spawn) ломает PyInstaller → по умолчанию 1.
    p.add_argument("--envs", type=int, default=1 if is_frozen() else 8)
    p.add_argument("--steps-per-rollout", type=int, default=256, dest="n_steps")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("ant_train_out"))
    p.add_argument(
        "--view",
        type=str,
        default="",
        help="live,best или пусто — без окна",
    )
    p.add_argument(
        "--view-every",
        type=int,
        default=0,
        help="каждые N обновлений PPO открывать viewer (0=выкл)",
    )
    p.add_argument(
        "--watch",
        type=Path,
        default=None,
        help="только просмотр чекпоинта .pt",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    try:
        import torch  # noqa: F401
    except ImportError:
        print("install torch: pip install -e '.[ppo]'", file=sys.stderr)
        return 2

    args = build_parser().parse_args(argv)

    if args.demo:
        print(
            "Ant demo: короткое обучение PPO (1 среда), затем MuJoCo viewer.\n"
            "Закройте окно viewer или дождитесь конца эпизода.\n"
            "Полное обучение: ant_train.exe --timesteps 100000 --out ant_train_out\n"
        )
        out = Path("ant_train_out")
        cfg = PPOConfig(
            total_timesteps=8_000,
            n_envs=1,
            n_steps=128,
            n_epochs=2,
            seed=args.seed,
            log_dir=out,
            checkpoint=out / "ant_ppo.pt",
        )
        path = train_ppo(cfg, view_modes=set(), view_every=0)
        print(f"demo checkpoint={path}")
        watch_checkpoint(str(path), obs_dim=OBSERVATION_DIM, act_dim=ACTION_DIM)
        return 0

    if args.watch is not None:
        watch_checkpoint(
            str(args.watch),
            obs_dim=OBSERVATION_DIM,
            act_dim=ACTION_DIM,
        )
        return 0

    modes = {m.strip() for m in args.view.split(",") if m.strip()}
    n_envs = max(1, args.envs)
    if is_frozen() and n_envs > 1:
        print(
            "Предупреждение: в exe vector env (--envs > 1) на Windows нестабилен; "
            "использую --envs 1.",
            file=sys.stderr,
        )
        n_envs = 1
    cfg = PPOConfig(
        total_timesteps=args.timesteps,
        n_envs=n_envs,
        n_steps=args.n_steps,
        seed=args.seed,
        log_dir=args.out,
        checkpoint=args.out / "ant_ppo.pt",
    )
    path = train_ppo(cfg, view_modes=modes, view_every=args.view_every)
    print(f"checkpoint={path}")
    print(f"curve={args.out / 'learning_curve.svg'}")
    print(f"log={args.out / 'train_log.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())