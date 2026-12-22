"""CLI: ant-train (PPO + графики + viewer + панель)."""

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
        description=(
            "Ant locomotion PPO (PyTorch). "
            "В exe без аргументов — панель управления (--panel)."
        ),
    )
    p.add_argument(
        "--panel",
        action="store_true",
        help="окно управления: параметры, обучение, live viewer, просмотр",
    )
    p.add_argument(
        "--demo",
        action="store_true",
        help="короткое обучение (1 среда) и просмотр без панели",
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

    if args.panel:
        from ant_train.panel import run_panel

        return run_panel()

    if args.demo:
        print(
            "Ant demo: короткое обучение PPO (1 среда), затем MuJoCo viewer.\n"
            "Или панель: ant_train.exe --panel\n"
        )
        out = Path("ant_train_out")
        cfg = PPOConfig(
            total_timesteps=8_000,
            n_envs=1,
            n_steps=128,
            n_epochs=2,
            lr=args.lr,
            seed=args.seed,
            log_dir=out,
            checkpoint=out / "ant_ppo.pt",
        )
        path = train_ppo(cfg, view_modes=set(), view_every=0)
        print(f"demo checkpoint={path}")
        watch_checkpoint(str(path), obs_dim=OBSERVATION_DIM, act_dim=ACTION_DIM)
        return 0

    if args.watch is not None:
        ckpt = Path(args.watch)
        if not ckpt.is_file():
            print(
                f"Чекпоинт не найден: {ckpt}\n"
                "Сначала обучите, например:\n"
                "  ant_train.exe --panel\n"
                "  или: ant_train.exe --timesteps 20000 --out ant_train_out --view live --view-every 5\n"
                f"затем: ant_train.exe --watch {ckpt}",
                file=sys.stderr,
            )
            return 1
        watch_checkpoint(
            str(ckpt),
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
        lr=args.lr,
        seed=args.seed,
        log_dir=args.out,
        checkpoint=args.out / "ant_ppo.pt",
    )
    path = train_ppo(cfg, view_modes=modes, view_every=args.view_every)
    print(f"checkpoint={path}")
    print(f"curve={args.out / 'learning_curve.svg'}")
    print(f"log_csv={args.out / 'train_log.csv'}")
    print(f"log_txt={args.out / 'train_log.txt'}")
    print(f"report={args.out / 'train_report.txt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
