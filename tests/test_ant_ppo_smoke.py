"""Headless smoke (no viewer)."""

import os
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from ant_train.train import PPOConfig, train_ppo


def test_ant_ppo_short(tmp_path: Path):
    # Subprocess vector env + MuJoCo is fragile on headless CI; keep smoke in-process.
    n_envs = 1 if os.environ.get("GITHUB_ACTIONS") == "true" else 2
    cfg = PPOConfig(
        total_timesteps=2048,
        n_envs=n_envs,
        n_steps=64,
        n_epochs=2,
        batch_size=128,
        hidden=64,
        log_dir=tmp_path,
        checkpoint=tmp_path / "ant.pt",
    )
    path = train_ppo(cfg, view_modes=set(), view_every=0)
    assert path.is_file()
    assert (tmp_path / "learning_curve.svg").is_file()