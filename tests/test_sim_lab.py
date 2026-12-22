"""Sim Lab adapters: short Ant/G1 PPO train without GUI."""

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from sim_runtime.lab import TrainRequest, checkpoint_path, train_robot, watch_robot


def test_train_ant_lab(tmp_path: Path):
    out = tmp_path / "ant"
    path = train_robot(
        TrainRequest(
            robot="ant",
            timesteps=512,
            n_envs=1,
            n_steps=64,
            lr=3e-4,
            seed=0,
            out_dir=out,
        )
    )
    assert path == checkpoint_path("ant", out)
    assert path.is_file()
    assert (out / "train_log.txt").is_file()


def test_train_g1_lab(tmp_path: Path):
    out = tmp_path / "g1"
    path = train_robot(
        TrainRequest(
            robot="g1",
            timesteps=256,
            n_envs=1,
            n_steps=32,
            lr=3e-4,
            seed=0,
            out_dir=out,
            g1_task="stand_balance",
        )
    )
    assert path == checkpoint_path("g1", out)
    assert path.is_file()
    assert (out / "train_log.txt").is_file()


def test_watch_missing_checkpoint(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        watch_robot("ant", tmp_path / "missing.pt")
