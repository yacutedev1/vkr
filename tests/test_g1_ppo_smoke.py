from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from g1_train.ppo_g1 import G1PPOConfig, train_g1_ppo
from g1_train.ppo_policy import G1PpoPolicy
from sim_runtime.policy_loader import load_policy


def test_g1_ppo_short(tmp_path: Path):
    ckpt = tmp_path / "g1.pt"
    path = train_g1_ppo(
        G1PPOConfig(
            total_timesteps=256,
            n_envs=1,
            n_steps=32,
            n_epochs=1,
            max_episode_steps=40,
            hidden=32,
            log_dir=tmp_path,
            checkpoint=ckpt,
        )
    )
    assert path.is_file()
    pol, meta = G1PpoPolicy.load(path)
    import numpy as np
    from g1_task import OBSERVATION_DIM

    obs = np.zeros(OBSERVATION_DIM)
    act, _, _ = pol.act(obs)
    assert act.shape == (29,)
    assert meta["format"] == "g1_ppo_pt"


def test_policy_loader_g1_pt(tmp_path: Path):
    train_g1_ppo(
        G1PPOConfig(
            total_timesteps=128,
            n_envs=1,
            n_steps=16,
            n_epochs=1,
            max_episode_steps=30,
            hidden=32,
            log_dir=tmp_path,
            checkpoint=tmp_path / "p.pt",
        )
    )
    fn = load_policy(tmp_path / "p.pt", robot="g1")
    import numpy as np

    out = fn(np.zeros(73))
    assert out.shape == (29,)