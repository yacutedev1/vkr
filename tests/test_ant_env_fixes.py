"""Ant env / PPO accounting fixes."""

from pathlib import Path

import numpy as np
import pytest

from ant_env import AntWalkEnv
from ant_env.env import FRAME_SKIP


def test_frame_skip_advances_control_dt():
    env = AntWalkEnv(max_episode_steps=10)
    env.reset(seed=0)
    t0 = float(env.data.time)
    env.step(np.zeros(env.action_dim))
    dt = float(env.data.time) - t0
    assert env.frame_skip == FRAME_SKIP
    assert dt == pytest.approx(env.control_dt, rel=1e-6)
    assert env.control_dt == pytest.approx(0.05, rel=1e-6)


def test_reset_keeps_unit_quaternion():
    env = AntWalkEnv()
    env.reset(seed=7)
    quat = np.asarray(env.data.qpos[3:7], dtype=float)
    assert float(np.linalg.norm(quat)) == pytest.approx(1.0, abs=1e-5)


def test_logged_episode_can_exceed_rollout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    torch = pytest.importorskip("torch")
    from ant_train.train import PPOConfig, train_ppo

    monkeypatch.setattr(AntWalkEnv, "_is_healthy", lambda self: True)
    cfg = PPOConfig(
        total_timesteps=256,
        n_envs=1,
        n_steps=32,
        n_epochs=1,
        batch_size=32,
        hidden=32,
        max_episode_steps=80,
        log_dir=tmp_path,
        checkpoint=tmp_path / "ant.pt",
    )
    train_ppo(cfg)
    csv_path = tmp_path / "train_log.csv"
    assert csv_path.is_file()
    import csv

    lengths = []
    with csv_path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("length") not in (None, ""):
                try:
                    lengths.append(int(float(row["length"])))
                except ValueError:
                    pass
    assert lengths, "ожидались завершённые эпизоды"
    assert max(lengths) > cfg.n_steps
    data = torch.load(cfg.checkpoint, map_location="cpu", weights_only=False)
    assert data.get("robot") == "ant"
    assert int(data.get("act_dim", 0)) == 8


def test_gym_reward_standing_near_one_per_step():
    env = AntWalkEnv(max_episode_steps=40)
    env.reset(seed=0)
    total = 0.0
    n = 0
    for _ in range(40):
        out = env.step(np.zeros(env.action_dim))
        total += out.reward
        n += 1
        if out.terminated or out.truncated:
            break
    # Gym Ant-v4: стоять ≈ +1/шаг (healthy), без гигантских contact-штрафов.
    assert 0.5 < total / max(1, n) < 1.5
    assert "fall_penalty" not in out.info


def test_old_ant_checkpoint_rejected_for_resume(tmp_path: Path):
    torch = pytest.importorskip("torch")
    from sim_runtime.models import assert_resume_compatible

    path = tmp_path / "old_ant.pt"
    torch.save(
        {
            "policy": {
                "actor.0.weight": torch.zeros(256, 27),
                "actor.4.bias": torch.zeros(8),
                "log_std": torch.zeros(8),
            },
            "robot": "ant",
            "obs_dim": 27,
            "act_dim": 8,
        },
        path,
    )
    with pytest.raises(ValueError, match="reward_version|несовместим|с нуля"):
        assert_resume_compatible(path, "ant")


def test_eval_suite_ant_zeros():
    from ant_env import ACTION_DIM
    from sim_runtime.eval_suite import eval_ant

    metrics = eval_ant(
        lambda obs: np.zeros(ACTION_DIM, dtype=np.float32),
        name="нули",
        episodes=1,
        max_steps=20,
        seed=0,
    )
    assert metrics.episodes == 1
    assert metrics.mean_length > 0
    assert np.isfinite(metrics.mean_return)
