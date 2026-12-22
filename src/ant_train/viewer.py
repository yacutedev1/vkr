"""MuJoCo viewer: live rollout и проигрывание лучшей политики."""

from __future__ import annotations

import time

import mujoco
import mujoco.viewer
import numpy as np
import torch

from ant_env import AntWalkEnv
from ant_train.ppo import ActorCritic


def rollout_with_viewer(
    policy: ActorCritic,
    *,
    steps: int = 1000,
    realtime: bool = True,
    sim_speed: float = 1.0,
    title_suffix: str = "",
) -> float:
    """Синхронный passive viewer в главном процессе (блокирует до закрытия окна или конца)."""
    env = AntWalkEnv(max_episode_steps=steps)
    obs = env.reset()
    total = 0.0
    policy.eval()
    speed = max(0.1, float(sim_speed))
    dt = float(env.control_dt) / speed

    mujoco.mj_forward(env.model, env.data)
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = mujoco.mj_name2id(
            env.model, mujoco.mjtObj.mjOBJ_BODY, "torso"
        )
        viewer.cam.distance = 4.0
        viewer.cam.elevation = -20.0
        viewer.cam.azimuth = 90.0
        viewer.sync()
        step_i = 0
        while viewer.is_running() and step_i < steps:
            with torch.no_grad():
                obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
                mean, _ = policy(obs_t)
                action = np.clip(mean.squeeze(0).numpy(), -1.0, 1.0)
            out = env.step(action)
            obs = out.obs
            total += out.reward
            step_i += 1
            if out.terminated or out.truncated:
                obs = env.reset()
            viewer.sync()
            if realtime:
                time.sleep(dt)

    return total


def watch_checkpoint(
    checkpoint: str,
    *,
    obs_dim: int,
    act_dim: int,
    hidden: int = 256,
    steps: int = 2000,
    sim_speed: float = 1.0,
) -> None:
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    policy = ActorCritic(obs_dim, act_dim, hidden=hidden)
    policy.load_state_dict(ckpt["policy"])
    rollout_with_viewer(policy, steps=steps, realtime=True, sim_speed=sim_speed)