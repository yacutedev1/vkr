"""MuJoCo viewer для loco-роботов."""

from __future__ import annotations

import time

import mujoco
import mujoco.viewer
import numpy as np
import torch

from ant_train.ppo import ActorCritic
from loco_env import LocoWalkEnv


def rollout_loco_viewer(
    policy: ActorCritic,
    robot_id: str,
    *,
    steps: int = 1000,
    realtime: bool = True,
    sim_speed: float = 1.0,
) -> float:
    env = LocoWalkEnv(robot_id, max_episode_steps=steps)
    obs = env.reset()
    total = 0.0
    policy.eval()
    speed = max(0.1, float(sim_speed))
    dt = float(env.control_dt) / speed
    mujoco.mj_forward(env.model, env.data)
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = env._torso_body_id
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


def watch_loco_checkpoint(
    checkpoint: str,
    robot_id: str,
    *,
    steps: int = 2000,
    sim_speed: float = 1.0,
) -> None:
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    obs_dim = int(ckpt.get("obs_dim", 0))
    act_dim = int(ckpt.get("act_dim", 0))
    hidden = int(ckpt.get("hidden", 256))
    rid = str(ckpt.get("robot") or robot_id)
    policy = ActorCritic(obs_dim, act_dim, hidden=hidden)
    policy.load_state_dict(ckpt["policy"])
    rollout_loco_viewer(policy, rid, steps=steps, realtime=True, sim_speed=sim_speed)
