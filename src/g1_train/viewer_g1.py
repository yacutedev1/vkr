"""MuJoCo viewer для eval G1 PPO."""

from __future__ import annotations

import time

import mujoco
import mujoco.viewer
import numpy as np

from ant_train.ppo import ActorCritic
from g1_env import G1Env, ScenarioConfig
from g1_task.contract import PELVIC_BODY


def rollout_g1_ppo_viewer(
    policy: ActorCritic,
    *,
    task: str = "stand_balance",
    action_scale: float = 10.0,
    steps: int = 800,
    seed: int = 0,
    realtime: bool = True,
    sim_speed: float = 1.0,
) -> float:
    sc = ScenarioConfig(task=task, max_episode_steps=steps, seed=seed)  # type: ignore[arg-type]
    env = G1Env(sc)
    obs = env.reset(seed=seed)
    total = 0.0
    policy.eval()
    speed = max(0.1, float(sim_speed))
    dt = float(env.model.opt.timestep) / speed
    pelvis = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, PELVIC_BODY)

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        if pelvis >= 0:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = pelvis
        for _ in range(steps):
            import torch

            with torch.no_grad():
                o = torch.as_tensor(obs, dtype=torch.float32).reshape(-1)
                mean, _ = policy(o.unsqueeze(0))
                action = (mean.squeeze(0).numpy() * action_scale).astype(float)
            out = env.step(action)
            obs = out.obs
            total += out.reward
            if out.terminated or out.truncated:
                obs = env.reset(seed=seed)
            viewer.sync()
            if realtime:
                time.sleep(dt)
    return total