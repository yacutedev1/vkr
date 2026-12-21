"""Сбор одного эпизода под политикой (для worker / distributed train)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from g1_train.checkpoint import load_policy_from_state

from .env import G1Env
from .scenario import ScenarioConfig


@dataclass(frozen=True)
class EpisodeRollout:
    obs: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    values: np.ndarray
    status: str
    episode_return: float
    steps: int
    worker_id: int = 0
    seed: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "episode_return": self.episode_return,
            "steps": self.steps,
            "worker_id": self.worker_id,
            "seed": self.seed,
        }


def collect_episode(
    scenario: ScenarioConfig,
    policy_state: dict[str, Any],
    *,
    worker_id: int = 0,
    deterministic: bool = False,
) -> EpisodeRollout:
    """Один эпизод в текущем процессе."""
    policy = load_policy_from_state(policy_state)
    env = G1Env(scenario)
    obs_list: list[np.ndarray] = []
    act_list: list[np.ndarray] = []
    rew_list: list[float] = []
    val_list: list[float] = []

    obs = env.reset(seed=scenario.seed)
    status = "running"
    steps = 0

    while steps < scenario.max_episode_steps:
        action, _, value = policy.act(obs, deterministic=deterministic)
        out = env.step(action)
        obs_list.append(obs)
        act_list.append(action)
        rew_list.append(out.reward)
        val_list.append(value)
        steps += 1
        obs = out.obs
        if out.terminated or out.truncated:
            status = str(out.info.get("status", "max_steps"))
            break

    if status == "running":
        status = "max_steps"
    obs_arr = np.stack(obs_list, axis=0) if obs_list else np.zeros((0, policy.obs_dim))
    act_arr = np.stack(act_list, axis=0) if act_list else np.zeros((0, policy.act_dim))
    rew_arr = np.asarray(rew_list, dtype=np.float64)
    val_arr = np.asarray(val_list, dtype=np.float64)
    return EpisodeRollout(
        obs=obs_arr,
        actions=act_arr,
        rewards=rew_arr,
        values=val_arr,
        status=status,
        episode_return=float(rew_arr.sum()) if rew_arr.size else 0.0,
        steps=steps,
        worker_id=worker_id,
        seed=int(scenario.seed),
    )


def collect_episode_worker(args: tuple[dict[str, Any], dict[str, Any], int]) -> dict[str, Any]:
    """Picklable entry для multiprocessing.Pool."""
    scenario_dict, policy_state, worker_id = args
    scenario = ScenarioConfig.from_dict(scenario_dict)
    roll = collect_episode(scenario, policy_state, worker_id=worker_id)
    return {
        "obs": roll.obs,
        "actions": roll.actions,
        "rewards": roll.rewards,
        "values": roll.values,
        "meta": roll.to_dict(),
    }