"""Оценка PyTorch-политики на CPU MuJoCo (тот же ``TaskContract``)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch

from g1_sim import load_scene, reset_episode, step
from g1_task import StandBalance, TaskContract
from g1_rl.checkpoint import load_policy

EpisodeStatus = Literal["ok", "fallen", "max_steps"]


@dataclass(frozen=True)
class CpuEvalResult:
    episodes: int
    mean_return: float
    success_rate: float
    survival_rate: float
    mean_episode_steps: float
    statuses: tuple[EpisodeStatus, ...]
    episode_returns: tuple[float, ...]
    episode_steps: tuple[int, ...]


def eval_policy_cpu(
    checkpoint: str | Path,
    *,
    episodes: int = 5,
    max_steps: int = 400,
    seed: int = 0,
    deterministic: bool = True,
    survival_steps: int = 200,
) -> CpuEvalResult:
    if episodes < 1:
        raise ValueError("episodes must be >= 1")
    if survival_steps < 1:
        raise ValueError("survival_steps must be >= 1")

    policy, _meta = load_policy(checkpoint, map_location="cpu")
    policy.eval()

    model, data = load_scene()
    contract = TaskContract(model)
    task = StandBalance(model, contract=contract)
    returns: list[float] = []
    statuses: list[EpisodeStatus] = []
    success = 0
    survived = 0
    step_counts: list[int] = []

    for _ in range(episodes):
        reset_episode(model, data)
        ep_return = 0.0
        status: EpisodeStatus = "ok"
        ep_steps = 0
        for t in range(max_steps):
            obs = contract.observe(data).as_vector()
            obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                action, _, _ = policy.act(obs_t, deterministic=deterministic)
            ctrl = action.squeeze(0).numpy()
            data.ctrl[:] = ctrl
            step(model, data, n=1)
            ep_steps += 1
            ep_return += float(task.reward(data, ctrl=ctrl))
            if task.fallen(data):
                status = "fallen"
                break
        else:
            status = "max_steps"
            if not task.fallen(data):
                success += 1

        if status == "max_steps" or ep_steps >= survival_steps:
            survived += 1
        returns.append(ep_return)
        statuses.append(status)
        step_counts.append(ep_steps)

    return CpuEvalResult(
        episodes=episodes,
        mean_return=float(np.mean(returns)),
        success_rate=float(success / episodes),
        survival_rate=float(survived / episodes),
        mean_episode_steps=float(np.mean(step_counts)),
        statuses=tuple(statuses),
        episode_returns=tuple(returns),
        episode_steps=tuple(step_counts),
    )


def eval_policy_cpu_detailed(
    checkpoint: str | Path,
    *,
    episodes: int = 20,
    max_steps: int = 400,
    seed: int = 0,
    deterministic: bool = True,
    survival_steps: int = 200,
) -> dict[str, float | int | list]:
    """CPU-eval с разбивкой по эпизодам (для артефактов этапа 2)."""
    result = eval_policy_cpu(
        checkpoint,
        episodes=episodes,
        max_steps=max_steps,
        seed=seed,
        deterministic=deterministic,
        survival_steps=survival_steps,
    )
    return {
        "episodes": result.episodes,
        "max_steps": max_steps,
        "survival_steps": survival_steps,
        "mean_return": result.mean_return,
        "success_rate": result.success_rate,
        "survival_rate": result.survival_rate,
        "mean_episode_steps": result.mean_episode_steps,
        "episode_returns": list(result.episode_returns),
        "episode_steps": list(result.episode_steps),
        "statuses": list(result.statuses),
        "seed": seed,
    }