"""Learner + N sim workers на одном ПК (multiprocessing)."""

from __future__ import annotations

import multiprocessing as mp
from pathlib import Path
from typing import Literal

import numpy as np

from g1_env import ScenarioConfig
from g1_env.collect import collect_episode_worker
from g1_task import TaskContract
from g1_sim import load_scene

from .checkpoint import policy_state_dict
from .policy import MlpPolicy
from .reinforce import TrainConfig, TrainResult, _discounted_returns

TaskName = Literal["stand_balance", "avoid_obstacles"]


def train_distributed(
    config: TrainConfig | None = None,
    *,
    num_workers: int = 4,
    task: TaskName = "stand_balance",
    goal_xy: tuple[float, float] = (2.0, 0.0),
    with_box: bool | None = None,
    checkpoint_path: str | Path = Path("policy_dist.npz"),
) -> TrainResult:
    """REINFORCE: workers собирают эпизоды, learner обновляет политику в главном процессе."""
    if num_workers < 1:
        raise ValueError("num_workers must be >= 1")
    cfg = config if config is not None else TrainConfig()
    if cfg.total_env_steps < 0:
        raise ValueError("total_env_steps must be >= 0")

    model, _ = load_scene()
    contract = TaskContract(model)
    policy = MlpPolicy(
        contract.observation_dim,
        contract.action_dim,
        hidden=cfg.hidden,
        action_scale=cfg.action_scale,
        seed=cfg.seed,
    )

    use_box = task == "avoid_obstacles" if with_box is None else bool(with_box)

    ctx = mp.get_context("spawn")
    pool = ctx.Pool(processes=num_workers)

    returns: list[float] = []
    statuses: list[str] = []
    env_steps = 0
    episodes = 0
    episode_seed = cfg.seed

    try:
        while env_steps < cfg.total_env_steps:
            state = policy_state_dict(policy)
            jobs = []
            for w in range(num_workers):
                if env_steps >= cfg.total_env_steps:
                    break
                scenario = ScenarioConfig(
                    task=task,
                    seed=episode_seed,
                    goal_xy=goal_xy,
                    with_box=use_box,
                    max_episode_steps=cfg.max_episode_steps,
                )
                episode_seed += 1
                jobs.append((scenario.to_dict(), state, w))

            if not jobs:
                break

            payloads = pool.map(collect_episode_worker, jobs)

            for payload in payloads:
                meta = payload["meta"]
                rew_list = [float(x) for x in np.asarray(payload["rewards"]).tolist()]
                obs_list = [row for row in np.asarray(payload["obs"])]
                act_list = [row for row in np.asarray(payload["actions"])]
                val_list = [float(x) for x in np.asarray(payload["values"]).tolist()]

                env_steps += len(rew_list)
                episodes += 1
                episode_return = float(meta["episode_return"])
                status = str(meta["status"])
                returns.append(episode_return)
                statuses.append(status)

                if not rew_list:
                    continue

                returns_t = _discounted_returns(rew_list, cfg.gamma)
                advantages = returns_t - np.asarray(val_list, dtype=np.float64)
                if advantages.size > 1:
                    adv_std = float(advantages.std())
                    if adv_std > 1e-6:
                        advantages = (advantages - float(advantages.mean())) / adv_std

                for obs, action, adv, Gt in zip(obs_list, act_list, advantages, returns_t):
                    policy.update_actor(obs, action, float(adv), cfg.lr_actor)
                    policy.update_critic(obs, float(Gt), cfg.lr_critic)

                if env_steps >= cfg.total_env_steps:
                    break
    finally:
        pool.close()
        pool.join()

    out = Path(checkpoint_path)
    policy.save(
        out,
        meta={
            "algorithm": "reinforce_baseline_distributed",
            "task": task,
            "episodes": episodes,
            "env_steps": env_steps,
            "mean_return": float(np.mean(returns)) if returns else 0.0,
            "seed": cfg.seed,
            "num_workers": num_workers,
        },
    )
    mean_ret = float(np.mean(returns)) if returns else 0.0
    last_ret = float(returns[-1]) if returns else 0.0
    last_status = statuses[-1] if statuses else "ok"
    return TrainResult(
        checkpoint=out,
        episodes=episodes,
        env_steps=env_steps,
        mean_return=mean_ret,
        last_return=last_ret,
        last_status=last_status,
        returns=tuple(returns),
    )