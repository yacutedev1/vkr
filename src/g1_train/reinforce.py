"""Короткий on-policy REINFORCE + value baseline на StandBalance (CPU)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from g1_sim import load_scene, reset_episode, step
from g1_demo.props import Prop, PropLayout, load_scene_with_props
from g1_task import AvoidObstacles, StandBalance, TaskContract

from .policy import MlpPolicy


@dataclass(frozen=True)
class TrainConfig:
    """Параметры демонстрационного обучения (smoke / короткий прогон)."""

    total_env_steps: int = 500
    max_episode_steps: int = 100
    gamma: float = 0.99
    lr_actor: float = 3e-3
    lr_critic: float = 1e-2
    hidden: int = 64
    action_scale: float = 10.0
    seed: int = 0
    log_every: int = 1


@dataclass(frozen=True)
class TrainResult:
    checkpoint: Path
    episodes: int
    env_steps: int
    mean_return: float
    last_return: float
    last_status: str
    returns: tuple[float, ...]


def _discounted_returns(rewards: list[float], gamma: float) -> np.ndarray:
    G = 0.0
    out = np.zeros(len(rewards), dtype=np.float64)
    for t in range(len(rewards) - 1, -1, -1):
        G = rewards[t] + gamma * G
        out[t] = G
    return out


def train_stand_balance(
    config: TrainConfig | None = None,
    *,
    checkpoint_path: str | Path = Path("stand_balance_policy.npz"),
) -> TrainResult:
    """Обучить numpy-политику на ``StandBalance`` и сохранить чекпоинт.

    Алгоритм: REINFORCE с выученным value-baseline (не PPO/SOTA).
    Только CPU MuJoCo; Warp/GPU не используются.
    """
    cfg = config if config is not None else TrainConfig()
    if cfg.total_env_steps < 0:
        raise ValueError("total_env_steps must be >= 0")
    if cfg.max_episode_steps <= 0:
        raise ValueError("max_episode_steps must be > 0")

    model, data = load_scene()
    contract = TaskContract(model)
    task = StandBalance(model, contract=contract)
    policy = MlpPolicy(
        contract.observation_dim,
        contract.action_dim,
        hidden=cfg.hidden,
        action_scale=cfg.action_scale,
        seed=cfg.seed,
    )

    returns: list[float] = []
    statuses: list[str] = []
    env_steps = 0
    episodes = 0

    while env_steps < cfg.total_env_steps:
        reset_episode(model, data)
        obs_list: list[np.ndarray] = []
        act_list: list[np.ndarray] = []
        rew_list: list[float] = []
        val_list: list[float] = []
        status = "ok"
        ep_steps = 0

        while ep_steps < cfg.max_episode_steps:
            obs = contract.observe(data).as_vector()
            action, _logp, value = policy.act(obs, deterministic=False)
            data.ctrl[:] = action
            step(model, data, n=1)
            reward = float(task.reward(data))
            obs_list.append(obs)
            act_list.append(action)
            rew_list.append(reward)
            val_list.append(value)
            ep_steps += 1
            env_steps += 1
            if task.fallen(data):
                status = "fallen"
                break
            if env_steps >= cfg.total_env_steps:
                break

        if status != "fallen":
            status = "max_steps" if ep_steps >= cfg.max_episode_steps else "ok"

        returns_t = _discounted_returns(rew_list, cfg.gamma)
        episode_return = float(sum(rew_list))
        returns.append(episode_return)
        statuses.append(status)
        episodes += 1

        # нормализация преимуществ в эпизоде (стабильнее на коротких smoke-прогонах)
        advantages = returns_t - np.asarray(val_list, dtype=np.float64)
        if advantages.size > 1:
            adv_std = float(advantages.std())
            if adv_std > 1e-6:
                advantages = (advantages - float(advantages.mean())) / adv_std

        for obs, action, adv, Gt in zip(obs_list, act_list, advantages, returns_t):
            policy.update_actor(obs, action, float(adv), cfg.lr_actor)
            policy.update_critic(obs, float(Gt), cfg.lr_critic)

        if cfg.log_every > 0 and episodes % cfg.log_every == 0:
            print(
                f"episode={episodes} steps={env_steps}/{cfg.total_env_steps} "
                f"return={episode_return:.3f} status={status} ep_len={ep_steps}"
            )

    out = Path(checkpoint_path)
    policy.save(
        out,
        meta={
            "algorithm": "reinforce_baseline",
            "task": "stand_balance",
            "episodes": episodes,
            "env_steps": env_steps,
            "mean_return": float(np.mean(returns)) if returns else 0.0,
            "seed": cfg.seed,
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


def eval_stand_balance(
    policy: MlpPolicy,
    *,
    max_steps: int = 200,
    deterministic: bool = True,
) -> tuple[float, str, int]:
    """Один эпизод StandBalance под политикой. ``(return, status, steps)``."""
    model, data = load_scene()
    contract = TaskContract(model)
    task = StandBalance(model, contract=contract)
    reset_episode(model, data)
    total = 0.0
    steps = 0
    status = "ok"
    while steps < max_steps:
        obs = contract.observe(data).as_vector()
        action, _, _ = policy.act(obs, deterministic=deterministic)
        data.ctrl[:] = action
        step(model, data, n=1)
        total += float(task.reward(data))
        steps += 1
        if task.fallen(data):
            status = "fallen"
            break
    if status != "fallen":
        status = "max_steps"
    return total, status, steps


def _default_avoid_layout(*, with_box: bool = True) -> PropLayout:
    layout = PropLayout()
    if with_box:
        layout.add(
            Prop(id="box_1", type="box", pos=(1.0, 0.8, 0.25), size=(0.2, 0.2, 0.25))
        )
    return layout


def train_avoid_obstacles(
    config: TrainConfig | None = None,
    *,
    checkpoint_path: str | Path = Path("avoid_obstacles_policy.npz"),
    goal_xy: tuple[float, float] = (2.0, 0.0),
    with_box: bool = True,
) -> TrainResult:
    """Обучить numpy-политику на ``AvoidObstacles`` (CPU REINFORCE + baseline)."""
    cfg = config if config is not None else TrainConfig()
    if cfg.total_env_steps < 0:
        raise ValueError("total_env_steps must be >= 0")
    if cfg.max_episode_steps <= 0:
        raise ValueError("max_episode_steps must be > 0")

    layout = _default_avoid_layout(with_box=with_box)
    model, data = load_scene_with_props(layout)
    contract = TaskContract(model)
    task = AvoidObstacles(
        model,
        contract=contract,
        n_props=len(layout.props),
        goal_xy=goal_xy,
    )
    policy = MlpPolicy(
        contract.observation_dim,
        contract.action_dim,
        hidden=cfg.hidden,
        action_scale=cfg.action_scale,
        seed=cfg.seed,
    )

    returns: list[float] = []
    statuses: list[str] = []
    env_steps = 0
    episodes = 0

    while env_steps < cfg.total_env_steps:
        reset_episode(model, data)
        task.on_reset(data)
        obs_list: list[np.ndarray] = []
        act_list: list[np.ndarray] = []
        rew_list: list[float] = []
        val_list: list[float] = []
        status = "ok"
        ep_steps = 0

        while ep_steps < cfg.max_episode_steps:
            obs = contract.observe(data).as_vector()
            action, _logp, value = policy.act(obs, deterministic=False)
            data.ctrl[:] = action
            step(model, data, n=1)
            reward = float(task.reward(data))
            obs_list.append(obs)
            act_list.append(action)
            rew_list.append(reward)
            val_list.append(value)
            ep_steps += 1
            env_steps += 1
            if task.succeeded(data):
                status = "success"
                break
            if task.fallen(data):
                status = "fallen"
                break
            if env_steps >= cfg.total_env_steps:
                break

        if status == "ok":
            status = "max_steps" if ep_steps >= cfg.max_episode_steps else "ok"

        returns_t = _discounted_returns(rew_list, cfg.gamma)
        episode_return = float(sum(rew_list))
        returns.append(episode_return)
        statuses.append(status)
        episodes += 1

        advantages = returns_t - np.asarray(val_list, dtype=np.float64)
        if advantages.size > 1:
            adv_std = float(advantages.std())
            if adv_std > 1e-6:
                advantages = (advantages - float(advantages.mean())) / adv_std

        for obs, action, adv, Gt in zip(obs_list, act_list, advantages, returns_t):
            policy.update_actor(obs, action, float(adv), cfg.lr_actor)
            policy.update_critic(obs, float(Gt), cfg.lr_critic)

        if cfg.log_every > 0 and episodes % cfg.log_every == 0:
            print(
                f"episode={episodes} steps={env_steps}/{cfg.total_env_steps} "
                f"return={episode_return:.3f} status={status} ep_len={ep_steps}"
            )

    out = Path(checkpoint_path)
    policy.save(
        out,
        meta={
            "algorithm": "reinforce_baseline",
            "task": "avoid_obstacles",
            "goal_xy": [float(goal_xy[0]), float(goal_xy[1])],
            "episodes": episodes,
            "env_steps": env_steps,
            "mean_return": float(np.mean(returns)) if returns else 0.0,
            "seed": cfg.seed,
            "observation_dim": int(contract.observation_dim),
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


def eval_avoid_obstacles(
    policy: MlpPolicy,
    *,
    max_steps: int = 200,
    deterministic: bool = True,
    goal_xy: tuple[float, float] = (2.0, 0.0),
    with_box: bool = True,
) -> tuple[float, str, int]:
    """Один эпизод AvoidObstacles (+ опционально коробка-препятствие)."""
    layout = _default_avoid_layout(with_box=with_box)
    model, data = load_scene_with_props(layout)
    contract = TaskContract(model)
    task = AvoidObstacles(
        model,
        contract=contract,
        n_props=len(layout.props),
        goal_xy=goal_xy,
    )
    reset_episode(model, data)
    task.on_reset(data)
    total = 0.0
    steps = 0
    status = "ok"
    while steps < max_steps:
        obs = contract.observe(data).as_vector()
        action, _, _ = policy.act(obs, deterministic=deterministic)
        data.ctrl[:] = action
        step(model, data, n=1)
        total += float(task.reward(data))
        steps += 1
        if task.succeeded(data):
            status = "success"
            break
        if task.fallen(data):
            status = "fallen"
            break
    if status == "ok":
        status = "max_steps"
    return total, status, steps
