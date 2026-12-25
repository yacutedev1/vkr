"""Минимальный PPO на пакетной среде ``StandBalanceVecEnv``."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from g1_rl.checkpoint import save_policy
from g1_rl.network import ActorCritic
from g1_warp import StandBalanceVecEnv, VecEnvConfig


@dataclass(frozen=True)
class PpoConfig:
    total_env_steps: int = 50_000
    nworld: int = 16
    rollout_steps: int = 128
    max_episode_steps: int = 400
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    ppo_epochs: int = 4
    minibatch_size: int = 512
    hidden: int = 128
    action_scale: float = 10.0
    seed: int = 0
    log_every_rollouts: int = 5
    checkpoint_path: Path = field(default_factory=lambda: Path("artifacts/ppo_stand_balance.pt"))


@dataclass
class PpoResult:
    checkpoint: Path
    env_steps: int
    rollouts: int
    mean_returns: list[float]
    artifacts_log: Path


def _compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    last_value: np.ndarray,
    *,
    gamma: float,
    lam: float,
) -> tuple[np.ndarray, np.ndarray]:
    """GAE для плоского батча ``(T, N)``."""
    t_steps, nworld = rewards.shape
    advantages = np.zeros_like(rewards, dtype=np.float64)
    last_gae = np.zeros(nworld, dtype=np.float64)
    next_value = last_value.copy()

    for t in range(t_steps - 1, -1, -1):
        mask = 1.0 - dones[t].astype(np.float64)
        delta = rewards[t] + gamma * next_value * mask - values[t]
        last_gae = delta + gamma * lam * mask * last_gae
        advantages[t] = last_gae
        next_value = values[t]

    returns = advantages + values
    return advantages, returns


def train_ppo(config: PpoConfig | None = None) -> PpoResult:
    cfg = config if config is not None else PpoConfig()
    if cfg.rollout_steps < 2:
        raise ValueError("rollout_steps must be >= 2")

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env_cfg = VecEnvConfig(
        nworld=cfg.nworld,
        max_episode_steps=cfg.max_episode_steps,
        seed=cfg.seed,
    )
    env = StandBalanceVecEnv(env_cfg)
    try:
        obs_np = env.reset()
        policy = ActorCritic(
            env.observation_dim,
            env.action_dim,
            hidden=cfg.hidden,
            action_scale=cfg.action_scale,
        ).to(device)
        optimizer = torch.optim.Adam(policy.parameters(), lr=cfg.learning_rate)

        obs_dim = env.observation_dim
        act_dim = env.action_dim
        buf_obs = np.zeros((cfg.rollout_steps, cfg.nworld, obs_dim), dtype=np.float32)
        buf_act = np.zeros((cfg.rollout_steps, cfg.nworld, act_dim), dtype=np.float32)
        buf_logp = np.zeros((cfg.rollout_steps, cfg.nworld), dtype=np.float32)
        buf_rew = np.zeros((cfg.rollout_steps, cfg.nworld), dtype=np.float32)
        buf_val = np.zeros((cfg.rollout_steps, cfg.nworld), dtype=np.float32)
        buf_done = np.zeros((cfg.rollout_steps, cfg.nworld), dtype=np.float32)

        env_steps = 0
        rollouts = 0
        mean_returns: list[float] = []
        rollout_returns: list[float] = []
        episode_returns: list[float] = []

        steps_per_rollout = cfg.rollout_steps * cfg.nworld

        while env_steps < cfg.total_env_steps:
            rollout_returns.clear()
            for t in range(cfg.rollout_steps):
                obs_t = torch.as_tensor(obs_np, device=device, dtype=torch.float32)
                with torch.no_grad():
                    actions, logp, value = policy.act(obs_t)
                act_np = actions.cpu().numpy()
                next_obs, reward, done, info = env.step(act_np)
                episode_returns.extend(info.get("completed_episode_returns", []))

                buf_obs[t] = obs_np
                buf_act[t] = act_np
                buf_logp[t] = logp.cpu().numpy()
                buf_rew[t] = reward
                buf_val[t] = value.cpu().numpy()
                buf_done[t] = done.astype(np.float32)

                rollout_returns.append(float(np.mean(reward)))
                obs_np = next_obs
                env_steps += cfg.nworld

            with torch.no_grad():
                last_v = policy(
                    torch.as_tensor(obs_np, device=device, dtype=torch.float32)
                )[2].cpu().numpy()

            adv, ret = _compute_gae(
                buf_rew,
                buf_val,
                buf_done,
                last_v,
                gamma=cfg.gamma,
                lam=cfg.gae_lambda,
            )
            flat_obs = buf_obs.reshape(-1, obs_dim)
            flat_act = buf_act.reshape(-1, act_dim)
            flat_logp_old = buf_logp.reshape(-1)
            flat_adv = adv.reshape(-1)
            flat_ret = ret.reshape(-1)

            flat_adv = (flat_adv - flat_adv.mean()) / (flat_adv.std() + 1e-8)

            n_samples = flat_obs.shape[0]
            idx = np.arange(n_samples)
            for _epoch in range(cfg.ppo_epochs):
                np.random.shuffle(idx)
                for start in range(0, n_samples, cfg.minibatch_size):
                    mb = idx[start : start + cfg.minibatch_size]
                    obs_b = torch.as_tensor(flat_obs[mb], device=device)
                    act_b = torch.as_tensor(flat_act[mb], device=device)
                    logp_old = torch.as_tensor(flat_logp_old[mb], device=device)
                    adv_b = torch.as_tensor(flat_adv[mb], device=device, dtype=torch.float32)
                    ret_b = torch.as_tensor(flat_ret[mb], device=device, dtype=torch.float32)

                    logp, entropy, value = policy.evaluate_actions(obs_b, act_b)
                    ratio = torch.exp(logp - logp_old)
                    surr1 = ratio * adv_b
                    surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv_b
                    policy_loss = -torch.min(surr1, surr2).mean()
                    value_loss = nn.functional.mse_loss(value, ret_b)
                    loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * entropy.mean()

                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(policy.parameters(), cfg.max_grad_norm)
                    optimizer.step()

            rollouts += 1
            if episode_returns:
                mean_returns.append(float(np.mean(episode_returns)))
            else:
                mean_returns.append(float(np.mean(rollout_returns)))
            if rollouts % cfg.log_every_rollouts == 0:
                print(
                    f"rollout {rollouts} env_steps={env_steps} "
                    f"mean_step_reward={mean_returns[-1]:.4f}",
                    flush=True,
                )

            if env_steps >= cfg.total_env_steps:
                break

        cfg.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        from g1_sim import load_scene

        mjm, _ = load_scene()
        meta = {
            "task": "stand_balance",
            "algo": "ppo",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "env_steps": env_steps,
            "rollouts": rollouts,
            "nworld": cfg.nworld,
            "max_episode_steps": cfg.max_episode_steps,
            "seed": cfg.seed,
            "observation_dim": env.observation_dim,
            "action_dim": env.action_dim,
            "control_hz": 1.0 / float(mjm.opt.timestep),
            "mujoco_version": __import__("mujoco").__version__,
            "mean_episode_return_curve": mean_returns,
            "mean_returns_tail": mean_returns[-10:],
        }
        save_policy(cfg.checkpoint_path, policy, meta=meta)

        log_path = cfg.checkpoint_path.with_suffix(".train_log.json")
        log_path.write_text(
            json.dumps(
                {
                    "env_steps": env_steps,
                    "rollouts": rollouts,
                    "mean_episode_return_curve": mean_returns,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return PpoResult(
            checkpoint=cfg.checkpoint_path,
            env_steps=env_steps,
            rollouts=rollouts,
            mean_returns=mean_returns,
            artifacts_log=log_path,
        )
    finally:
        env.close()