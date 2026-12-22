"""PPO training loop for Ant (+ optional viewer)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from ant_env import OBSERVATION_DIM, ACTION_DIM, AntVectorEnv, AntWalkEnv
from ant_train.logger import TrainLogger
from ant_train.ppo import ActorCritic
from ant_train.viewer import rollout_with_viewer


@dataclass(frozen=True)
class PPOConfig:
    total_timesteps: int = 200_000
    n_envs: int = 8
    n_steps: int = 256
    n_epochs: int = 4
    batch_size: int = 256
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    lr: float = 3e-4
    hidden: int = 256
    max_episode_steps: int = 1000
    seed: int = 0
    log_dir: Path = field(default_factory=lambda: Path("ant_train_out"))
    checkpoint: Path = field(default_factory=lambda: Path("ant_train_out/ant_ppo.pt"))


def _compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    last_values: np.ndarray,
    *,
    gamma: float,
    lam: float,
) -> tuple[np.ndarray, np.ndarray]:
    T, N = rewards.shape
    adv = np.zeros((T, N), dtype=np.float32)
    last_gae = np.zeros(N, dtype=np.float32)
    for t in reversed(range(T)):
        next_v = last_values if t == T - 1 else values[t + 1]
        nonterminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_v * nonterminal - values[t]
        last_gae = delta + gamma * lam * nonterminal * last_gae
        adv[t] = last_gae
    returns = adv + values
    return adv, returns


def train_ppo(
    config: PPOConfig | None = None,
    *,
    view_modes: set[str] | None = None,
    view_every: int = 0,
    on_update: Callable[[dict[str, Any]], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> Path:
    """Обучение; view_modes: ``live``, ``best`` (пусто = без окна).

    ``on_update`` вызывается после каждого PPO update (status dict).
    ``should_stop`` — если True, цикл прерывается (чекпоинт сохраняется).
    """
    cfg = config or PPOConfig()
    view_modes = view_modes or set()
    view_every = int(view_every)

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logger = TrainLogger(cfg.log_dir)
    policy = ActorCritic(OBSERVATION_DIM, ACTION_DIM, hidden=cfg.hidden).to(device)
    opt = torch.optim.Adam(policy.parameters(), lr=cfg.lr, eps=1e-5)

    best_return = float("-inf")
    global_ep = 0

    use_vector = cfg.n_envs > 1
    if use_vector:
        vec = AntVectorEnv(cfg.n_envs, max_episode_steps=cfg.max_episode_steps)
    else:
        vec = None
        env = AntWalkEnv(max_episode_steps=cfg.max_episode_steps)

    obs = vec.reset([cfg.seed + i for i in range(cfg.n_envs)]) if use_vector else env.reset(seed=cfg.seed)  # type: ignore[union-attr]
    obs = np.asarray(obs, dtype=np.float32)
    if obs.ndim == 1:
        obs = obs[np.newaxis, :]

    timesteps = 0
    update = 0

    try:
        while timesteps < cfg.total_timesteps:
            T, N = cfg.n_steps, cfg.n_envs
            buf_obs = np.zeros((T, N, OBSERVATION_DIM), dtype=np.float32)
            buf_act = np.zeros((T, N, ACTION_DIM), dtype=np.float32)
            buf_logp = np.zeros((T, N), dtype=np.float32)
            buf_rew = np.zeros((T, N), dtype=np.float32)
            buf_val = np.zeros((T, N), dtype=np.float32)
            buf_done = np.zeros((T, N), dtype=np.float32)

            ep_returns = np.zeros(N, dtype=np.float32)
            ep_lengths = np.zeros(N, dtype=np.int32)

            for t in range(T):
                buf_obs[t] = obs
                with torch.no_grad():
                    o_t = torch.as_tensor(obs, device=device)
                    actions, logp, values = policy.act(o_t)
                actions_np = actions.cpu().numpy()
                actions_np = np.clip(actions_np, -1.0, 1.0)

                if use_vector:
                    next_obs, rewards, term, trunc, _infos = vec.step(actions_np)  # type: ignore[union-attr]
                    dones = np.logical_or(term, trunc)
                else:
                    out = env.step(actions_np[0])  # type: ignore[union-attr]
                    next_obs = out.obs[np.newaxis, :]
                    rewards = np.asarray([out.reward], dtype=np.float32)
                    dones = np.asarray([out.terminated or out.truncated])

                buf_act[t] = actions_np
                buf_logp[t] = logp.cpu().numpy()
                buf_rew[t] = rewards
                buf_val[t] = values.cpu().numpy()
                buf_done[t] = dones.astype(np.float32)

                ep_returns += rewards
                ep_lengths += 1
                for i in range(N):
                    if not dones[i]:
                        continue
                    logger.log_episode(
                        update=update,
                        episode=global_ep,
                        return_=float(ep_returns[i]),
                        length=int(ep_lengths[i]),
                    )
                    global_ep += 1
                    ep_returns[i] = 0.0
                    ep_lengths[i] = 0
                    # Auto-reset: иначе после первого падения все «эпизоды» length=1.
                    if use_vector:
                        next_obs[i] = vec.reset_one(i, seed=cfg.seed + global_ep + i)  # type: ignore[union-attr]
                    else:
                        next_obs[0] = env.reset(seed=cfg.seed + global_ep)  # type: ignore[union-attr]

                obs = np.asarray(next_obs, dtype=np.float32)
                timesteps += N

            with torch.no_grad():
                last_v = policy(torch.as_tensor(obs, device=device))[1].cpu().numpy()

            adv, ret = _compute_gae(
                buf_rew, buf_val, buf_done, last_v.astype(np.float32),
                gamma=cfg.gamma, lam=cfg.gae_lambda,
            )
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

            flat_obs = buf_obs.reshape(-1, OBSERVATION_DIM)
            flat_act = buf_act.reshape(-1, ACTION_DIM)
            flat_logp = buf_logp.reshape(-1)
            flat_adv = adv.reshape(-1)
            flat_ret = ret.reshape(-1)
            n_samples = flat_obs.shape[0]

            for _epoch in range(cfg.n_epochs):
                idx = np.random.permutation(n_samples)
                for start in range(0, n_samples, cfg.batch_size):
                    batch = idx[start : start + cfg.batch_size]
                    b_obs = torch.as_tensor(flat_obs[batch], device=device)
                    b_act = torch.as_tensor(flat_act[batch], device=device)
                    b_logp_old = torch.as_tensor(flat_logp[batch], device=device)
                    b_adv = torch.as_tensor(flat_adv[batch], device=device)
                    b_ret = torch.as_tensor(flat_ret[batch], device=device)

                    logp, value, entropy = policy.evaluate(b_obs, b_act)
                    ratio = torch.exp(logp - b_logp_old)
                    surr1 = ratio * b_adv
                    surr2 = torch.clamp(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * b_adv
                    policy_loss = -torch.min(surr1, surr2).mean()
                    value_loss = nn.functional.mse_loss(value, b_ret)
                    loss = policy_loss + 0.5 * value_loss - 0.01 * entropy.mean()

                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                    opt.step()

            recent = [
                float(r["return"])
                for r in logger.rows[-min(20, len(logger.rows)) :]
                if "return" in r
            ]
            # Раньше при пустом списке ставили 0.0 → ложный best-checkpoint.
            mean_ep_return = float(np.mean(recent)) if recent else float("-inf")
            if recent and mean_ep_return > best_return:
                best_return = mean_ep_return
                cfg.checkpoint.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "policy": policy.state_dict(),
                        "config": cfg,
                        "best_return": best_return,
                        "update": update,
                    },
                    cfg.checkpoint,
                )

            update += 1
            logger.log_update(
                update=update,
                timesteps=timesteps,
                total_timesteps=cfg.total_timesteps,
                mean_ep_return=mean_ep_return,
                best_return=best_return,
                episodes=global_ep,
            )
            if on_update is not None:
                on_update(
                    {
                        "update": update,
                        "timesteps": timesteps,
                        "total_timesteps": cfg.total_timesteps,
                        "mean_ep_return": mean_ep_return,
                        "best_return": best_return,
                        "episodes": global_ep,
                        "checkpoint": str(cfg.checkpoint),
                        "device": str(device),
                        "log_txt": str(logger.txt_path),
                    }
                )

            if view_every > 0 and update % view_every == 0:
                policy_cpu = ActorCritic(OBSERVATION_DIM, ACTION_DIM, hidden=cfg.hidden)
                policy_cpu.load_state_dict(policy.state_dict())
                if "live" in view_modes:
                    rollout_with_viewer(policy_cpu, steps=800, realtime=True)
                if "best" in view_modes and cfg.checkpoint.is_file():
                    data = torch.load(cfg.checkpoint, map_location="cpu", weights_only=False)
                    policy_cpu.load_state_dict(data["policy"])
                    rollout_with_viewer(policy_cpu, steps=1200, realtime=True)

            if update % 5 == 0:
                logger.write_return_svg()
                logger.flush_csv()

            if should_stop is not None and should_stop():
                break

    finally:
        if use_vector:
            vec.close()  # type: ignore[union-attr]
        try:
            logger.flush_csv()
            logger.write_return_svg()
            logger.write_summary()
        except Exception:
            logger.close()

    if not cfg.checkpoint.is_file():
        cfg.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"policy": policy.state_dict(), "config": cfg}, cfg.checkpoint)
    return cfg.checkpoint