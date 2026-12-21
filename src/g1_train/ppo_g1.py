"""PPO для G1 (``g1_env`` + контракт 73/29)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn as nn

from ant_train.logger import TrainLogger
from ant_train.ppo import ActorCritic
from ant_train.train import _compute_gae
from g1_env import G1Env, ScenarioConfig, SubprocVectorEnv
from g1_task import ACTION_DIM, OBSERVATION_DIM

from .viewer_g1 import rollout_g1_ppo_viewer

G1TaskName = Literal["stand_balance", "avoid_obstacles"]


@dataclass(frozen=True)
class G1PPOConfig:
    total_timesteps: int = 50_000
    n_envs: int = 4
    n_steps: int = 128
    n_epochs: int = 4
    batch_size: int = 256
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    lr: float = 3e-4
    hidden: int = 256
    action_scale: float = 10.0
    max_episode_steps: int = 200
    seed: int = 0
    task: G1TaskName = "stand_balance"
    log_dir: Path = field(default_factory=lambda: Path("g1_train_out"))
    checkpoint: Path = field(default_factory=lambda: Path("g1_train_out/g1_ppo.pt"))


def _save_ckpt(
    path: Path,
    policy: ActorCritic,
    cfg: G1PPOConfig,
    *,
    best_return: float,
    update: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "policy": policy.state_dict(),
            "robot": "g1",
            "obs_dim": OBSERVATION_DIM,
            "act_dim": ACTION_DIM,
            "hidden": cfg.hidden,
            "action_scale": cfg.action_scale,
            "task": cfg.task,
            "best_return": best_return,
            "update": update,
        },
        path,
    )


def train_g1_ppo(
    config: G1PPOConfig | None = None,
    *,
    view_modes: set[str] | None = None,
    view_every: int = 0,
) -> Path:
    cfg = config or G1PPOConfig()
    view_modes = view_modes or set()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    logger = TrainLogger(cfg.log_dir)
    policy = ActorCritic(OBSERVATION_DIM, ACTION_DIM, hidden=cfg.hidden).to(device)
    opt = torch.optim.Adam(policy.parameters(), lr=cfg.lr, eps=1e-5)

    scenario = ScenarioConfig(
        task=cfg.task,
        seed=cfg.seed,
        max_episode_steps=cfg.max_episode_steps,
        with_box=cfg.task == "avoid_obstacles",
    )

    best_return = float("-inf")
    global_ep = 0
    clip = cfg.action_scale

    use_vector = cfg.n_envs > 1
    vec = SubprocVectorEnv(cfg.n_envs, scenario) if use_vector else None
    env = G1Env(scenario) if not use_vector else None

    if use_vector:
        obs = vec.reset(seeds=[cfg.seed + i for i in range(cfg.n_envs)])  # type: ignore[union-attr]
    else:
        obs = env.reset(seed=cfg.seed)  # type: ignore[union-attr]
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
                actions_np = np.clip(actions.cpu().numpy() * cfg.action_scale, -clip, clip)

                if use_vector:
                    result = vec.step(actions_np)  # type: ignore[union-attr]
                    next_obs, rewards, term, trunc, _infos = (
                        result.obs,
                        result.rewards,
                        result.terminated,
                        result.truncated,
                        result.infos,
                    )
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
                    if dones[i]:
                        logger.log_episode(
                            update=update,
                            episode=global_ep,
                            return_=float(ep_returns[i]),
                            length=int(ep_lengths[i]),
                        )
                        global_ep += 1
                        ep_returns[i] = 0.0
                        ep_lengths[i] = 0

                obs = np.asarray(next_obs, dtype=np.float32)
                timesteps += N

            with torch.no_grad():
                last_v = policy(torch.as_tensor(obs, device=device))[1].cpu().numpy()

            adv, ret = _compute_gae(
                buf_rew,
                buf_val,
                buf_done,
                last_v.astype(np.float32),
                gamma=cfg.gamma,
                lam=cfg.gae_lambda,
            )
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

            flat_obs = buf_obs.reshape(-1, OBSERVATION_DIM)
            flat_act = (buf_act / cfg.action_scale).reshape(-1, ACTION_DIM)
            flat_logp = buf_logp.reshape(-1)
            flat_adv = adv.reshape(-1)
            flat_ret = ret.reshape(-1)
            n_samples = flat_obs.shape[0]

            for _ in range(cfg.n_epochs):
                perm = np.random.permutation(n_samples)
                for start in range(0, n_samples, cfg.batch_size):
                    batch = perm[start : start + cfg.batch_size]
                    b_obs = torch.as_tensor(flat_obs[batch], device=device)
                    b_act = torch.as_tensor(flat_act[batch], device=device)
                    b_logp_old = torch.as_tensor(flat_logp[batch], device=device)
                    b_adv = torch.as_tensor(flat_adv[batch], device=device)
                    b_ret = torch.as_tensor(flat_ret[batch], device=device)

                    logp, value, entropy = policy.evaluate(b_obs, b_act)
                    ratio = torch.exp(logp - b_logp_old)
                    surr1 = ratio * b_adv
                    surr2 = torch.clamp(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * b_adv
                    loss = (
                        -torch.min(surr1, surr2).mean()
                        + 0.5 * nn.functional.mse_loss(value, b_ret)
                        - 0.01 * entropy.mean()
                    )
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                    opt.step()

            recent = [r["return"] for r in logger.rows[-20:] if "return" in r]
            mean_ep = float(np.mean(recent)) if recent else 0.0
            if mean_ep > best_return:
                best_return = mean_ep
                _save_ckpt(cfg.checkpoint, policy, cfg, best_return=best_return, update=update)

            update += 1
            if view_every > 0 and update % view_every == 0:
                cpu = ActorCritic(OBSERVATION_DIM, ACTION_DIM, hidden=cfg.hidden)
                if "live" in view_modes:
                    cpu.load_state_dict(policy.state_dict())
                    rollout_g1_ppo_viewer(
                        cpu,
                        task=cfg.task,
                        action_scale=cfg.action_scale,
                        steps=min(600, cfg.max_episode_steps),
                        seed=cfg.seed,
                    )
                if "best" in view_modes and cfg.checkpoint.is_file():
                    data = torch.load(cfg.checkpoint, map_location="cpu", weights_only=False)
                    cpu.load_state_dict(data["policy"])
                    rollout_g1_ppo_viewer(
                        cpu,
                        task=cfg.task,
                        action_scale=cfg.action_scale,
                        steps=min(800, cfg.max_episode_steps),
                        seed=cfg.seed,
                    )

            if update % 5 == 0:
                logger.write_return_svg()
                logger.flush_csv()

    finally:
        if use_vector:
            vec.close()  # type: ignore[union-attr]

    logger.flush_csv()
    path = cfg.log_dir / "learning_curve.svg"
    from ant_train.plot_returns import write_return_curve_svg

    ep_rows = [r for r in logger.rows if "return" in r]
    if ep_rows:
        write_return_curve_svg(
            path,
            [int(r["episode"]) for r in ep_rows],
            [float(r["return"]) for r in ep_rows],
            title=f"G1 PPO ({cfg.task})",
        )
    logger.write_summary()
    if not cfg.checkpoint.is_file():
        _save_ckpt(cfg.checkpoint, policy, cfg, best_return=best_return, update=update)
    return cfg.checkpoint