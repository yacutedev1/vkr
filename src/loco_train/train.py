"""PPO для Hopper / Walker2d / HalfCheetah (тот же ActorCritic, что у Ant)."""

from __future__ import annotations

import shutil
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from ant_train.logger import TrainLogger
from ant_train.ppo import ActorCritic
from ant_train.train import _compute_gae
from loco_env import LocoVectorEnv, LocoWalkEnv, get_loco_spec
from loco_train.viewer import rollout_loco_viewer


@dataclass(frozen=True)
class LocoPPOConfig:
    robot: str = "hopper"
    total_timesteps: int = 200_000
    n_envs: int = 4
    n_steps: int = 256
    n_epochs: int = 4
    batch_size: int = 256
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    lr: float = 3e-4
    entropy_coef: float = 0.01
    hidden: int = 256
    max_episode_steps: int = 1000
    seed: int = 0
    log_dir: Path = field(default_factory=lambda: Path("sim_lab_hopper"))
    checkpoint: Path = field(default_factory=lambda: Path("sim_lab_hopper/hopper_ppo.pt"))
    resume_from: Path | None = None
    eval_every: int = 5
    eval_steps: int = 400


def _save_ckpt(
    path: Path,
    policy: ActorCritic,
    cfg: LocoPPOConfig,
    *,
    obs_dim: int,
    act_dim: int,
    reward_version: str,
    best_return: float,
    best_x: float,
    update: int,
    also_best_alias: bool = True,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "policy": policy.state_dict(),
        "config": cfg,
        "robot": cfg.robot,
        "obs_dim": obs_dim,
        "act_dim": act_dim,
        "hidden": cfg.hidden,
        "reward_version": reward_version,
        "best_return": best_return,
        "best_x": best_x,
        "update": update,
    }
    torch.save(payload, path)
    if also_best_alias:
        best_alias = path.parent / "best.pt"
        if best_alias.resolve() != path.resolve():
            torch.save(payload, best_alias)


def _deterministic_rollout(
    policy: ActorCritic,
    device: torch.device,
    robot_id: str,
    *,
    steps: int = 400,
) -> tuple[float, float, int]:
    env = LocoWalkEnv(robot_id, max_episode_steps=steps)
    obs = env.reset(seed=123)
    x0 = float(env.data.qpos[0])
    total = 0.0
    was_training = policy.training
    policy.eval()
    with torch.no_grad():
        for _ in range(steps):
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            mean, _ = policy(obs_t)
            action = mean.squeeze(0).detach().cpu().numpy()
            out = env.step(action)
            total += float(out.reward)
            obs = out.obs
            if out.terminated or out.truncated:
                break
    if was_training:
        policy.train()
    return total, float(env.data.qpos[0]) - x0, int(env._step_count)


def train_loco_ppo(
    config: LocoPPOConfig | None = None,
    *,
    view_modes: set[str] | None = None,
    view_every: int = 0,
    on_update: Callable[[dict[str, Any]], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> Path:
    cfg = config or LocoPPOConfig()
    spec = get_loco_spec(cfg.robot)
    view_modes = view_modes or set()
    view_every = int(view_every)
    obs_dim = spec.observation_dim
    act_dim = spec.action_dim

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logger = TrainLogger(cfg.log_dir)
    policy = ActorCritic(obs_dim, act_dim, hidden=cfg.hidden, log_std_init=-0.5).to(device)
    opt = torch.optim.Adam(policy.parameters(), lr=cfg.lr, eps=1e-5)

    best_return = float("-inf")
    best_x = float("-inf")
    global_ep = 0
    if cfg.resume_from is not None:
        resume_path = Path(cfg.resume_from)
        if not resume_path.is_file():
            raise FileNotFoundError(f"resume checkpoint не найден: {resume_path}")
        data = torch.load(resume_path, map_location=device, weights_only=False)
        if "policy" not in data:
            raise ValueError(f"в {resume_path} нет ключа 'policy'")
        got_robot = str(data.get("robot") or "")
        if got_robot and got_robot != cfg.robot:
            raise ValueError(f"чекпоинт для «{got_robot}», выбран «{cfg.robot}»")
        old_reward = str(data.get("reward_version") or "")
        if old_reward and old_reward != spec.reward_version:
            raise ValueError(
                f"чекпоинт {old_reward}, сейчас {spec.reward_version}. Очистите resume."
            )
        policy.load_state_dict(data["policy"])
        if "best_return" in data:
            try:
                best_return = float(data["best_return"])
            except (TypeError, ValueError):
                pass
        if "best_x" in data:
            try:
                best_x = float(data["best_x"])
            except (TypeError, ValueError):
                pass
        logger._write_txt(f"# resume_from={resume_path}\n")

    use_vector = cfg.n_envs > 1
    if use_vector:
        vec = LocoVectorEnv(cfg.robot, cfg.n_envs, max_episode_steps=cfg.max_episode_steps)
        env = None
    else:
        vec = None
        env = LocoWalkEnv(cfg.robot, max_episode_steps=cfg.max_episode_steps)

    obs = (
        vec.reset([cfg.seed + i for i in range(cfg.n_envs)])  # type: ignore[union-attr]
        if use_vector
        else env.reset(seed=cfg.seed)  # type: ignore[union-attr]
    )
    obs = np.asarray(obs, dtype=np.float32)
    if obs.ndim == 1:
        obs = obs[np.newaxis, :]

    timesteps = 0
    update = 0
    ep_returns = np.zeros(cfg.n_envs, dtype=np.float32)
    ep_lengths = np.zeros(cfg.n_envs, dtype=np.int32)

    try:
        while timesteps < cfg.total_timesteps:
            T, N = cfg.n_steps, cfg.n_envs
            buf_obs = np.zeros((T, N, obs_dim), dtype=np.float32)
            buf_act = np.zeros((T, N, act_dim), dtype=np.float32)
            buf_logp = np.zeros((T, N), dtype=np.float32)
            buf_rew = np.zeros((T, N), dtype=np.float32)
            buf_val = np.zeros((T, N), dtype=np.float32)
            buf_done = np.zeros((T, N), dtype=np.float32)

            for t in range(T):
                buf_obs[t] = obs
                with torch.no_grad():
                    o_t = torch.as_tensor(obs, device=device)
                    actions, logp, values = policy.act(o_t)
                actions_raw = actions.cpu().numpy()
                actions_env = np.clip(actions_raw, -1.0, 1.0)

                if use_vector:
                    next_obs, rewards, term, trunc, _infos = vec.step(actions_env)  # type: ignore[union-attr]
                    dones = np.logical_or(term, trunc)
                else:
                    out = env.step(actions_env[0])  # type: ignore[union-attr]
                    next_obs = out.obs[np.newaxis, :]
                    rewards = np.asarray([out.reward], dtype=np.float32)
                    dones = np.asarray([out.terminated or out.truncated])

                buf_act[t] = actions_raw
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
                    if use_vector:
                        next_obs[i] = vec.reset_one(i, seed=cfg.seed + global_ep + i)  # type: ignore[union-attr]
                    else:
                        next_obs[0] = env.reset(seed=cfg.seed + global_ep)  # type: ignore[union-attr]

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

            flat_obs = buf_obs.reshape(-1, obs_dim)
            flat_act = buf_act.reshape(-1, act_dim)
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
                    loss = policy_loss + 0.5 * value_loss - cfg.entropy_coef * entropy.mean()

                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                    opt.step()

            recent = [float(r["return"]) for r in logger.rows if "return" in r][-20:]
            mean_ep_return = float(np.mean(recent)) if recent else float("-inf")
            recent_len = [float(r["length"]) for r in logger.rows if "length" in r][-20:]
            mean_ep_length = float(np.mean(recent_len)) if recent_len else 0.0
            det_x = best_x if best_x > float("-inf") else 0.0

            if cfg.eval_every > 0 and update % cfg.eval_every == 0:
                det_return, det_x, det_steps = _deterministic_rollout(
                    policy, device, cfg.robot, steps=cfg.eval_steps
                )
                score = det_return if det_steps >= int(0.3 * cfg.eval_steps) else det_return - 50.0
                logger.log_scalar(update=update, key="eval_x", value=float(det_x))
                logger.log_scalar(update=update, key="eval_return", value=float(det_return))
                if score > best_return:
                    best_return = score
                    best_x = det_x
                    _save_ckpt(
                        cfg.checkpoint,
                        policy,
                        cfg,
                        obs_dim=obs_dim,
                        act_dim=act_dim,
                        reward_version=spec.reward_version,
                        best_return=best_return,
                        best_x=best_x,
                        update=update,
                    )
                    try:
                        from sim_runtime.iterations import save_iteration_snapshot

                        save_iteration_snapshot(
                            cfg.log_dir,
                            cfg.checkpoint,
                            update=update,
                            metric_name="x_distance",
                            metric_value=float(best_x),
                        )
                    except Exception:
                        pass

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
                        "mean_ep_length": mean_ep_length,
                        "best_return": best_return,
                        "best_x": float(best_x) if best_x > float("-inf") else 0.0,
                        "primary_metric": "x_distance",
                        "primary_value": float(best_x) if best_x > float("-inf") else float(det_x),
                        "episodes": global_ep,
                        "checkpoint": str(cfg.checkpoint),
                        "device": str(device),
                        "log_txt": str(logger.txt_path),
                        "robot": cfg.robot,
                    }
                )

            if view_every > 0 and update % view_every == 0 and "live" in view_modes:
                cpu = ActorCritic(obs_dim, act_dim, hidden=cfg.hidden)
                cpu.load_state_dict(policy.state_dict())
                rollout_loco_viewer(cpu, cfg.robot, steps=300, realtime=True)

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

    br = best_return if best_return > float("-inf") else 0.0
    bx = best_x if best_x > float("-inf") else 0.0
    if not cfg.checkpoint.is_file():
        _save_ckpt(
            cfg.checkpoint,
            policy,
            cfg,
            obs_dim=obs_dim,
            act_dim=act_dim,
            reward_version=spec.reward_version,
            best_return=br,
            best_x=bx,
            update=update,
        )
    last_path = cfg.log_dir / "last.pt"
    _save_ckpt(
        last_path,
        policy,
        cfg,
        obs_dim=obs_dim,
        act_dim=act_dim,
        reward_version=spec.reward_version,
        best_return=br,
        best_x=bx,
        update=update,
        also_best_alias=False,
    )
    if cfg.checkpoint.is_file():
        best_alias = cfg.log_dir / "best.pt"
        if not best_alias.is_file() or best_alias.resolve() != cfg.checkpoint.resolve():
            try:
                shutil.copy2(cfg.checkpoint, best_alias)
            except OSError:
                pass
    return cfg.checkpoint
