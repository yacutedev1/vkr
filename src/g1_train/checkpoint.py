"""Сохранение / загрузка чекпоинта numpy MLP (``.npz``)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from .policy import MlpPolicy

CHECKPOINT_FORMAT = "g1_train_mlp_v1"


def policy_state_dict(policy: MlpPolicy) -> dict[str, Any]:
    """Сериализация весов для broadcast в sim workers (без записи на диск)."""
    n_actor = len(policy.actor.weights)
    n_critic = len(policy.critic.weights)
    state: dict[str, Any] = {
        "format": CHECKPOINT_FORMAT,
        "obs_dim": policy.obs_dim,
        "act_dim": policy.act_dim,
        "hidden": policy.hidden,
        "action_scale": policy.action_scale,
        "log_std": policy.log_std.copy(),
        "actor_n_layers": n_actor,
        "critic_n_layers": n_critic,
    }
    for i, (W, b) in enumerate(zip(policy.actor.weights, policy.actor.biases)):
        state[f"actor_W{i}"] = np.asarray(W, dtype=np.float64).copy()
        state[f"actor_b{i}"] = np.asarray(b, dtype=np.float64).copy()
    for i, (W, b) in enumerate(zip(policy.critic.weights, policy.critic.biases)):
        state[f"critic_W{i}"] = np.asarray(W, dtype=np.float64).copy()
        state[f"critic_b{i}"] = np.asarray(b, dtype=np.float64).copy()
    return state


def load_policy_from_state(state: dict[str, Any]) -> MlpPolicy:
    """Восстановить политику из ``policy_state_dict``."""
    from .policy import MlpPolicy

    fmt = state.get("format", CHECKPOINT_FORMAT)
    if fmt != CHECKPOINT_FORMAT:
        raise ValueError(f"unknown policy state format {fmt!r}")
    obs_dim = int(state["obs_dim"])
    act_dim = int(state["act_dim"])
    hidden = int(state["hidden"])
    action_scale = float(state["action_scale"])
    policy = MlpPolicy(
        obs_dim,
        act_dim,
        hidden=hidden,
        action_scale=action_scale,
        seed=0,
    )
    n_actor = int(state["actor_n_layers"])
    n_critic = int(state["critic_n_layers"])
    actor_W = [np.asarray(state[f"actor_W{i}"], dtype=np.float64) for i in range(n_actor)]
    actor_b = [np.asarray(state[f"actor_b{i}"], dtype=np.float64) for i in range(n_actor)]
    critic_W = [np.asarray(state[f"critic_W{i}"], dtype=np.float64) for i in range(n_critic)]
    critic_b = [np.asarray(state[f"critic_b{i}"], dtype=np.float64) for i in range(n_critic)]
    policy.actor.load_params(actor_W, actor_b)
    policy.critic.load_params(critic_W, critic_b)
    policy.log_std = np.asarray(state["log_std"], dtype=np.float64).copy()
    return policy


def save_checkpoint(
    path: str | Path,
    policy: MlpPolicy,
    *,
    meta: dict[str, Any] | None = None,
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format": np.array(CHECKPOINT_FORMAT),
        "obs_dim": np.int64(policy.obs_dim),
        "act_dim": np.int64(policy.act_dim),
        "hidden": np.int64(policy.hidden),
        "action_scale": np.float64(policy.action_scale),
        "log_std": np.asarray(policy.log_std, dtype=np.float64),
        "actor_n_layers": np.int64(len(policy.actor.weights)),
        "critic_n_layers": np.int64(len(policy.critic.weights)),
    }
    for i, (W, b) in enumerate(zip(policy.actor.weights, policy.actor.biases)):
        payload[f"actor_W{i}"] = np.asarray(W, dtype=np.float64)
        payload[f"actor_b{i}"] = np.asarray(b, dtype=np.float64)
    for i, (W, b) in enumerate(zip(policy.critic.weights, policy.critic.biases)):
        payload[f"critic_W{i}"] = np.asarray(W, dtype=np.float64)
        payload[f"critic_b{i}"] = np.asarray(b, dtype=np.float64)
    if meta:
        for key, value in meta.items():
            payload[f"meta_{key}"] = np.asarray(value)
    np.savez_compressed(out, **payload)
    return out


def load_checkpoint(path: str | Path) -> tuple[MlpPolicy, dict[str, Any]]:
    from .policy import MlpPolicy

    src = Path(path)
    data = np.load(src, allow_pickle=False)
    fmt = str(data["format"])
    if fmt != CHECKPOINT_FORMAT:
        raise ValueError(f"unknown checkpoint format {fmt!r}; expected {CHECKPOINT_FORMAT!r}")

    obs_dim = int(data["obs_dim"])
    act_dim = int(data["act_dim"])
    hidden = int(data["hidden"])
    action_scale = float(data["action_scale"])
    policy = MlpPolicy(
        obs_dim,
        act_dim,
        hidden=hidden,
        action_scale=action_scale,
        seed=0,
    )
    n_actor = int(data["actor_n_layers"])
    n_critic = int(data["critic_n_layers"])
    actor_W = [np.asarray(data[f"actor_W{i}"], dtype=np.float64) for i in range(n_actor)]
    actor_b = [np.asarray(data[f"actor_b{i}"], dtype=np.float64) for i in range(n_actor)]
    critic_W = [np.asarray(data[f"critic_W{i}"], dtype=np.float64) for i in range(n_critic)]
    critic_b = [np.asarray(data[f"critic_b{i}"], dtype=np.float64) for i in range(n_critic)]
    policy.actor.load_params(actor_W, actor_b)
    policy.critic.load_params(critic_W, critic_b)
    policy.log_std = np.asarray(data["log_std"], dtype=np.float64).copy()
    if policy.log_std.shape != (act_dim,):
        raise ValueError(f"log_std shape {policy.log_std.shape} != ({act_dim},)")

    meta: dict[str, Any] = {"format": fmt, "path": str(src)}
    for key in data.files:
        if key.startswith("meta_"):
            meta[key[5:]] = np.asarray(data[key]).item() if data[key].shape == () else np.asarray(data[key])
    return policy, meta
