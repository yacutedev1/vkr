"""Гауссова политика: mean = tanh(MLP(obs)) * scale, фиксируемый log_std."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

from g1_task import ACTION_DIM, OBSERVATION_DIM, Action, Observation, TaskContract

from .checkpoint import load_checkpoint, save_checkpoint
from .mlp import MLP

LOG_2PI = float(np.log(2.0 * np.pi))


class MlpPolicy:
    """Диагональный Gaussian actor + value-baseline (скалярный critic)."""

    def __init__(
        self,
        obs_dim: int = OBSERVATION_DIM,
        act_dim: int = ACTION_DIM,
        *,
        hidden: int = 64,
        action_scale: float = 10.0,
        log_std_init: float = -1.0,
        seed: int = 0,
    ) -> None:
        if obs_dim <= 0 or act_dim <= 0:
            raise ValueError("obs_dim and act_dim must be > 0")
        if hidden <= 0:
            raise ValueError("hidden must be > 0")
        if action_scale <= 0:
            raise ValueError("action_scale must be > 0")

        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.hidden = int(hidden)
        self.action_scale = float(action_scale)
        self.rng = np.random.default_rng(seed)

        self.actor = MLP([self.obs_dim, self.hidden, self.act_dim], self.rng)
        self.critic = MLP([self.obs_dim, self.hidden, 1], self.rng)
        self.log_std = np.full(self.act_dim, float(log_std_init), dtype=np.float64)

    @property
    def std(self) -> np.ndarray:
        return np.exp(self.log_std)

    def _mean_from_raw(self, raw: np.ndarray) -> np.ndarray:
        return np.tanh(raw) * self.action_scale

    def mean(self, obs: np.ndarray) -> np.ndarray:
        raw, _ = self.actor.forward(obs)
        return self._mean_from_raw(raw.reshape(-1))

    def value(self, obs: np.ndarray) -> float:
        v, _ = self.critic.forward(obs)
        return float(v.reshape(-1)[0])

    def act(
        self,
        obs: np.ndarray,
        *,
        deterministic: bool = False,
    ) -> tuple[np.ndarray, float, float]:
        """Сэмпл действия. Возвращает ``(action, log_prob, value)``."""
        obs = np.asarray(obs, dtype=np.float64).reshape(-1)
        if obs.shape != (self.obs_dim,):
            raise ValueError(f"obs shape {obs.shape} != ({self.obs_dim},)")
        raw, _ = self.actor.forward(obs)
        mean = self._mean_from_raw(raw.reshape(-1))
        std = self.std
        if deterministic:
            action = mean
        else:
            action = mean + std * self.rng.normal(size=self.act_dim)
        log_prob = self.log_prob(mean, action)
        value = self.value(obs)
        return action.astype(np.float64), float(log_prob), float(value)

    def log_prob(self, mean: np.ndarray, action: np.ndarray) -> float:
        std = self.std
        z = (action - mean) / std
        return float(-0.5 * np.sum(z * z + 2.0 * self.log_std + LOG_2PI))

    def update_actor(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        advantage: float,
        lr: float,
    ) -> None:
        """Один шаг REINFORCE: ``∇θ log π(a|s) * A`` (максимизация)."""
        obs = np.asarray(obs, dtype=np.float64).reshape(-1)
        action = np.asarray(action, dtype=np.float64).reshape(-1)
        raw, acts = self.actor.forward(obs)
        raw = raw.reshape(-1)
        tanh_raw = np.tanh(raw)
        mean = tanh_raw * self.action_scale
        std = self.std

        # d logπ / d mean = (a - mean) / std^2
        d_mean = (action - mean) / (std * std)
        # mean = action_scale * tanh(raw) → d mean / d raw = action_scale * (1 - tanh^2)
        d_raw = d_mean * self.action_scale * (1.0 - tanh_raw * tanh_raw)
        # ascent: maximize advantage * logπ → gradient ascent
        grads = self.actor.backward(acts, (-advantage) * d_raw.reshape(1, -1))
        # note: apply_grads does W -= lr * g, so negate advantage above for ascent
        # Wait: we want W += lr * advantage * d_logπ/dW
        # d_logπ/d raw = d_mean * d_mean/d_raw = d_raw above
        # backward with d_out = dL/dy. If L = -advantage * logπ (minimize), then
        # dL/draw = -advantage * d_logπ/draw
        # apply: W -= lr * dL/dW = W += lr * advantage * d_logπ/dW  ✓
        self.actor.apply_grads(grads, lr)

        # log_std: d logπ / d log_std = -1 + ((a-mean)/std)^2
        d_log_std = -1.0 + ((action - mean) / std) ** 2
        self.log_std += lr * advantage * d_log_std
        self.log_std = np.clip(self.log_std, -5.0, 1.0)

    def update_critic(self, obs: np.ndarray, target: float, lr: float) -> float:
        """MSE шаг: ``(V(s) - G)^2``. Возвращает loss."""
        obs = np.asarray(obs, dtype=np.float64).reshape(-1)
        v, acts = self.critic.forward(obs)
        pred = float(v.reshape(-1)[0])
        err = pred - float(target)
        grads = self.critic.backward(acts, np.array([[err]], dtype=np.float64))
        self.critic.apply_grads(grads, lr)
        return 0.5 * err * err

    def save(self, path: str | Path, *, meta: dict | None = None) -> Path:
        return save_checkpoint(path, self, meta=meta)

    @classmethod
    def load(cls, path: str | Path) -> tuple[MlpPolicy, dict]:
        return load_checkpoint(path)


def policy_action_fn(
    policy: MlpPolicy,
    contract: TaskContract,
    *,
    deterministic: bool = True,
) -> Callable[[Observation, int], Action]:
    """``ActionFn`` для ``run_episode`` / демо."""

    def _fn(obs: Observation, _t: int) -> Action:
        action, _, _ = policy.act(obs.as_vector(), deterministic=deterministic)
        return contract.make_action(action)

    return _fn
