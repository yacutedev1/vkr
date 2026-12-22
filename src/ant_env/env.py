"""Ant locomotion (Gymnasium Ant-v4 style reward/obs)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from ant_assets import ANT_XML
from ant_assets.runtime import is_frozen

CONTRACT_VERSION = "ant_obs_v1"
ACTION_DIM = 8
# qpos without x,y (13) + qvel (14)
OBSERVATION_DIM = 27

# Gymnasium Ant-v4 uses 0.5; для учебного прогона чуть мягче — иначе ctrl-штраф
# часто перекрывает forward+healthy и return долго остаётся сильно отрицательным.
_CTRL_WEIGHT = 0.05
_CONTACT_WEIGHT = 5e-4
_HEALTHY_Z = (0.2, 1.0)
_FORWARD_SCALE = 1.0


@dataclass(frozen=True)
class AntStepResult:
    obs: np.ndarray
    reward: float
    terminated: bool
    truncated: bool
    info: dict[str, Any]


def load_ant() -> tuple[mujoco.MjModel, mujoco.MjData]:
    path = ANT_XML
    if not path.is_file():
        raise FileNotFoundError(f"Ant MJCF not found: {path}")
    if is_frozen():
        model = mujoco.MjModel.from_xml_string(path.read_text(encoding="utf-8"))
    else:
        model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    return model, data


def _default_reset_pose(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    mujoco.mj_resetData(model, data)
    data.qpos[2] = 0.75
    data.qpos[3] = 1.0
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)


class AntWalkEnv:
    """Headless Ant: научиться бежать вперёд (+X)."""

    def __init__(self, *, max_episode_steps: int = 1000) -> None:
        self.model, self.data = load_ant()
        self.max_episode_steps = int(max_episode_steps)
        self._step_count = 0
        self._x_before = 0.0

    @property
    def observation_dim(self) -> int:
        return OBSERVATION_DIM

    @property
    def action_dim(self) -> int:
        return ACTION_DIM

    def _get_obs(self) -> np.ndarray:
        qpos = np.array(self.data.qpos, dtype=float)
        qvel = np.array(self.data.qvel, dtype=float)
        return np.concatenate([qpos[2:], qvel], dtype=np.float32)

    def _is_healthy(self) -> bool:
        state = np.concatenate([self.data.qpos, self.data.qvel])
        if not np.all(np.isfinite(state)):
            return False
        z = float(self.data.qpos[2])
        return _HEALTHY_Z[0] < z < _HEALTHY_Z[1]

    def reset(self, *, seed: int | None = None) -> np.ndarray:
        _default_reset_pose(self.model, self.data)
        if seed is not None:
            self.data.qpos += np.random.default_rng(seed).standard_normal(self.model.nq) * 0.01
            mujoco.mj_forward(self.model, self.data)
        self._step_count = 0
        self._x_before = float(self.data.qpos[0])
        return self._get_obs()

    def step(self, action: np.ndarray) -> AntStepResult:
        action = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        self.data.ctrl[:] = action
        mujoco.mj_step(self.model, self.data)
        self._step_count += 1

        x_after = float(self.data.qpos[0])
        dt = float(self.model.opt.timestep)
        forward = _FORWARD_SCALE * (x_after - self._x_before) / dt
        self._x_before = x_after

        ctrl_cost = _CTRL_WEIGHT * float(np.sum(np.square(action)))
        contact_cost = _CONTACT_WEIGHT * float(np.sum(np.square(self.data.cfrc_ext[1:])))

        healthy = self._is_healthy()
        reward = float(forward + (1.0 if healthy else 0.0) - ctrl_cost - contact_cost)

        terminated = not healthy
        truncated = self._step_count >= self.max_episode_steps
        return AntStepResult(
            obs=self._get_obs(),
            reward=reward,
            terminated=terminated,
            truncated=truncated,
            info={
                "x_pos": x_after,
                "forward_reward": forward,
                "healthy": healthy,
            },
        )