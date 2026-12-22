"""Ant locomotion — Gymnasium Ant-v4 reward/obs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from ant_assets import ANT_XML
from ant_assets.runtime import is_frozen

CONTRACT_VERSION = "ant_obs_v2"
REWARD_VERSION = "ant_reward_v6_gym"
ACTION_DIM = 8
# qpos without x,y (13) + qvel (14)
OBSERVATION_DIM = 27

# Gymnasium Ant-v4: 5 физ. шагов на одно действие.
FRAME_SKIP = 5
_CTRL_WEIGHT = 0.5
_CONTACT_WEIGHT = 5e-4
_HEALTHY_Z = (0.2, 1.0)
_HEALTHY_REWARD = 1.0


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
    data.qpos[4:7] = 0.0
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)


def _normalize_quat(qpos: np.ndarray) -> None:
    quat = qpos[3:7]
    n = float(np.linalg.norm(quat))
    if n < 1e-8:
        qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0])
    else:
        qpos[3:7] = quat / n


class AntWalkEnv:
    """Headless Ant: бег вперёд (+X), награда как в Gymnasium Ant-v4."""

    def __init__(
        self,
        *,
        max_episode_steps: int = 1000,
        frame_skip: int = FRAME_SKIP,
    ) -> None:
        self.model, self.data = load_ant()
        self.max_episode_steps = int(max_episode_steps)
        self.frame_skip = max(1, int(frame_skip))
        self._step_count = 0
        self._x_before = 0.0

    @property
    def observation_dim(self) -> int:
        return OBSERVATION_DIM

    @property
    def action_dim(self) -> int:
        return ACTION_DIM

    @property
    def control_dt(self) -> float:
        return float(self.model.opt.timestep) * float(self.frame_skip)

    def _get_obs(self) -> np.ndarray:
        qpos = np.array(self.data.qpos, dtype=float)
        qvel = np.clip(np.array(self.data.qvel, dtype=float), -10.0, 10.0)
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
            rng = np.random.default_rng(seed)
            self.data.qpos[:] = self.data.qpos + rng.standard_normal(self.model.nq) * 0.01
            _normalize_quat(self.data.qpos)
            self.data.qvel[:] = self.data.qvel + 0.01 * rng.standard_normal(self.model.nv)
            mujoco.mj_forward(self.model, self.data)
        self._step_count = 0
        self._x_before = float(self.data.qpos[0])
        return self._get_obs()

    def step(self, action: np.ndarray) -> AntStepResult:
        action = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        self.data.ctrl[:] = action
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
        self._step_count += 1

        x_after = float(self.data.qpos[0])
        y_after = float(self.data.qpos[1])
        dt = self.control_dt
        x_velocity = (x_after - self._x_before) / dt
        self._x_before = x_after

        # Gymnasium Ant-v4: forward = dx/dt, без clip/scale.
        forward = float(x_velocity)
        ctrl_cost = _CTRL_WEIGHT * float(np.sum(np.square(action)))
        # Важно: clip contact forces, иначе cfrc раздувает штраф и обучение ломается.
        contact_cost = _CONTACT_WEIGHT * float(
            np.sum(np.square(np.clip(self.data.cfrc_ext, -1.0, 1.0)))
        )

        healthy = self._is_healthy()
        healthy_reward = _HEALTHY_REWARD if healthy else 0.0
        reward = float(forward + healthy_reward - ctrl_cost - contact_cost)

        terminated = not healthy
        truncated = self._step_count >= self.max_episode_steps
        return AntStepResult(
            obs=self._get_obs(),
            reward=reward,
            terminated=terminated,
            truncated=truncated,
            info={
                "x_pos": x_after,
                "y_pos": y_after,
                "x_velocity": x_velocity,
                "forward_reward": forward,
                "healthy_reward": healthy_reward,
                "ctrl_cost": ctrl_cost,
                "contact_cost": contact_cost,
                "healthy": healthy,
            },
        )
