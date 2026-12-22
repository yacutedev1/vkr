"""Универсальная среда для Hopper / Walker2d / HalfCheetah."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from loco_assets import xml_path
from loco_env.specs import LocoSpec, get_loco_spec


@dataclass(frozen=True)
class LocoStepResult:
    obs: np.ndarray
    reward: float
    terminated: bool
    truncated: bool
    info: dict[str, Any]


def load_loco_model(robot_id: str) -> tuple[mujoco.MjModel, mujoco.MjData, LocoSpec]:
    spec = get_loco_spec(robot_id)
    path = xml_path(spec.id)
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    if int(model.nu) != spec.action_dim:
        raise RuntimeError(
            f"{spec.id}: nu={model.nu} != action_dim={spec.action_dim} (проверьте XML)"
        )
    return model, data, spec


class LocoWalkEnv:
    """Headless locomotion: бег/прыжки вперёд (+X), награда Gym-style."""

    def __init__(
        self,
        robot_id: str,
        *,
        max_episode_steps: int | None = None,
        frame_skip: int | None = None,
    ) -> None:
        self.model, self.data, self.spec = load_loco_model(robot_id)
        self.robot_id = self.spec.id
        self.max_episode_steps = int(max_episode_steps or self.spec.max_episode_steps)
        self.frame_skip = max(1, int(frame_skip or self.spec.frame_skip))
        self._step_count = 0
        self._x_before = 0.0
        self._torso_body_id = int(self.model.body("torso").id)
        # Проверка размерности obs
        probe = self._get_obs()
        if probe.size != self.spec.observation_dim:
            raise RuntimeError(
                f"{self.robot_id}: obs_dim={probe.size} != spec {self.spec.observation_dim} "
                f"(nq={self.model.nq} nv={self.model.nv})"
            )

    @property
    def observation_dim(self) -> int:
        return self.spec.observation_dim

    @property
    def action_dim(self) -> int:
        return self.spec.action_dim

    @property
    def control_dt(self) -> float:
        return float(self.model.opt.timestep) * float(self.frame_skip)

    def _get_obs(self) -> np.ndarray:
        qpos = np.array(self.data.qpos, dtype=float)
        qvel = np.clip(np.array(self.data.qvel, dtype=float), -10.0, 10.0)
        return np.concatenate([qpos[self.spec.exclude_qpos :], qvel], dtype=np.float32)

    def _torso_height(self) -> float:
        # У slide-root высота мира = body xpos (qpos[z] — смещение от XML pos).
        return float(self.data.xpos[self._torso_body_id, 2])

    def _is_healthy(self) -> bool:
        state = np.concatenate([self.data.qpos, self.data.qvel])
        if not np.all(np.isfinite(state)):
            return False
        if self.spec.healthy_z is not None:
            z = self._torso_height()
            if not (self.spec.healthy_z[0] < z < self.spec.healthy_z[1]):
                return False
        if self.spec.healthy_angle is not None:
            ang = float(self.data.qpos[self.spec.angle_index])
            if not (self.spec.healthy_angle[0] < ang < self.spec.healthy_angle[1]):
                return False
        return True

    def reset(self, *, seed: int | None = None) -> np.ndarray:
        mujoco.mj_resetData(self.model, self.data)
        # Hopper/Walker: высота задана body pos в XML (qpos rootz=0 → z≈1.25).
        if seed is not None:
            rng = np.random.default_rng(seed)
            noise = float(self.spec.reset_noise_scale)
            self.data.qpos[:] = self.data.qpos + rng.uniform(-noise, noise, size=self.model.nq)
            self.data.qvel[:] = self.data.qvel + rng.uniform(-noise, noise, size=self.model.nv)
        mujoco.mj_forward(self.model, self.data)
        self._step_count = 0
        self._x_before = float(self.data.qpos[0])
        return self._get_obs()

    def step(self, action: np.ndarray) -> LocoStepResult:
        action = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        if action.size != self.model.nu:
            raise ValueError(f"action size {action.size} != nu {self.model.nu}")
        self.data.ctrl[:] = action
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
        self._step_count += 1

        x_after = float(self.data.qpos[0])
        dt = self.control_dt
        x_velocity = (x_after - self._x_before) / dt
        self._x_before = x_after

        forward = float(self.spec.forward_reward_weight) * float(x_velocity)
        ctrl_cost = float(self.spec.ctrl_cost_weight) * float(np.sum(np.square(action)))
        healthy = self._is_healthy()
        healthy_reward = float(self.spec.healthy_reward) if healthy else 0.0
        reward = float(forward + healthy_reward - ctrl_cost)

        terminated = bool(self.spec.terminate_when_unhealthy and not healthy)
        truncated = self._step_count >= self.max_episode_steps
        return LocoStepResult(
            obs=self._get_obs(),
            reward=reward,
            terminated=terminated,
            truncated=truncated,
            info={
                "x_pos": x_after,
                "x_velocity": x_velocity,
                "forward_reward": forward,
                "healthy_reward": healthy_reward,
                "ctrl_cost": ctrl_cost,
                "healthy": healthy,
                "robot": self.robot_id,
            },
        )
