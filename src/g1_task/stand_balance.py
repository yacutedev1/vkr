"""MVP-задача: удержание стойки (StandBalance).

Наблюдение и действие — как в ``TaskContract`` (суставы 0..28 + primary IMU,
``ctrl`` длины 29). Награда по устойчивости; конец — падение или ``max_steps``.
Обучение политики и Warp сюда не входят.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import mujoco
import numpy as np

from .contract import Action, Observation, TaskContract
from .reward_shaping import StandBalanceRewardConfig, reward_from_kinematics

PELVIC_BODY = "pelvis"
DEFAULT_FALL_HEIGHT = 0.45
DEFAULT_FALL_UPRIGHT = 0.35
DEFAULT_TARGET_HEIGHT = 0.793
DEFAULT_ANG_VEL_SCALE = 0.25
DEFAULT_HEIGHT_SCALE = 1.0

EpisodeStatus = Literal["ok", "fallen", "max_steps"]


@dataclass(frozen=True)
class StandBalanceInfo:
    """Диагностика шага: компоненты награды и признак падения."""

    upright: float
    height: float
    ang_vel_norm: float
    reward: float
    fallen: bool
    status: EpisodeStatus


class StandBalance:
    """Удержание вертикальной стойки на плавающем основании G1.

    Награда (за шаг, после ``mj_forward``/``mj_step``)::

        upright + height_scale * clip(height / target_height, 0, 1)
        - ang_vel_scale * ||ω_base||

    где ``upright`` — проекция локальной оси Z pelvis на мировой Z
    (``xmat[2, 2]`` ∈ [-1, 1]), ``height`` — ``xpos[2]`` pelvis,
    ``ω_base`` — угловая скорость свободного основания ``qvel[3:6]``.

    Падение: ``height < fall_height`` или ``upright < fall_upright``.
    """

    name = "stand_balance"

    def __init__(
        self,
        model: mujoco.MjModel,
        *,
        fall_height: float = DEFAULT_FALL_HEIGHT,
        fall_upright: float = DEFAULT_FALL_UPRIGHT,
        target_height: float = DEFAULT_TARGET_HEIGHT,
        ang_vel_scale: float = DEFAULT_ANG_VEL_SCALE,
        height_scale: float = DEFAULT_HEIGHT_SCALE,
        reward_config: StandBalanceRewardConfig | None = None,
        contract: TaskContract | None = None,
    ) -> None:
        if fall_height < 0:
            raise ValueError("fall_height must be >= 0")
        if not -1.0 <= fall_upright <= 1.0:
            raise ValueError("fall_upright must be in [-1, 1]")
        if target_height <= 0:
            raise ValueError("target_height must be > 0")
        if ang_vel_scale < 0 or height_scale < 0:
            raise ValueError("reward scales must be >= 0")

        self.model = model
        self.contract = contract if contract is not None else TaskContract(model)
        self.fall_height = float(fall_height)
        self.fall_upright = float(fall_upright)
        self.target_height = float(target_height)
        self.ang_vel_scale = float(ang_vel_scale)
        self.height_scale = float(height_scale)
        self.reward_config = reward_config if reward_config is not None else StandBalanceRewardConfig(
            target_height=self.target_height,
            height_scale=self.height_scale,
            ang_vel_scale=self.ang_vel_scale,
        )
        self._joint_qpos_ref = np.array(
            [model.qpos0[s.qpos_adr] for s in self.contract.slots],
            dtype=float,
        )

        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, PELVIC_BODY)
        if body_id < 0:
            raise ValueError(f"body {PELVIC_BODY!r} not found in model")
        self._pelvis_id = int(body_id)

        jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "floating_base_joint")
        if jnt_id < 0:
            raise ValueError("floating_base_joint not found in model")
        self._base_ang_adr = int(model.jnt_dofadr[jnt_id]) + 3

    @property
    def observation_dim(self) -> int:
        return self.contract.observation_dim

    @property
    def action_dim(self) -> int:
        return self.contract.action_dim

    def observe(self, data: mujoco.MjData) -> Observation:
        return self.contract.observe(data)

    def make_action(self, ctrl: Sequence[float] | np.ndarray) -> Action:
        return self.contract.make_action(ctrl)

    def upright(self, data: mujoco.MjData) -> float:
        """Проекция локальной Z pelvis на мировую Z (1 = вертикально)."""
        return float(data.xmat[self._pelvis_id].reshape(3, 3)[2, 2])

    def height(self, data: mujoco.MjData) -> float:
        return float(data.xpos[self._pelvis_id, 2])

    def base_ang_vel(self, data: mujoco.MjData) -> np.ndarray:
        adr = self._base_ang_adr
        return np.array(data.qvel[adr : adr + 3], dtype=float, copy=True)

    def fallen(self, data: mujoco.MjData) -> bool:
        return self.height(data) < self.fall_height or self.upright(data) < self.fall_upright

    def reward(self, data: mujoco.MjData, *, ctrl: np.ndarray | None = None) -> float:
        joint_qpos = np.array([data.qpos[s.qpos_adr] for s in self.contract.slots], dtype=float)
        return float(
            reward_from_kinematics(
                upright=self.upright(data),
                height=self.height(data),
                ang_vel_norm=float(np.linalg.norm(self.base_ang_vel(data))),
                fallen=self.fallen(data),
                ctrl=ctrl if ctrl is not None else np.array(data.ctrl, dtype=float),
                joint_qpos=joint_qpos,
                joint_qpos_ref=self._joint_qpos_ref,
                cfg=self.reward_config,
            )
        )

    def done(
        self,
        data: mujoco.MjData,
        step_index: int,
        max_steps: int,
    ) -> bool:
        """Конец эпизода: падение или ``step_index >= max_steps``."""
        if max_steps < 0:
            raise ValueError("max_steps must be >= 0")
        if step_index >= max_steps:
            return True
        return self.fallen(data)

    def status(self, data: mujoco.MjData, step_index: int, max_steps: int) -> EpisodeStatus:
        if self.fallen(data):
            return "fallen"
        if step_index >= max_steps:
            return "max_steps"
        return "ok"

    def info(
        self,
        data: mujoco.MjData,
        *,
        step_index: int = 0,
        max_steps: int = 0,
    ) -> StandBalanceInfo:
        reward = self.reward(data)
        fallen = self.fallen(data)
        if fallen:
            status: EpisodeStatus = "fallen"
        elif max_steps > 0 and step_index >= max_steps:
            status = "max_steps"
        else:
            status = "ok"
        return StandBalanceInfo(
            upright=self.upright(data),
            height=self.height(data),
            ang_vel_norm=float(np.linalg.norm(self.base_ang_vel(data))),
            reward=reward,
            fallen=fallen,
            status=status,
        )
