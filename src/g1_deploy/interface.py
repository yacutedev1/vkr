"""Интерфейс деплоя: те же obs/action/rate, что и ``g1_task.TaskContract``.

Ежедневное демо и обучение работают без ROS. Этот модуль — контрактный
черновик для будущего ``unitree_hg`` / ROS 2, чтобы не разъехались размерности.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from g1_task.contract import (
    ACTION_DIM,
    HEIGHT_SAMPLE_DIM,
    OBSERVATION_DIM,
    Action,
    Observation,
)


@dataclass(frozen=True)
class DeployRate:
    """Частота управления, согласованная с симуляцией / железом."""

    control_hz: float
    timestep_s: float

    @classmethod
    def from_timestep(cls, timestep_s: float) -> DeployRate:
        dt = float(timestep_s)
        if dt <= 0:
            raise ValueError("timestep_s must be > 0")
        return cls(control_hz=1.0 / dt, timestep_s=dt)


@dataclass(frozen=True)
class DeployContract:
    """Зеркало task contract для слоя устройства.

    Поля совпадают с демо/задачей: ``observation_dim``, ``action_dim``, rate.
    """

    observation_dim: int = OBSERVATION_DIM
    action_dim: int = ACTION_DIM
    rate: DeployRate = DeployRate(control_hz=500.0, timestep_s=0.002)
    joint_order: str = "g1_29dof_actuator_0_28"
    transport: str = "stub"  # stub | ros2_unitree_hg (будущее)

    def describe(self) -> str:
        return (
            f"deploy transport={self.transport}\n"
            f"obs_dim={self.observation_dim} action_dim={self.action_dim}\n"
            f"control_hz={self.rate.control_hz:.3f} dt={self.rate.timestep_s:.6f}\n"
            f"joint_order={self.joint_order}"
        )


class RobotTransport(Protocol):
    """Минимальный транспорт: читать obs, писать action."""

    def read_observation(self) -> Observation: ...

    def write_action(self, action: Action) -> None: ...

    def close(self) -> None: ...


class DeployStub:
    """Заглушка без робота и без ROS: хранит последний action, отдаёт нулевой obs.

    Нужна, чтобы импортировать ``g1_deploy`` и гонять контрактные проверки
    на машине без Unitree / ROS 2.
    """

    def __init__(self, contract: DeployContract | None = None) -> None:
        self.contract = contract or DeployContract()
        self._last_action = Action(ctrl=np.zeros(self.contract.action_dim, dtype=float))
        self._closed = False

    def read_observation(self) -> Observation:
        if self._closed:
            raise RuntimeError("DeployStub closed")
        z = np.zeros
        return Observation(
            joint_qpos=z(29),
            joint_qvel=z(29),
            imu_quat=np.array([1.0, 0.0, 0.0, 0.0]),
            imu_gyro=z(3),
            imu_acc=z(3),
            height_samples=np.ones(HEIGHT_SAMPLE_DIM),
        )

    def write_action(self, action: Action) -> None:
        if self._closed:
            raise RuntimeError("DeployStub closed")
        if action.ctrl.shape != (self.contract.action_dim,):
            raise ValueError(
                f"action dim {action.ctrl.shape} != ({self.contract.action_dim},)"
            )
        self._last_action = action

    @property
    def last_action(self) -> Action:
        return self._last_action

    def close(self) -> None:
        self._closed = True
