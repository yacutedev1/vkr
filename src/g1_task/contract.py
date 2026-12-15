"""Контракт наблюдения и действия из суставов и IMU сцены G1 29 DOF."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import mujoco
import numpy as np

from g1_device.joint_map import NU, ActuatorSlot, assert_g1_29dof_map

JOINT_DIM = NU
IMU_QUAT_DIM = 4
IMU_GYRO_DIM = 3
IMU_ACC_DIM = 3
ACTION_DIM = NU
OBSERVATION_DIM = JOINT_DIM + JOINT_DIM + IMU_QUAT_DIM + IMU_GYRO_DIM + IMU_ACC_DIM

# Имена сенсоров из scene_29dof / g1_29dof (site ``imu`` на pelvis).
IMU_QUAT_SENSOR = "imu_quat"
IMU_GYRO_SENSOR = "imu_gyro"
IMU_ACC_SENSOR = "imu_acc"


@dataclass(frozen=True)
class Observation:
    """Наблюдение из величин модели: суставы 0..28 и первичный IMU."""

    joint_qpos: np.ndarray
    joint_qvel: np.ndarray
    imu_quat: np.ndarray
    imu_gyro: np.ndarray
    imu_acc: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "joint_qpos", np.asarray(self.joint_qpos, dtype=float).copy())
        object.__setattr__(self, "joint_qvel", np.asarray(self.joint_qvel, dtype=float).copy())
        object.__setattr__(self, "imu_quat", np.asarray(self.imu_quat, dtype=float).copy())
        object.__setattr__(self, "imu_gyro", np.asarray(self.imu_gyro, dtype=float).copy())
        object.__setattr__(self, "imu_acc", np.asarray(self.imu_acc, dtype=float).copy())
        if self.joint_qpos.shape != (JOINT_DIM,):
            raise ValueError(f"joint_qpos shape {self.joint_qpos.shape} != ({JOINT_DIM},)")
        if self.joint_qvel.shape != (JOINT_DIM,):
            raise ValueError(f"joint_qvel shape {self.joint_qvel.shape} != ({JOINT_DIM},)")
        if self.imu_quat.shape != (IMU_QUAT_DIM,):
            raise ValueError(f"imu_quat shape {self.imu_quat.shape} != ({IMU_QUAT_DIM},)")
        if self.imu_gyro.shape != (IMU_GYRO_DIM,):
            raise ValueError(f"imu_gyro shape {self.imu_gyro.shape} != ({IMU_GYRO_DIM},)")
        if self.imu_acc.shape != (IMU_ACC_DIM,):
            raise ValueError(f"imu_acc shape {self.imu_acc.shape} != ({IMU_ACC_DIM},)")

    def as_vector(self) -> np.ndarray:
        return np.concatenate(
            [self.joint_qpos, self.joint_qvel, self.imu_quat, self.imu_gyro, self.imu_acc]
        )


@dataclass(frozen=True)
class Action:
    """Действие: ``ctrl`` по порядку актуаторов модели ``0..28``."""

    ctrl: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "ctrl", np.asarray(self.ctrl, dtype=float).copy())
        if self.ctrl.shape != (ACTION_DIM,):
            raise ValueError(f"ctrl shape {self.ctrl.shape} != ({ACTION_DIM},)")


def _sensor_slice(model: mujoco.MjModel, name: str) -> slice:
    sensor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)
    if sensor_id < 0:
        raise ValueError(f"sensor {name!r} not found in model")
    adr = int(model.sensor_adr[sensor_id])
    dim = int(model.sensor_dim[sensor_id])
    return slice(adr, adr + dim)


class TaskContract:
    """Черновик контракта: формы наблюдения/действия, без награды и без MVP-задачи.

    Не использует ``G1Device``: карта актуаторов и сенсоры читаются из модели.
    Secondary IMU и frame_pos/frame_vel в черновик не входят — только primary ``imu_*``.
    """

    def __init__(self, model: mujoco.MjModel) -> None:
        self.model = model
        self.slots: tuple[ActuatorSlot, ...] = assert_g1_29dof_map(model)
        self._imu_quat = _sensor_slice(model, IMU_QUAT_SENSOR)
        self._imu_gyro = _sensor_slice(model, IMU_GYRO_SENSOR)
        self._imu_acc = _sensor_slice(model, IMU_ACC_SENSOR)
        if self._imu_quat.stop - self._imu_quat.start != IMU_QUAT_DIM:
            raise ValueError("imu_quat dim mismatch")
        if self._imu_gyro.stop - self._imu_gyro.start != IMU_GYRO_DIM:
            raise ValueError("imu_gyro dim mismatch")
        if self._imu_acc.stop - self._imu_acc.start != IMU_ACC_DIM:
            raise ValueError("imu_acc dim mismatch")

    @property
    def observation_dim(self) -> int:
        return OBSERVATION_DIM

    @property
    def action_dim(self) -> int:
        return ACTION_DIM

    @property
    def joint_names(self) -> tuple[str, ...]:
        return tuple(s.joint_name for s in self.slots)

    @property
    def actuator_names(self) -> tuple[str, ...]:
        return tuple(s.actuator_name for s in self.slots)

    def observe(self, data: mujoco.MjData) -> Observation:
        qpos = np.array([data.qpos[s.qpos_adr] for s in self.slots], dtype=float)
        qvel = np.array([data.qvel[s.qvel_adr] for s in self.slots], dtype=float)
        sensordata = data.sensordata
        return Observation(
            joint_qpos=qpos,
            joint_qvel=qvel,
            imu_quat=np.array(sensordata[self._imu_quat], dtype=float, copy=True),
            imu_gyro=np.array(sensordata[self._imu_gyro], dtype=float, copy=True),
            imu_acc=np.array(sensordata[self._imu_acc], dtype=float, copy=True),
        )

    def make_action(self, ctrl: Sequence[float] | np.ndarray) -> Action:
        arr = np.asarray(ctrl, dtype=float)
        if arr.shape != (ACTION_DIM,):
            raise ValueError(f"ctrl shape {arr.shape} != ({ACTION_DIM},)")
        return Action(ctrl=arr)
