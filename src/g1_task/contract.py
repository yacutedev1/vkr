"""Контракт наблюдения и действия из суставов, IMU и raycast-сэмплов G1 29 DOF."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import mujoco
import numpy as np

from g1_device.joint_map import NU, ActuatorSlot, assert_g1_29dof_map

# Версия вектора наблюдения (метаданные twin / rollouts / deploy).
CONTRACT_VERSION = "g1_obs_v1"

JOINT_DIM = NU
IMU_QUAT_DIM = 4
IMU_GYRO_DIM = 3
IMU_ACC_DIM = 3
# Простые «сенсоры» обхода: лучи вперёд-вниз от pelvis (без XML rangefinder).
HEIGHT_SAMPLE_DIM = 5
HEIGHT_SAMPLE_YAWS_DEG = (-40.0, -20.0, 0.0, 20.0, 40.0)
HEIGHT_SAMPLE_PITCH_DEG = -12.0
HEIGHT_SAMPLE_MAX_DIST = 5.0
ACTION_DIM = NU
OBSERVATION_DIM = (
    JOINT_DIM
    + JOINT_DIM
    + IMU_QUAT_DIM
    + IMU_GYRO_DIM
    + IMU_ACC_DIM
    + HEIGHT_SAMPLE_DIM
)

# Имена сенсоров из scene_29dof / g1_29dof (site ``imu`` на pelvis).
IMU_QUAT_SENSOR = "imu_quat"
IMU_GYRO_SENSOR = "imu_gyro"
IMU_ACC_SENSOR = "imu_acc"
PELVIC_BODY = "pelvis"


@dataclass(frozen=True)
class Observation:
    """Наблюдение: суставы 0..28, primary IMU, raycast-сэмплы вперёд."""

    joint_qpos: np.ndarray
    joint_qvel: np.ndarray
    imu_quat: np.ndarray
    imu_gyro: np.ndarray
    imu_acc: np.ndarray
    height_samples: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "joint_qpos", np.asarray(self.joint_qpos, dtype=float).copy())
        object.__setattr__(self, "joint_qvel", np.asarray(self.joint_qvel, dtype=float).copy())
        object.__setattr__(self, "imu_quat", np.asarray(self.imu_quat, dtype=float).copy())
        object.__setattr__(self, "imu_gyro", np.asarray(self.imu_gyro, dtype=float).copy())
        object.__setattr__(self, "imu_acc", np.asarray(self.imu_acc, dtype=float).copy())
        object.__setattr__(
            self, "height_samples", np.asarray(self.height_samples, dtype=float).copy()
        )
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
        if self.height_samples.shape != (HEIGHT_SAMPLE_DIM,):
            raise ValueError(
                f"height_samples shape {self.height_samples.shape} != ({HEIGHT_SAMPLE_DIM},)"
            )

    def as_vector(self) -> np.ndarray:
        return np.concatenate(
            [
                self.joint_qpos,
                self.joint_qvel,
                self.imu_quat,
                self.imu_gyro,
                self.imu_acc,
                self.height_samples,
            ]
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
    """Контракт: суставы + IMU + raycast height/range samples.

    Не использует ``G1Device``: карта актуаторов и сенсоры читаются из модели.
    Secondary IMU в контракт не входят — только primary ``imu_*``.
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
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, PELVIC_BODY)
        if body_id < 0:
            raise ValueError(f"body {PELVIC_BODY!r} not found")
        self._pelvis_id = int(body_id)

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

    def range_samples(self, data: mujoco.MjData) -> np.ndarray:
        """5 лучей вперёд-вниз от pelvis → нормированная дистанция [0, 1]."""
        origin = np.array(data.xpos[self._pelvis_id], dtype=float, copy=True)
        origin[2] += 0.05
        R = data.xmat[self._pelvis_id].reshape(3, 3)
        pitch = math.radians(HEIGHT_SAMPLE_PITCH_DEG)
        cp, sp = math.cos(pitch), math.sin(pitch)
        out = np.ones(HEIGHT_SAMPLE_DIM, dtype=float)
        geomid = np.array([-1], dtype=np.int32)
        for i, yaw_deg in enumerate(HEIGHT_SAMPLE_YAWS_DEG):
            yaw = math.radians(yaw_deg)
            # локально: yaw в плоскости XY, небольшой pitch вниз
            local = np.array(
                [math.cos(yaw) * cp, math.sin(yaw) * cp, sp],
                dtype=float,
            )
            direction = R @ local
            n = float(np.linalg.norm(direction))
            if n < 1e-9:
                continue
            direction = direction / n
            geomid[0] = -1
            dist = float(
                mujoco.mj_ray(
                    self.model,
                    data,
                    origin,
                    direction,
                    None,
                    1,  # geomgroup: all
                    -1,  # no body exclude
                    geomid,
                )
            )
            if dist >= 0.0:
                out[i] = min(dist / HEIGHT_SAMPLE_MAX_DIST, 1.0)
        return out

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
            height_samples=self.range_samples(data),
        )

    def make_action(self, ctrl: Sequence[float] | np.ndarray) -> Action:
        arr = np.asarray(ctrl, dtype=float)
        if arr.shape != (ACTION_DIM,):
            raise ValueError(f"ctrl shape {arr.shape} != ({ACTION_DIM},)")
        return Action(ctrl=arr)