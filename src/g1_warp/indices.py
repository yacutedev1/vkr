"""Индексы для сборки obs/reward из батчевых массивов Warp без ``G1Device``."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from g1_task.contract import IMU_ACC_SENSOR, IMU_GYRO_SENSOR, IMU_QUAT_SENSOR, PELVIC_BODY
from g1_task.stand_balance import PELVIC_BODY as SB_PELVIS
from g1_device.joint_map import assert_g1_29dof_map


def _sensor_slice(model: mujoco.MjModel, name: str) -> slice:
    sensor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)
    if sensor_id < 0:
        raise ValueError(f"sensor {name!r} not found in model")
    adr = int(model.sensor_adr[sensor_id])
    dim = int(model.sensor_dim[sensor_id])
    return slice(adr, adr + dim)


@dataclass(frozen=True)
class ContractIndices:
    """Срезы ``qpos``/``qvel``/``sensordata`` и id pelvis для батча миров."""

    qpos_idx: np.ndarray
    qvel_idx: np.ndarray
    imu_quat: slice
    imu_gyro: slice
    imu_acc: slice
    pelvis_body_id: int
    base_ang_adr: int
    observation_dim: int
    action_dim: int


def build_contract_indices(model: mujoco.MjModel) -> ContractIndices:
    slots = assert_g1_29dof_map(model)
    qpos_idx = np.array([s.qpos_adr for s in slots], dtype=np.int32)
    qvel_idx = np.array([s.qvel_adr for s in slots], dtype=np.int32)
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, PELVIC_BODY)
    if body_id < 0:
        raise ValueError(f"body {PELVIC_BODY!r} not found")
    if SB_PELVIS != PELVIC_BODY:
        raise ValueError("pelvis body name mismatch between task modules")

    jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "floating_base_joint")
    if jnt_id < 0:
        raise ValueError("floating_base_joint not found")
    base_ang_adr = int(model.jnt_dofadr[jnt_id]) + 3

    from g1_task import ACTION_DIM, OBSERVATION_DIM

    return ContractIndices(
        qpos_idx=qpos_idx,
        qvel_idx=qvel_idx,
        imu_quat=_sensor_slice(model, IMU_QUAT_SENSOR),
        imu_gyro=_sensor_slice(model, IMU_GYRO_SENSOR),
        imu_acc=_sensor_slice(model, IMU_ACC_SENSOR),
        pelvis_body_id=int(body_id),
        base_ang_adr=base_ang_adr,
        observation_dim=OBSERVATION_DIM,
        action_dim=ACTION_DIM,
    )