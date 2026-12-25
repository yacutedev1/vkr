"""Сборка наблюдений StandBalance для батча Warp (numpy + ``mjw.rays``)."""

from __future__ import annotations

import math

import mujoco_warp as mjw
import numpy as np
import warp as wp

from g1_task.contract import HEIGHT_SAMPLE_MAX_DIST, HEIGHT_SAMPLE_YAWS_DEG, HEIGHT_SAMPLE_PITCH_DEG
from g1_warp.indices import ContractIndices


def _quat_rotate_batch(q_wxyz: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """Повернуть векторы ``vectors`` (…, 3) кватернионами ``q_wxyz`` (…, 4), MuJoCo wxyz."""
    w = q_wxyz[..., 0:1]
    qv = q_wxyz[..., 1:4]
    v = vectors
    t = 2.0 * np.cross(qv, v)
    return v + w * t + np.cross(qv, t)


def _local_ray_directions() -> np.ndarray:
    pitch = math.radians(HEIGHT_SAMPLE_PITCH_DEG)
    cp, sp = math.cos(pitch), math.sin(pitch)
    dirs: list[np.ndarray] = []
    for yaw_deg in HEIGHT_SAMPLE_YAWS_DEG:
        yaw = math.radians(yaw_deg)
        dirs.append(np.array([math.cos(yaw) * cp, math.sin(yaw) * cp, sp], dtype=np.float32))
    return np.stack(dirs, axis=0)


_LOCAL_RAY_DIRS = _local_ray_directions()
_NRAYS = _LOCAL_RAY_DIRS.shape[0]


def height_samples_from_rays(
    m: mjw.Model,
    d: mjw.Data,
    *,
    pelvis_id: int,
    xpos: np.ndarray,
    xquat: np.ndarray,
) -> np.ndarray:
    """Нормированные дистанции [0, 1] для 5 лучей, shape ``(nworld, 5)``."""
    nworld = xpos.shape[0]
    origins = xpos[:, pelvis_id, :].astype(np.float32, copy=True)
    origins[:, 2] += 0.05
    quat = xquat[:, pelvis_id, :].astype(np.float64, copy=False)
    local = np.broadcast_to(_LOCAL_RAY_DIRS, (nworld, _NRAYS, 3)).copy()
    directions = _quat_rotate_batch(
        np.repeat(quat[:, None, :], _NRAYS, axis=1),
        local,
    ).astype(np.float32)
    norms = np.linalg.norm(directions, axis=-1, keepdims=True)
    directions = np.divide(directions, np.maximum(norms, 1e-9))

    pnt_np = np.repeat(origins[:, None, :], _NRAYS, axis=1)
    pnt = wp.array(pnt_np, dtype=wp.vec3f)
    vec = wp.array(directions, dtype=wp.vec3f)
    dist = wp.zeros((nworld, _NRAYS), dtype=wp.float32)
    geomid = wp.full((nworld, _NRAYS), -1, dtype=wp.int32)
    normal = wp.zeros((nworld, _NRAYS), dtype=wp.vec3f)
    geomgroup = np.array([1, 1, 1, 1, 1, 1], dtype=np.float32)
    bodyexclude = wp.full(_NRAYS, -1, dtype=wp.int32)

    mjw.rays(m, d, pnt, vec, geomgroup, True, bodyexclude, dist, geomid, normal)

    dist_np = dist.numpy()
    out = np.ones((nworld, _NRAYS), dtype=np.float64)
    hit = dist_np >= 0.0
    out[hit] = np.minimum(dist_np[hit] / HEIGHT_SAMPLE_MAX_DIST, 1.0)
    return out


def build_observations(
    *,
    idx: ContractIndices,
    qpos: np.ndarray,
    qvel: np.ndarray,
    sensordata: np.ndarray,
    height_samples: np.ndarray,
) -> np.ndarray:
    """Вектор наблюдения ``TaskContract``, shape ``(nworld, obs_dim)``."""
    joint_qpos = qpos[:, idx.qpos_idx]
    joint_qvel = qvel[:, idx.qvel_idx]
    return np.concatenate(
        [
            joint_qpos,
            joint_qvel,
            sensordata[:, idx.imu_quat],
            sensordata[:, idx.imu_gyro],
            sensordata[:, idx.imu_acc],
            height_samples,
        ],
        axis=1,
    ).astype(np.float64, copy=False)