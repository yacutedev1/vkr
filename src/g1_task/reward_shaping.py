"""Общая форма награды StandBalance для CPU и Warp (векторизованно)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DEFAULT_ALIVE_BONUS = 0.4
DEFAULT_UPRIGHT_SQ_SCALE = 0.25
DEFAULT_CTRL_PENALTY_SCALE = 0.0015
DEFAULT_POSTURE_SCALE = 0.08


@dataclass(frozen=True)
class StandBalanceRewardConfig:
    target_height: float = 0.793
    height_scale: float = 1.0
    ang_vel_scale: float = 0.25
    alive_bonus: float = DEFAULT_ALIVE_BONUS
    upright_sq_scale: float = DEFAULT_UPRIGHT_SQ_SCALE
    ctrl_penalty_scale: float = DEFAULT_CTRL_PENALTY_SCALE
    posture_scale: float = DEFAULT_POSTURE_SCALE


def reward_from_kinematics(
    *,
    upright: np.ndarray | float,
    height: np.ndarray | float,
    ang_vel_norm: np.ndarray | float,
    fallen: np.ndarray | bool,
    ctrl: np.ndarray | None = None,
    joint_qpos: np.ndarray | None = None,
    joint_qpos_ref: np.ndarray | None = None,
    cfg: StandBalanceRewardConfig | None = None,
) -> np.ndarray | float:
    """Награда за шаг; для пакета — массивы одинаковой формы ``(n,)``."""
    c = cfg if cfg is not None else StandBalanceRewardConfig()
    up = np.asarray(upright, dtype=np.float64)
    h = np.asarray(height, dtype=np.float64)
    ang = np.asarray(ang_vel_norm, dtype=np.float64)
    fall = np.asarray(fallen, dtype=bool)

    height_term = np.clip(h / c.target_height, 0.0, 1.0)
    reward = up + c.height_scale * height_term - c.ang_vel_scale * ang
    reward = reward + c.upright_sq_scale * np.square(np.clip(up, 0.0, 1.0))
    reward = reward + np.where(fall, 0.0, c.alive_bonus)

    if joint_qpos is not None and joint_qpos_ref is not None and c.posture_scale > 0:
        diff = joint_qpos - joint_qpos_ref
        if diff.ndim == 2:
            posture_err = np.linalg.norm(diff, axis=1)
        else:
            posture_err = float(np.linalg.norm(diff))
        reward = reward - c.posture_scale * posture_err

    if ctrl is not None and c.ctrl_penalty_scale > 0:
        ctrl_arr = np.asarray(ctrl, dtype=np.float64)
        if ctrl_arr.ndim == 2:
            ctrl_cost = np.sum(np.square(ctrl_arr), axis=1)
        else:
            ctrl_cost = float(np.sum(np.square(ctrl_arr)))
        reward = reward - c.ctrl_penalty_scale * ctrl_cost

    if isinstance(upright, float) and isinstance(height, float):
        return float(np.asarray(reward).reshape(()))
    return np.asarray(reward, dtype=np.float64)