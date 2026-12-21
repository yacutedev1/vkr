"""Простая подгонка масштаба dof_damping по журналу (grid search)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import mujoco
import numpy as np

from .log import RunLog
from .metrics import compute_discrepancy
from .replay import replay_run


@dataclass(frozen=True)
class DampingFitResult:
    best_scale: float
    joint_qpos_rmse: float
    tried_scales: tuple[float, ...]

    def to_dict(self) -> dict[str, float]:
        return {
            "best_scale": self.best_scale,
            "joint_qpos_rmse": self.joint_qpos_rmse,
        }


def fit_dof_damping_scale(
    model: mujoco.MjModel,
    recorded: RunLog,
    *,
    scales: Sequence[float] = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0),
) -> DampingFitResult:
    """Подобрать ``model.dof_damping *= scale`` minimizing joint_qpos RMSE при replay."""
    if not scales:
        raise ValueError("scales must be non-empty")
    base = np.array(model.dof_damping, dtype=float, copy=True)
    best_scale = 1.0
    best_rmse = float("inf")

    for scale in scales:
        model.dof_damping[:] = base * float(scale)
        predicted = replay_run(model, recorded)
        metrics = compute_discrepancy(recorded, predicted)
        rmse = metrics.joint_qpos_rmse
        if rmse < best_rmse:
            best_rmse = rmse
            best_scale = float(scale)

    model.dof_damping[:] = base * best_scale
    return DampingFitResult(
        best_scale=best_scale,
        joint_qpos_rmse=best_rmse,
        tried_scales=tuple(float(s) for s in scales),
    )