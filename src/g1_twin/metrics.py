"""Метрики расхождения записанной траектории и replay модели."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from .log import RunLog

# Свободное основание floating_base: 3 pos + 4 quat в qpos, 6 dofs в qvel.
_FREE_QPOS = 7
_FREE_QVEL = 6


@dataclass(frozen=True)
class DiscrepancyMetrics:
    """Сводка RMSE / max |·| по qpos, qvel и суставным координатам."""

    n_steps: int
    qpos_rmse: float
    qpos_max_abs: float
    qvel_rmse: float
    qvel_max_abs: float
    joint_qpos_rmse: float
    joint_qpos_max_abs: float
    joint_qvel_rmse: float
    joint_qvel_max_abs: float
    times_max_abs: float
    commands_match: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def summary_line(self) -> str:
        return (
            f"n_steps={self.n_steps} "
            f"qpos_rmse={self.qpos_rmse:.3e} qpos_max_abs={self.qpos_max_abs:.3e} "
            f"joint_qpos_rmse={self.joint_qpos_rmse:.3e} "
            f"joint_qpos_max_abs={self.joint_qpos_max_abs:.3e} "
            f"qvel_rmse={self.qvel_rmse:.3e} qvel_max_abs={self.qvel_max_abs:.3e}"
        )


def _rmse(diff: np.ndarray) -> float:
    if diff.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(diff))))


def _max_abs(diff: np.ndarray) -> float:
    if diff.size == 0:
        return 0.0
    return float(np.max(np.abs(diff)))


def compute_discrepancy(recorded: RunLog, predicted: RunLog) -> DiscrepancyMetrics:
    """Сравнить записанный RunLog с повторным прогоном тех же команд.

    ``recorded`` — журнал с диска / с робота; ``predicted`` — результат
    ``replay_run`` на модели двойника.
    """
    if recorded.n_steps != predicted.n_steps:
        raise ValueError(
            f"n_steps mismatch: recorded={recorded.n_steps} predicted={predicted.n_steps}"
        )
    if (
        recorded.nq != predicted.nq
        or recorded.nv != predicted.nv
        or recorded.nu != predicted.nu
    ):
        raise ValueError(
            f"dims mismatch: recorded nq/nv/nu="
            f"{recorded.nq}/{recorded.nv}/{recorded.nu} "
            f"predicted={predicted.nq}/{predicted.nv}/{predicted.nu}"
        )

    qpos_diff = predicted.qpos - recorded.qpos
    qvel_diff = predicted.qvel - recorded.qvel
    times_diff = predicted.times - recorded.times

    if recorded.nq > _FREE_QPOS:
        joint_qpos_diff = qpos_diff[:, _FREE_QPOS:]
    else:
        joint_qpos_diff = qpos_diff

    if recorded.nv > _FREE_QVEL:
        joint_qvel_diff = qvel_diff[:, _FREE_QVEL:]
    else:
        joint_qvel_diff = qvel_diff

    commands_match = bool(
        np.allclose(recorded.commands, predicted.commands, rtol=0.0, atol=0.0)
        and np.allclose(recorded.initial_qpos, predicted.initial_qpos)
        and np.allclose(recorded.initial_qvel, predicted.initial_qvel)
    )

    return DiscrepancyMetrics(
        n_steps=recorded.n_steps,
        qpos_rmse=_rmse(qpos_diff),
        qpos_max_abs=_max_abs(qpos_diff),
        qvel_rmse=_rmse(qvel_diff),
        qvel_max_abs=_max_abs(qvel_diff),
        joint_qpos_rmse=_rmse(joint_qpos_diff),
        joint_qpos_max_abs=_max_abs(joint_qpos_diff),
        joint_qvel_rmse=_rmse(joint_qvel_diff),
        joint_qvel_max_abs=_max_abs(joint_qvel_diff),
        times_max_abs=_max_abs(times_diff),
        commands_match=commands_match,
    )
