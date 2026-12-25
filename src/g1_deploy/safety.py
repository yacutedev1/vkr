"""Ограничение команд и сторожевой таймер деплоя."""

from __future__ import annotations

import time
from dataclasses import dataclass

import mujoco
import numpy as np


def clip_ctrl_to_model(model: mujoco.MjModel, ctrl: np.ndarray) -> np.ndarray:
    out = np.asarray(ctrl, dtype=float).copy()
    if out.shape != (model.nu,):
        raise ValueError(f"ctrl shape {out.shape} != ({model.nu},)")
    lo = model.actuator_ctrlrange[:, 0]
    hi = model.actuator_ctrlrange[:, 1]
    finite = np.isfinite(lo) & np.isfinite(hi)
    out[finite] = np.clip(out[finite], lo[finite], hi[finite])
    return out


@dataclass
class Watchdog:
    """Сброс при превышении лимита сим-времени или wall-clock."""

    max_sim_time_s: float | None = None
    max_wall_time_s: float | None = None

    def __post_init__(self) -> None:
        self._t0 = time.monotonic()

    def tripped(self, *, sim_time_s: float) -> bool:
        if self.max_sim_time_s is not None and sim_time_s > self.max_sim_time_s:
            return True
        if self.max_wall_time_s is not None and (time.monotonic() - self._t0) > self.max_wall_time_s:
            return True
        return False


def safe_stop_ctrl(model: mujoco.MjModel) -> np.ndarray:
    """Нулевой torque как безопасный стоп (MVP)."""
    return np.zeros(model.nu, dtype=float)