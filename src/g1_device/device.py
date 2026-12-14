"""Чтение qpos/qvel и запись ctrl по индексу актуатора 0..28."""

from __future__ import annotations

from collections.abc import Sequence

import mujoco
import numpy as np

from .joint_map import ActuatorSlot, assert_g1_29dof_map


class G1Device:
    """Состояние и команда в терминах суставов модели, без ROS."""

    def __init__(self, model: mujoco.MjModel) -> None:
        self.model = model
        self.slots: tuple[ActuatorSlot, ...] = assert_g1_29dof_map(model)

    def joint_qpos(self, data: mujoco.MjData) -> np.ndarray:
        return np.array([data.qpos[s.qpos_adr] for s in self.slots], dtype=float)

    def joint_qvel(self, data: mujoco.MjData) -> np.ndarray:
        return np.array([data.qvel[s.qvel_adr] for s in self.slots], dtype=float)

    def write_ctrl(self, data: mujoco.MjData, ctrl: Sequence[float]) -> None:
        if len(ctrl) != len(self.slots):
            raise ValueError(f"ctrl length {len(ctrl)} != nu {len(self.slots)}")
        data.ctrl[:] = np.asarray(ctrl, dtype=float)
