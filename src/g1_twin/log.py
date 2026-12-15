"""Структура сохранённого прогона: начальное состояние, команды, траектория."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RunLog:
    """Короткий прогон на CPU MuJoCo.

    ``commands[t]`` подаётся в ``data.ctrl`` перед шагом ``t``.
    ``qpos[t]``, ``qvel[t]``, ``times[t]`` — состояние после этого шага.
    """

    nq: int
    nv: int
    nu: int
    timestep: float
    initial_qpos: np.ndarray
    initial_qvel: np.ndarray
    commands: np.ndarray
    times: np.ndarray
    qpos: np.ndarray
    qvel: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "initial_qpos", np.asarray(self.initial_qpos, dtype=float).copy())
        object.__setattr__(self, "initial_qvel", np.asarray(self.initial_qvel, dtype=float).copy())
        object.__setattr__(self, "commands", np.asarray(self.commands, dtype=float).copy())
        object.__setattr__(self, "times", np.asarray(self.times, dtype=float).copy())
        object.__setattr__(self, "qpos", np.asarray(self.qpos, dtype=float).copy())
        object.__setattr__(self, "qvel", np.asarray(self.qvel, dtype=float).copy())

        if self.initial_qpos.shape != (self.nq,):
            raise ValueError(f"initial_qpos shape {self.initial_qpos.shape} != ({self.nq},)")
        if self.initial_qvel.shape != (self.nv,):
            raise ValueError(f"initial_qvel shape {self.initial_qvel.shape} != ({self.nv},)")
        if self.commands.ndim != 2 or self.commands.shape[1] != self.nu:
            raise ValueError(f"commands shape {self.commands.shape} expected (T, {self.nu})")
        t = self.commands.shape[0]
        if self.times.shape != (t,):
            raise ValueError(f"times shape {self.times.shape} != ({t},)")
        if self.qpos.shape != (t, self.nq):
            raise ValueError(f"qpos shape {self.qpos.shape} != ({t}, {self.nq})")
        if self.qvel.shape != (t, self.nv):
            raise ValueError(f"qvel shape {self.qvel.shape} != ({t}, {self.nv})")

    @property
    def n_steps(self) -> int:
        return int(self.commands.shape[0])
