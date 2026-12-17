"""Заглушка задачи обхода препятствий (будущий Nav / «обход»).

Пока только имя в демо и учёт числа props. Награда/цель waypoint — позже.
Падение по высоте/upright переиспользует пороги StandBalance, чтобы робот
не «висел» в статусе running после падения на коробку.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco

from g1_task.contract import TaskContract
from g1_task.stand_balance import (
    DEFAULT_FALL_HEIGHT,
    DEFAULT_FALL_UPRIGHT,
    StandBalance,
)


@dataclass(frozen=True)
class AvoidObstaclesInfo:
    n_props: int
    status: str
    note: str = "stub: цель обхода ещё не реализована"


class AvoidObstacles:
    """Placeholder: коллизии даёт сцена с props; политика обхода — следующий этап."""

    def __init__(
        self,
        model: mujoco.MjModel,
        *,
        contract: TaskContract | None = None,
        n_props: int = 0,
    ) -> None:
        self.model = model
        self.contract = contract or TaskContract(model)
        self.n_props = int(n_props)
        self._balance = StandBalance(model, contract=self.contract)

    def upright(self, data: mujoco.MjData) -> float:
        return self._balance.upright(data)

    def height(self, data: mujoco.MjData) -> float:
        return self._balance.height(data)

    def fallen(self, data: mujoco.MjData) -> bool:
        return self.height(data) < DEFAULT_FALL_HEIGHT or self.upright(data) < DEFAULT_FALL_UPRIGHT

    def reward(self, data: mujoco.MjData) -> float:
        # Пока: лёгкий бонус за стойку; штраф/прогресс к цели — в следующем PR.
        return 0.1 * self.upright(data)

    def info(self, data: mujoco.MjData, step_index: int, max_steps: int) -> AvoidObstaclesInfo:
        if self.fallen(data):
            status = "fallen"
        elif step_index >= max_steps:
            status = "max_steps"
        else:
            status = "ok"
        return AvoidObstaclesInfo(n_props=self.n_props, status=status)
