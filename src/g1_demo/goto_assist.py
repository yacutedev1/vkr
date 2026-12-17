"""Демо-локомоция к цели для задачи обхода (без обученной walk-политики).

``stand`` удерживает точку — после «стойка»→«обход» робот почти не идёт.
``GotoAssist`` = PD суставов + upright/height + задание скорости корня к
``goal_xy``. MVP-assist для видимости демо на защите, не gait-контроллер.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from g1_demo.stand_assist import StandAssist


class GotoAssist(StandAssist):
    """StandAssist + горизонтальная скорость корня к ``goal_xy``."""

    def __init__(
        self,
        model: mujoco.MjModel,
        *,
        goal_xy: tuple[float, float] = (2.0, 0.0),
        cruise_speed: float = 0.35,
        goal_tol: float = 0.25,
        kp: float = 120.0,
        kd: float = 4.0,
        k_upright: float = 500.0,
        kd_ang: float = 40.0,
        k_height: float = 700.0,
        kd_height: float = 80.0,
        **kwargs: float,
    ) -> None:
        super().__init__(
            model,
            kp=kp,
            kd=kd,
            k_upright=k_upright,
            kd_ang=kd_ang,
            k_height=k_height,
            kd_height=kd_height,
            **kwargs,
        )
        self.goal_xy = (float(goal_xy[0]), float(goal_xy[1]))
        self.cruise_speed = float(cruise_speed)
        self.goal_tol = float(goal_tol)

    def set_goal(self, x: float, y: float) -> None:
        self.goal_xy = (float(x), float(y))

    def apply(self, data: mujoco.MjData) -> np.ndarray:
        ctrl = super().apply(data)
        pid = self._pelvis_id
        px = float(data.xpos[pid, 0])
        py = float(data.xpos[pid, 1])
        dx = self.goal_xy[0] - px
        dy = self.goal_xy[1] - py
        dist = math.hypot(dx, dy)
        if dist <= self.goal_tol:
            return ctrl
        ux, uy = dx / dist, dy / dist
        # Скорость корня к цели: чистая сила гасится трением стоп.
        speed = min(self.cruise_speed, 0.9 * dist)
        data.qvel[0] = speed * ux
        data.qvel[1] = speed * uy
        return ctrl
