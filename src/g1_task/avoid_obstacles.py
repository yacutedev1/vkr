"""MVP-задача обхода: waypoint + прогресс − штраф за контакт с props.

Сцена с препятствиями — через ``g1_demo.props`` (geom имена ``prop_*``).
Наблюдение/действие — тот же ``TaskContract``, что у StandBalance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import mujoco
import numpy as np

from g1_task.contract import TaskContract
from g1_task.stand_balance import (
    DEFAULT_FALL_HEIGHT,
    DEFAULT_FALL_UPRIGHT,
    DEFAULT_TARGET_HEIGHT,
    PELVIC_BODY,
    StandBalance,
)

AvoidStatus = Literal["ok", "fallen", "max_steps", "success"]

DEFAULT_GOAL_XY = (2.0, 0.0)
DEFAULT_GOAL_TOL = 0.35
DEFAULT_PROGRESS_SCALE = 5.0
DEFAULT_CONTACT_PENALTY = 0.5
DEFAULT_UPRIGHT_BONUS = 0.05


@dataclass(frozen=True)
class AvoidObstaclesInfo:
    n_props: int
    status: AvoidStatus
    dist_to_goal: float
    progress: float
    in_contact: bool
    goal_xy: tuple[float, float]
    note: str = ""


class AvoidObstacles:
    """Идти к goal_xy, не падая и минимизируя контакты с props."""

    name = "avoid_obstacles"

    def __init__(
        self,
        model: mujoco.MjModel,
        *,
        contract: TaskContract | None = None,
        n_props: int = 0,
        goal_xy: tuple[float, float] = DEFAULT_GOAL_XY,
        goal_tol: float = DEFAULT_GOAL_TOL,
        progress_scale: float = DEFAULT_PROGRESS_SCALE,
        contact_penalty: float = DEFAULT_CONTACT_PENALTY,
        upright_bonus: float = DEFAULT_UPRIGHT_BONUS,
        fall_height: float = DEFAULT_FALL_HEIGHT,
        fall_upright: float = DEFAULT_FALL_UPRIGHT,
    ) -> None:
        if goal_tol <= 0:
            raise ValueError("goal_tol must be > 0")
        if progress_scale < 0 or contact_penalty < 0 or upright_bonus < 0:
            raise ValueError("reward scales must be >= 0")

        self.model = model
        self.contract = contract or TaskContract(model)
        self.n_props = int(n_props)
        self.goal_tol = float(goal_tol)
        self.progress_scale = float(progress_scale)
        self.contact_penalty = float(contact_penalty)
        self.upright_bonus = float(upright_bonus)
        self._balance = StandBalance(
            model,
            contract=self.contract,
            fall_height=fall_height,
            fall_upright=fall_upright,
            target_height=DEFAULT_TARGET_HEIGHT,
        )
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, PELVIC_BODY)
        if body_id < 0:
            raise ValueError(f"body {PELVIC_BODY!r} not found")
        self._pelvis_id = int(body_id)
        self._prop_geom_ids = self._collect_prop_geom_ids(model)
        self.goal_xy = (float(goal_xy[0]), float(goal_xy[1]))
        self._prev_dist: float | None = None
        self._last_progress = 0.0
        self._last_contact = False

    @staticmethod
    def _collect_prop_geom_ids(model: mujoco.MjModel) -> frozenset[int]:
        ids: set[int] = set()
        for gid in range(model.ngeom):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid)
            if name is not None and name.startswith("prop_"):
                ids.add(int(gid))
        return frozenset(ids)

    def set_goal(self, x: float, y: float) -> None:
        self.goal_xy = (float(x), float(y))
        self._prev_dist = None

    def set_n_props(self, n: int) -> None:
        self.n_props = int(n)
        self._prop_geom_ids = self._collect_prop_geom_ids(self.model)

    def refresh_prop_geoms(self) -> None:
        """После reload модели с новым layout."""
        self._prop_geom_ids = self._collect_prop_geom_ids(self.model)

    def upright(self, data: mujoco.MjData) -> float:
        return self._balance.upright(data)

    def height(self, data: mujoco.MjData) -> float:
        return self._balance.height(data)

    def fallen(self, data: mujoco.MjData) -> bool:
        return self._balance.fallen(data)

    def pelvis_xy(self, data: mujoco.MjData) -> tuple[float, float]:
        return float(data.xpos[self._pelvis_id, 0]), float(data.xpos[self._pelvis_id, 1])

    def distance_xy(self, data: mujoco.MjData) -> float:
        px, py = self.pelvis_xy(data)
        gx, gy = self.goal_xy
        return float(np.hypot(gx - px, gy - py))

    def succeeded(self, data: mujoco.MjData) -> bool:
        return self.distance_xy(data) < self.goal_tol

    def in_contact_with_props(self, data: mujoco.MjData) -> bool:
        if not self._prop_geom_ids:
            return False
        for i in range(data.ncon):
            con = data.contact[i]
            g1 = int(con.geom1)
            g2 = int(con.geom2)
            a_prop = g1 in self._prop_geom_ids
            b_prop = g2 in self._prop_geom_ids
            if a_prop ^ b_prop:
                # Один geom — prop, другой — не floor (plane часто geom 0).
                other = g2 if a_prop else g1
                other_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, other)
                if other_name == "floor":
                    continue
                return True
        return False

    def on_reset(self, data: mujoco.MjData) -> None:
        """Вызвать после reset позы робота; layout props не трогаем."""
        mujoco.mj_forward(self.model, data)
        self._prev_dist = self.distance_xy(data)
        self._last_progress = 0.0
        self._last_contact = False

    def reward(self, data: mujoco.MjData) -> float:
        dist = self.distance_xy(data)
        if self._prev_dist is None:
            self._prev_dist = dist
        progress = float(self._prev_dist - dist)
        self._prev_dist = dist
        self._last_progress = progress
        contact = self.in_contact_with_props(data)
        self._last_contact = contact
        r = self.progress_scale * progress
        if contact:
            r -= self.contact_penalty
        r += self.upright_bonus * self.upright(data)
        return float(r)

    def done(
        self,
        data: mujoco.MjData,
        step_index: int,
        max_steps: int,
    ) -> bool:
        if max_steps < 0:
            raise ValueError("max_steps must be >= 0")
        if self.succeeded(data) or self.fallen(data):
            return True
        return step_index >= max_steps

    def status(self, data: mujoco.MjData, step_index: int, max_steps: int) -> AvoidStatus:
        if self.succeeded(data):
            return "success"
        if self.fallen(data):
            return "fallen"
        if step_index >= max_steps:
            return "max_steps"
        return "ok"

    def info(
        self,
        data: mujoco.MjData,
        step_index: int = 0,
        max_steps: int = 0,
    ) -> AvoidObstaclesInfo:
        return AvoidObstaclesInfo(
            n_props=self.n_props if self.n_props else len(self._prop_geom_ids),
            status=self.status(data, step_index, max_steps),
            dist_to_goal=self.distance_xy(data),
            progress=float(self._last_progress),
            in_contact=bool(self._last_contact or self.in_contact_with_props(data)),
            goal_xy=self.goal_xy,
            note="",
        )
