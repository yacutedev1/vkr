"""Демо-локомоция к цели для задачи обхода (без обученной walk-политики).

``stand`` удерживает точку — после «стойка»→«обход» робот почти не идёт.
Ранний ``GotoAssist`` только форсил ``qvel`` корня при PD-стойке: pelvis
ехал в XY, но стопы оставались «приклеены» (lean-only, L/R in-phase).

Сейчас: open-loop gait reference (антифаза L/R по hip/knee/ankle) + upright
+ cruise ``qvel`` к ``goal_xy``. MVP для видимости шагов на защите, не
обученный gait-контроллер.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from g1_demo.stand_assist import StandAssist

# Сагиттальные суставы ног: амплитуды gait-offset относительно стойки.
_LEG_GAIT_NAMES = (
    "left_hip_pitch",
    "left_knee",
    "left_ankle_pitch",
    "right_hip_pitch",
    "right_knee",
    "right_ankle_pitch",
)


class GotoAssist(StandAssist):
    """StandAssist + антифазный gait + горизонтальная скорость корня к цели."""

    def __init__(
        self,
        model: mujoco.MjModel,
        *,
        goal_xy: tuple[float, float] = (2.0, 0.0),
        cruise_speed: float = 0.35,
        goal_tol: float = 0.25,
        cadence_hz: float = 1.7,
        hip_amp: float = 0.42,
        knee_amp: float = 0.70,
        ankle_amp: float = 0.28,
        kp: float = 160.0,
        kd: float = 5.0,
        k_upright: float = 700.0,
        kd_ang: float = 50.0,
        k_height: float = 800.0,
        kd_height: float = 95.0,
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
        self.cadence_hz = float(cadence_hz)
        self.hip_amp = float(hip_amp)
        self.knee_amp = float(knee_amp)
        self.ankle_amp = float(ankle_amp)
        self._phase = 0.0
        self.q_stand = np.array(self.q_des, dtype=float, copy=True)
        name_to_index = {s.actuator_name: s.index for s in self.slots}
        missing = [n for n in _LEG_GAIT_NAMES if n not in name_to_index]
        if missing:
            raise ValueError(f"gait joints missing from actuator map: {missing}")
        self._gait_idx = {n: name_to_index[n] for n in _LEG_GAIT_NAMES}

    def set_goal(self, x: float, y: float) -> None:
        self.goal_xy = (float(x), float(y))

    def capture_pose(self, data: mujoco.MjData) -> None:
        super().capture_pose(data)
        self.q_stand = np.array(self.q_des, dtype=float, copy=True)
        self._phase = 0.0

    def _leg_offsets(self, phase: float) -> dict[str, float]:
        """Один шаг: hip swing + knee flex на swing, ankle компенсирует."""
        s = math.sin(phase)
        # Сгиб колена на swing (sin>0 → нога впереди): max(0, sin).
        swing = max(0.0, s)
        hip = self.hip_amp * s
        knee = self.knee_amp * swing
        ankle = -self.ankle_amp * s - 0.35 * knee
        return {"hip": hip, "knee": knee, "ankle": ankle}

    def _apply_gait_targets(self, walking: bool) -> None:
        self.q_des = np.array(self.q_stand, dtype=float, copy=True)
        if not walking:
            return
        left = self._leg_offsets(self._phase)
        right = self._leg_offsets(self._phase + math.pi)
        self.q_des[self._gait_idx["left_hip_pitch"]] += left["hip"]
        self.q_des[self._gait_idx["left_knee"]] += left["knee"]
        self.q_des[self._gait_idx["left_ankle_pitch"]] += left["ankle"]
        self.q_des[self._gait_idx["right_hip_pitch"]] += right["hip"]
        self.q_des[self._gait_idx["right_knee"]] += right["knee"]
        self.q_des[self._gait_idx["right_ankle_pitch"]] += right["ankle"]

    def apply(self, data: mujoco.MjData) -> np.ndarray:
        pid = self._pelvis_id
        px = float(data.xpos[pid, 0])
        py = float(data.xpos[pid, 1])
        dx = self.goal_xy[0] - px
        dy = self.goal_xy[1] - py
        dist = math.hypot(dx, dy)
        walking = dist > self.goal_tol
        if walking:
            self._phase += 2.0 * math.pi * self.cadence_hz * float(self.model.opt.timestep)
        self._apply_gait_targets(walking)
        ctrl = super().apply(data)
        if not walking:
            return ctrl
        ux, uy = dx / dist, dy / dist
        # Скорость корня к цели (трение стоп гасит чистую силу).
        speed = min(self.cruise_speed, 0.9 * dist)
        data.qvel[0] = speed * ux
        data.qvel[1] = speed * uy
        return ctrl
