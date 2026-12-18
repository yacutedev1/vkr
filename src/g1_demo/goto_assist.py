"""Демо-локомоция к цели для задачи обхода (без обученной walk-политики).

``stand`` удерживает точку — после «стойка»→«обход» робот почти не идёт.
Ранний ``GotoAssist`` форсил ``qvel`` при PD-стойке → lean-only, стопы glued.
PR #19: антифазная синусоида + hard cruise; hip+ в G1 уводит стопу **назад**
(arabesque) + COM впереди стоп (lean/slip).

Сейчас: biped stance/swing, **hip− = swing вперёд** (знак G1 axis +Y),
клиренс коленом, ankle push-off, сильный upright, soft cruise с лимитом lead.
MVP для защиты, не RL-gait.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from g1_demo.stand_assist import StandAssist

# Сагиттальные суставы ног. G1 hip_pitch axis +Y: hip− ≈ бедро вперёд (+X),
# hip+ ≈ бедро назад; knee+ = сгиб; ankle− ≈ push-off.
_LEG_GAIT_NAMES = (
    "left_hip_pitch",
    "left_knee",
    "left_ankle_pitch",
    "right_hip_pitch",
    "right_knee",
    "right_ankle_pitch",
)

_LEFT_FOOT = "left_ankle_roll_link"
_RIGHT_FOOT = "right_ankle_roll_link"
_TORSO_BODY = "torso_link"
_WAIST_NAMES = ("waist_yaw", "waist_roll", "waist_pitch")


def _smoothstep(u: float) -> float:
    """C1 Hermite на [0, 1]."""
    u = min(1.0, max(0.0, u))
    return u * u * (3.0 - 2.0 * u)


class GotoAssist(StandAssist):
    """StandAssist + biped walk cycle + lead-limited horizontal assist."""

    def __init__(
        self,
        model: mujoco.MjModel,
        *,
        goal_xy: tuple[float, float] = (2.0, 0.0),
        cruise_speed: float = 0.36,
        goal_tol: float = 0.25,
        cadence_hz: float = 1.35,
        hip_swing: float = 0.46,
        hip_rear: float = 0.03,
        knee_swing: float = 0.82,
        ankle_swing: float = 0.22,
        ankle_push: float = 0.34,
        k_cruise: float = 100.0,
        max_lead: float = 0.18,
        k_torso_upright: float = 1100.0,
        waist_kp_scale: float = 3.0,
        # Лёгкий отрицательный bias waist_pitch (разгиб) против lean торса.
        waist_pitch_bias: float = -0.10,
        kp: float = 220.0,
        kd: float = 7.0,
        k_upright: float = 1600.0,
        kd_ang: float = 90.0,
        k_height: float = 950.0,
        kd_height: float = 120.0,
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
        self.hip_swing = float(hip_swing)
        self.hip_rear = float(hip_rear)
        self.knee_swing = float(knee_swing)
        self.ankle_swing = float(ankle_swing)
        self.ankle_push = float(ankle_push)
        self.k_cruise = float(k_cruise)
        self.max_lead = float(max_lead)
        self.k_torso_upright = float(k_torso_upright)
        self.waist_kp_scale = float(waist_kp_scale)
        self.waist_pitch_bias = float(waist_pitch_bias)
        # Совместимость со старыми именами амплитуд (тесты/вызовы).
        self.hip_amp = self.hip_swing
        self.knee_amp = self.knee_swing
        self.ankle_amp = self.ankle_swing
        self._phase = 0.0
        self.q_stand = np.array(self.q_des, dtype=float, copy=True)
        name_to_index = {s.actuator_name: s.index for s in self.slots}
        missing = [n for n in _LEG_GAIT_NAMES if n not in name_to_index]
        if missing:
            raise ValueError(f"gait joints missing from actuator map: {missing}")
        self._gait_idx = {n: name_to_index[n] for n in _LEG_GAIT_NAMES}
        self._waist_idx = {
            n: name_to_index[n] for n in _WAIST_NAMES if n in name_to_index
        }
        lf = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, _LEFT_FOOT)
        rf = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, _RIGHT_FOOT)
        tid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, _TORSO_BODY)
        if lf < 0 or rf < 0:
            raise ValueError("gait foot bodies missing from model")
        if tid < 0:
            raise ValueError(f"body {_TORSO_BODY!r} not found")
        self._left_foot_id = int(lf)
        self._right_foot_id = int(rf)
        self._torso_id = int(tid)

    def set_goal(self, x: float, y: float) -> None:
        self.goal_xy = (float(x), float(y))

    def capture_pose(self, data: mujoco.MjData) -> None:
        super().capture_pose(data)
        self.q_stand = np.array(self.q_des, dtype=float, copy=True)
        self._phase = 0.0

    def _leg_offsets(self, phase: float) -> dict[str, float]:
        """Swing: hip− вперёд; stance: лёгкий hip+ только для push, не arabesque."""
        ph = phase % (2.0 * math.pi)
        if ph < math.pi:
            u = _smoothstep(ph / math.pi)
            hip = -self.hip_swing * u
            lift = math.sin(ph)
            knee = self.knee_swing * lift
            ankle = self.ankle_swing * lift
            swing = lift
        else:
            u = _smoothstep((ph - math.pi) / math.pi)
            hip = -self.hip_swing * (1.0 - u) + self.hip_rear * u
            knee = 0.10 * self.knee_swing * (1.0 - u)
            push_u = _smoothstep(max(0.0, (u - 0.55) / 0.45))
            ankle = -self.ankle_push * push_u
            swing = 0.0
        return {"hip": hip, "knee": knee, "ankle": ankle, "swing": swing}

    def _apply_gait_targets(
        self,
        data: mujoco.MjData,
        walking: bool,
        ux: float,
        uy: float,
    ) -> None:
        self.q_des = np.array(self.q_stand, dtype=float, copy=True)
        if not walking:
            return
        left = self._leg_offsets(self._phase)
        right = self._leg_offsets(self._phase + math.pi)
        pid = self._pelvis_id
        px = float(data.xpos[pid, 0])
        py = float(data.xpos[pid, 1])

        def catch_up(foot_id: int, swing_w: float) -> float:
            """Доп. hip− (вперёд), если swing-стопа позади pelvis вдоль цели."""
            if swing_w <= 1e-3:
                return 0.0
            fx = float(data.xpos[foot_id, 0])
            fy = float(data.xpos[foot_id, 1])
            behind = (px - fx) * ux + (py - fy) * uy
            err = behind + 0.08
            return -float(np.clip(0.75 * err, 0.0, 0.28)) * swing_w

        left["hip"] += catch_up(self._left_foot_id, left["swing"])
        right["hip"] += catch_up(self._right_foot_id, right["swing"])
        left["hip"] = float(np.clip(left["hip"], -0.65, 0.06))
        right["hip"] = float(np.clip(right["hip"], -0.65, 0.06))
        left["knee"] = float(np.clip(left["knee"], 0.0, 0.95))
        right["knee"] = float(np.clip(right["knee"], 0.0, 0.95))

        self.q_des[self._gait_idx["left_hip_pitch"]] += left["hip"]
        self.q_des[self._gait_idx["left_knee"]] += left["knee"]
        self.q_des[self._gait_idx["left_ankle_pitch"]] += left["ankle"]
        self.q_des[self._gait_idx["right_hip_pitch"]] += right["hip"]
        self.q_des[self._gait_idx["right_knee"]] += right["knee"]
        self.q_des[self._gait_idx["right_ankle_pitch"]] += right["ankle"]

        # Талия: держим stand + лёгкий разгиб pitch (против lean торса).
        for name, gi in self._waist_idx.items():
            self.q_des[gi] = float(self.q_stand[gi])
            if name == "waist_pitch":
                self.q_des[gi] += self.waist_pitch_bias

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
            ux, uy = dx / dist, dy / dist
        else:
            ux, uy = 1.0, 0.0
        self._apply_gait_targets(data, walking, ux, uy)
        ctrl = super().apply(data)

        # Жёстче PD по талии (после base apply — перезаписываем ctrl waist).
        for name, gi in self._waist_idx.items():
            slot = self.slots[gi]
            q = float(data.qpos[slot.qpos_adr])
            qd = float(data.qvel[slot.qvel_adr])
            kp_w = self.kp * self.waist_kp_scale
            tau = kp_w * (self.q_des[gi] - q) - self.kd * qd
            lo, hi = self.model.actuator_ctrlrange[gi]
            ctrl[gi] = float(np.clip(tau, lo, hi))
            data.ctrl[gi] = ctrl[gi]

        # Upright на torso_link: pelvis upright ≠ вертикальный торс при waist bend.
        tid = self._torso_id
        R_t = data.xmat[tid].reshape(3, 3)
        z_torso = R_t[:, 2]
        tau_t = self.k_torso_upright * np.cross(z_torso, np.array([0.0, 0.0, 1.0]))
        data.xfrc_applied[tid, 3:6] = tau_t

        if not walking:
            return ctrl

        lx = float(data.xpos[self._left_foot_id, 0])
        ly = float(data.xpos[self._left_foot_id, 1])
        rx = float(data.xpos[self._right_foot_id, 0])
        ry = float(data.xpos[self._right_foot_id, 1])
        mid_x = 0.5 * (lx + rx)
        mid_y = 0.5 * (ly + ry)
        lead = (px - mid_x) * ux + (py - mid_y) * uy

        if lead <= self.max_lead:
            scale = 1.0
        else:
            scale = max(0.15, 1.0 - (lead - self.max_lead) / 0.25)

        speed = min(self.cruise_speed, 0.85 * dist) * scale
        # Сила + мягкий blend qvel (не hard set каждый шаг — меньше slip/lean).
        vx_err = speed * ux - float(data.qvel[0])
        vy_err = speed * uy - float(data.qvel[1])
        data.xfrc_applied[pid, 0] += self.k_cruise * vx_err
        data.xfrc_applied[pid, 1] += self.k_cruise * vy_err
        blend = 0.18 * scale
        data.qvel[0] = (1.0 - blend) * float(data.qvel[0]) + blend * speed * ux
        data.qvel[1] = (1.0 - blend) * float(data.qvel[1]) + blend * speed * uy
        return ctrl
