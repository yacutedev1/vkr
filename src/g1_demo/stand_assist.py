"""Демо-стабилизация стойки без обученной политики.

Актуаторы G1 — ``motor`` (torque). Open-loop zeros/hold не удерживают
плавающее основание: робот за ~500 шагов tipped (upright < порог).

Для UI «стойка» без MLP: PD по суставам к позе keyframe + внешний
момент/сила на pelvis (xfrc), чтобы демо не падало сразу. Это assist для
защиты ВКР, не заявка на баланс-контроллер робота.
"""

from __future__ import annotations

import mujoco
import numpy as np

from g1_device.joint_map import actuator_map

PELVIC_BODY = "pelvis"
DEFAULT_TARGET_HEIGHT = 0.793


class StandAssist:
    """PD суставов + pelvis assist через ``data.xfrc_applied``."""

    def __init__(
        self,
        model: mujoco.MjModel,
        *,
        kp: float = 80.0,
        kd: float = 2.0,
        k_upright: float = 200.0,
        kd_ang: float = 20.0,
        k_height: float = 300.0,
        kd_height: float = 50.0,
        target_height: float = DEFAULT_TARGET_HEIGHT,
    ) -> None:
        self.model = model
        self.slots = actuator_map(model)
        self.kp = float(kp)
        self.kd = float(kd)
        self.k_upright = float(k_upright)
        self.kd_ang = float(kd_ang)
        self.k_height = float(k_height)
        self.kd_height = float(kd_height)
        self.target_height = float(target_height)
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, PELVIC_BODY)
        if body_id < 0:
            raise ValueError(f"body {PELVIC_BODY!r} not found")
        self._pelvis_id = int(body_id)
        self.q_des = np.zeros(model.nu, dtype=float)

    def capture_pose(self, data: mujoco.MjData) -> None:
        """Запомнить текущие углы суставов как цель PD."""
        self.q_des = np.array(
            [float(data.qpos[s.qpos_adr]) for s in self.slots], dtype=float
        )

    def clear_xfrc(self, data: mujoco.MjData) -> None:
        data.xfrc_applied[:] = 0.0

    def apply(self, data: mujoco.MjData) -> np.ndarray:
        """Записать xfrc и вернуть вектор ``ctrl`` (torque PD)."""
        self.clear_xfrc(data)
        ctrl = np.zeros(self.model.nu, dtype=float)
        for s in self.slots:
            q = float(data.qpos[s.qpos_adr])
            qd = float(data.qvel[s.qvel_adr])
            tau = self.kp * (self.q_des[s.index] - q) - self.kd * qd
            lo, hi = self.model.actuator_ctrlrange[s.index]
            ctrl[s.index] = float(np.clip(tau, lo, hi))

        pid = self._pelvis_id
        R = data.xmat[pid].reshape(3, 3)
        z_body = R[:, 2]
        tau = self.k_upright * np.cross(z_body, np.array([0.0, 0.0, 1.0]))
        tau = tau - self.kd_ang * np.asarray(data.qvel[3:6], dtype=float)
        data.xfrc_applied[pid, 3:6] = tau
        h_err = self.target_height - float(data.xpos[pid, 2])
        vz = float(data.qvel[2])
        data.xfrc_applied[pid, 2] = self.k_height * h_err - self.kd_height * vz
        return ctrl
