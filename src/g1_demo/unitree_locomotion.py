"""Штатная Unitree ONNX-локомоция для G1 29dof (velocity + mimic jump).

Заменяет самодельный sinusoid ``GotoAssist``. Политики из
``g1_demo/policies/`` (см. ``SOURCE.md``): velocity-mjlab walk/stand и
JumpingJacks mimic.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

import mujoco
import numpy as np

from g1_device.joint_map import actuator_map
from g1_demo.local_planner import ObstacleDisk, plan_waypoint

try:
    import onnxruntime as ort
except ImportError:  # pragma: no cover - optional dep
    ort = None  # type: ignore[assignment]

PELVIC_BODY = "pelvis"
TORSO_BODY = "torso_link"
CONTROL_HZ = 50.0
GAIT_PERIOD = 0.6

ModeName = Literal["stand", "walk", "jump"]


def policies_root() -> Path:
    # Не класть в g1_assets/: MuJoCo asset-map ключует по basename и ругается
    # на два deploy.yaml.
    return Path(__file__).resolve().parent / "policies"


def velocity_policy_dir() -> Path:
    return policies_root() / "velocity"


def jumpingjacks_policy_dir() -> Path:
    return policies_root() / "jumpingjacks"


def onnxruntime_available() -> bool:
    return ort is not None


def _parse_csv_floats(text: str) -> np.ndarray:
    return np.asarray([float(x) for x in text.split(",") if x.strip()], dtype=np.float64)


def _quat_wxyz_to_mat(q: np.ndarray) -> np.ndarray:
    """MuJoCo quaternion (w, x, y, z) → 3×3 rotation matrix (body→world)."""
    w, x, y, z = (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _yaw_from_quat(q: np.ndarray) -> float:
    w, x, y, z = (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


class _OnnxActor:
    def __init__(self, onnx_path: Path) -> None:
        if ort is None:
            raise ImportError(
                "onnxruntime required for Unitree locomotion policies; "
                "pip install onnxruntime"
            )
        self.session = ort.InferenceSession(
            str(onnx_path), providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        meta = self.session.get_modelmeta().custom_metadata_map
        self.joint_names = [n.strip() for n in meta["joint_names"].split(",")]
        self.default_pos = _parse_csv_floats(meta["default_joint_pos"])
        self.action_scale = _parse_csv_floats(meta["action_scale"])
        self.stiffness = _parse_csv_floats(meta["joint_stiffness"])
        self.damping = _parse_csv_floats(meta["joint_damping"])
        self.control_hz = float(meta.get("control_frequency_hz", CONTROL_HZ))
        obs_shape = self.session.get_inputs()[0].shape
        self.obs_dim = int(obs_shape[-1])
        act_shape = self.session.get_outputs()[0].shape
        self.act_dim = int(act_shape[-1])
        if len(self.joint_names) != self.act_dim:
            raise ValueError(
                f"joint_names ({len(self.joint_names)}) != act_dim ({self.act_dim})"
            )

    def infer(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float32).reshape(1, -1)
        out = self.session.run(None, {self.input_name: x})[0]
        return np.asarray(out, dtype=np.float64).reshape(-1)


class UnitreeLocomotion:
    """ONNX velocity (walk/stand) + JumpingJacks mimic на MuJoCo torque-актуаторах."""

    def __init__(
        self,
        model: mujoco.MjModel,
        *,
        goal_xy: tuple[float, float] = (2.0, 0.0),
        walk_speed: float = 0.5,
        goal_tol: float = 0.25,
        yaw_gain: float = 1.2,
        max_yaw_rate: float = 0.8,
        velocity_dir: Path | None = None,
        jump_dir: Path | None = None,
    ) -> None:
        self.model = model
        self.slots = actuator_map(model)
        if len(self.slots) != 29:
            raise ValueError(f"expected 29 actuators, got {len(self.slots)}")
        self.goal_xy = (float(goal_xy[0]), float(goal_xy[1]))
        self.walk_speed = float(walk_speed)
        self.goal_tol = float(goal_tol)
        self.yaw_gain = float(yaw_gain)
        self.max_yaw_rate = float(max_yaw_rate)
        self.mode: ModeName = "stand"
        self._physics_steps = 0
        self._phase_t = 0.0
        self._last_action = np.zeros(29, dtype=np.float64)
        self._q_des = np.zeros(29, dtype=np.float64)
        self._cmd = np.zeros(3, dtype=np.float64)
        self._obstacles: list[ObstacleDisk] = []
        self._waypoint_xy: tuple[float, float] = self.goal_xy
        self._prefer_side: float | None = None

        pelvis = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, PELVIC_BODY)
        if pelvis < 0:
            raise ValueError(f"body {PELVIC_BODY!r} not found")
        self._pelvis_id = int(pelvis)
        torso = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, TORSO_BODY)
        self._torso_id = int(torso) if torso >= 0 else self._pelvis_id

        vdir = Path(velocity_dir) if velocity_dir else velocity_policy_dir()
        jdir = Path(jump_dir) if jump_dir else jumpingjacks_policy_dir()
        self._walk = _OnnxActor(vdir / "exported" / "policy.onnx")
        self._jump = _OnnxActor(jdir / "exported" / "policy.onnx")
        self._bind_joint_order(self._walk)
        self._bind_joint_order(self._jump)
        self._q_des[:] = self._walk.default_pos

        motion_path = jdir / "params" / "motion.npz"
        motion = np.load(motion_path)
        self._motion_joint_pos = np.asarray(motion["joint_pos"], dtype=np.float64)
        self._motion_joint_vel = np.asarray(motion["joint_vel"], dtype=np.float64)
        # Root (pelvis) quat per frame; torso anchor = root ⊗ waist (как State_Mimic).
        self._motion_root_quat = np.asarray(motion["body_quat_w"][:, 0, :], dtype=np.float64)
        fps = float(np.asarray(motion["fps"]).reshape(-1)[0])
        self._motion_dt = 1.0 / fps
        self._motion_n = int(self._motion_joint_pos.shape[0])
        self._motion_i = 0
        self._jump_init_yaw = 0.0
        self._decimation = max(
            1, int(round((1.0 / self._walk.control_hz) / float(model.opt.timestep)))
        )

    def _bind_joint_order(self, actor: _OnnxActor) -> None:
        """Проверка: ONNX joint_names совпадают с актуаторами модели 0..28."""
        expected = [f"{s.actuator_name}_joint" for s in self.slots]
        if list(actor.joint_names) != expected:
            # Allow if same set with same order after strip
            if [n.replace("_joint", "") for n in actor.joint_names] != [
                s.actuator_name for s in self.slots
            ]:
                raise ValueError(
                    "ONNX joint order does not match model actuators:\n"
                    f"  onnx={actor.joint_names[:3]}...\n"
                    f"  model={expected[:3]}..."
                )

    def set_goal(self, x: float, y: float) -> None:
        self.goal_xy = (float(x), float(y))
        self._waypoint_xy = self.goal_xy

    def set_obstacles(self, obstacles: list[ObstacleDisk] | tuple[ObstacleDisk, ...] | None) -> None:
        """Диски props для локального планировщика (пусто = прямой goto)."""
        self._obstacles = list(obstacles or ())

    def set_mode(self, mode: ModeName) -> None:
        if mode not in ("stand", "walk", "jump"):
            raise ValueError(f"unknown locomotion mode {mode!r}")
        if mode == self.mode:
            return
        self.mode = mode
        self._last_action[:] = 0.0
        if mode == "jump":
            self._motion_i = 0
        if mode == "stand":
            self._cmd[:] = 0.0

    def reset(self, data: mujoco.MjData) -> None:
        self._physics_steps = 0
        self._phase_t = 0.0
        self._last_action[:] = 0.0
        self._motion_i = 0
        self._cmd[:] = 0.0
        self._prefer_side = None
        self._waypoint_xy = self.goal_xy
        self._q_des[:] = self._walk.default_pos
        q = data.qpos[3:7]
        self._jump_init_yaw = _yaw_from_quat(q)

    def capture_pose(self, data: mujoco.MjData) -> None:
        """Совместимость с прежним Assist API; для ONNX не нужна."""
        self.reset(data)

    def clear_xfrc(self, data: mujoco.MjData) -> None:
        data.xfrc_applied[:] = 0.0

    def _joint_state(self, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
        q = np.empty(29, dtype=np.float64)
        qd = np.empty(29, dtype=np.float64)
        for s in self.slots:
            q[s.index] = float(data.qpos[s.qpos_adr])
            qd[s.index] = float(data.qvel[s.qvel_adr])
        return q, qd

    def _base_ang_vel(self, data: mujoco.MjData) -> np.ndarray:
        # Free-joint angular part of qvel is in the body frame (MuJoCo).
        return np.asarray(data.qvel[3:6], dtype=np.float64)

    def _projected_gravity(self, data: mujoco.MjData) -> np.ndarray:
        R = _quat_wxyz_to_mat(data.qpos[3:7])
        # gravity direction in body frame: R^T @ [0,0,-1]
        return R.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)

    def _gait_phase(self, cmd: np.ndarray) -> np.ndarray:
        total = float(np.linalg.norm(cmd[:2]) + abs(cmd[2]))
        if total <= 0.1:
            return np.zeros(2, dtype=np.float64)
        phase = (self._phase_t % GAIT_PERIOD) / GAIT_PERIOD
        return np.array(
            [math.sin(2.0 * math.pi * phase), math.cos(2.0 * math.pi * phase)],
            dtype=np.float64,
        )

    def _command_toward_goal(self, data: mujoco.MjData) -> np.ndarray:
        pid = self._pelvis_id
        px = float(data.xpos[pid, 0])
        py = float(data.xpos[pid, 1])
        gx, gy = self.goal_xy
        dist_goal = math.hypot(gx - px, gy - py)
        if dist_goal < self.goal_tol:
            self._waypoint_xy = (gx, gy)
            return np.zeros(3, dtype=np.float64)

        # Локальный планировщик: cmd на промежуточный waypoint вокруг props.
        if self._prefer_side is None and self._obstacles:
            self._prefer_side = 1.0 if (gy - py) >= 0.0 else -1.0
        wx, wy = plan_waypoint(
            (px, py),
            (gx, gy),
            self._obstacles,
            prefer_side=self._prefer_side,
        )
        self._waypoint_xy = (wx, wy)

        dx = wx - px
        dy = wy - py
        dist = math.hypot(dx, dy)
        if dist < max(0.12, self.goal_tol * 0.5):
            # Дошли до offset — целимся в финальную цель (следующий тик пересчитает).
            dx, dy = gx - px, gy - py
            dist = math.hypot(dx, dy)
            if dist < self.goal_tol:
                return np.zeros(3, dtype=np.float64)

        yaw = _yaw_from_quat(data.qpos[3:7])
        # World → body (yaw only)
        c, s = math.cos(yaw), math.sin(yaw)
        bx = c * dx + s * dy
        by = -s * dx + c * dy
        # Desired heading toward waypoint (not through the box)
        desired_yaw = math.atan2(dy, dx)
        yaw_err = (desired_yaw - yaw + math.pi) % (2.0 * math.pi) - math.pi
        wz = float(np.clip(self.yaw_gain * yaw_err, -self.max_yaw_rate, self.max_yaw_rate))
        speed = self.walk_speed
        # Ближе к финальной цели — тормозим; у waypoint оставляем ход.
        if dist_goal < 0.8:
            speed *= max(0.25, dist_goal / 0.8)
        n = math.hypot(bx, by) + 1e-9
        vx = speed * bx / n
        vy = speed * by / n
        # Prefer forward walk; damp lateral when facing waypoint
        if abs(yaw_err) < 0.35:
            vy *= 0.35
        return np.array([vx, vy, wz], dtype=np.float64)

    def _pd_torque(self, data: mujoco.MjData, actor: _OnnxActor) -> np.ndarray:
        q, qd = self._joint_state(data)
        ctrl = np.zeros(29, dtype=np.float64)
        for i in range(29):
            tau = actor.stiffness[i] * (self._q_des[i] - q[i]) - actor.damping[i] * qd[i]
            lo, hi = self.model.actuator_ctrlrange[i]
            ctrl[i] = float(np.clip(tau, lo, hi))
        return ctrl

    def _update_walk_action(self, data: mujoco.MjData) -> None:
        if self.mode == "stand":
            cmd = np.zeros(3, dtype=np.float64)
        else:
            cmd = self._command_toward_goal(data)
        self._cmd = cmd
        q, qd = self._joint_state(data)
        default = self._walk.default_pos
        obs = np.concatenate(
            [
                self._base_ang_vel(data),
                self._projected_gravity(data),
                cmd,
                self._gait_phase(cmd),
                q - default,
                qd,
                self._last_action,
            ]
        )
        if obs.shape[0] != self._walk.obs_dim:
            raise RuntimeError(
                f"walk obs dim {obs.shape[0]} != policy {self._walk.obs_dim}"
            )
        action = self._walk.infer(obs)
        self._last_action = action
        self._q_des = default + self._walk.action_scale * action

    @staticmethod
    def _qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        aw, ax, ay, az = a
        bw, bx, by, bz = b
        return np.array(
            [
                aw * bw - ax * bx - ay * by - az * bz,
                aw * bx + ax * bw + ay * bz - az * by,
                aw * by - ax * bz + ay * bw + az * bx,
                aw * bz + ax * by - ay * bx + az * bw,
            ],
            dtype=np.float64,
        )

    @staticmethod
    def _qconj(a: np.ndarray) -> np.ndarray:
        return np.array([a[0], -a[1], -a[2], -a[3]], dtype=np.float64)

    @staticmethod
    def _waist_quat(yaw: float, roll: float, pitch: float) -> np.ndarray:
        cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
        cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
        cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
        qz = np.array([cy, 0.0, 0.0, sy], dtype=np.float64)
        qx = np.array([cr, sr, 0.0, 0.0], dtype=np.float64)
        qy = np.array([cp, 0.0, sp, 0.0], dtype=np.float64)
        return UnitreeLocomotion._qmul(UnitreeLocomotion._qmul(qz, qx), qy)

    def _torso_quat_w(self, data: mujoco.MjData) -> np.ndarray:
        """World quat of torso ≈ pelvis ⊗ waist_yaw ⊗ waist_roll ⊗ waist_pitch."""
        root = np.asarray(data.qpos[3:7], dtype=np.float64)
        q, _ = self._joint_state(data)
        waist = self._waist_quat(float(q[12]), float(q[13]), float(q[14]))
        return self._qmul(root, waist)

    def _ref_torso_quat_w(self, frame: int) -> np.ndarray:
        root = self._motion_root_quat[frame]
        jp = self._motion_joint_pos[frame]
        waist = self._waist_quat(float(jp[12]), float(jp[13]), float(jp[14]))
        return self._qmul(root, waist)

    def _motion_anchor_ori_b(self, data: mujoco.MjData) -> np.ndarray:
        # Как State_Mimic: (init_yaw ⊗ ref_torso)^* ⊗ real_torso → 6D rows.
        ref_q = self._ref_torso_quat_w(self._motion_i % self._motion_n)
        real_q = self._torso_quat_w(data)
        yaw0 = self._jump_init_yaw
        cy, sy = math.cos(yaw0 * 0.5), math.sin(yaw0 * 0.5)
        init_q = np.array([cy, 0.0, 0.0, sy], dtype=np.float64)
        aligned_ref = self._qmul(init_q, ref_q)
        rot_q = self._qmul(self._qconj(aligned_ref), real_q)
        rot = _quat_wxyz_to_mat(rot_q).T
        return np.array(
            [rot[0, 0], rot[0, 1], rot[1, 0], rot[1, 1], rot[2, 0], rot[2, 1]],
            dtype=np.float64,
        )

    def _update_jump_action(self, data: mujoco.MjData) -> None:
        i = self._motion_i % self._motion_n
        motion_pos = self._motion_joint_pos[i]
        motion_vel = self._motion_joint_vel[i]
        q, qd = self._joint_state(data)
        default = self._jump.default_pos
        obs = np.concatenate(
            [
                motion_pos,
                motion_vel,
                self._motion_anchor_ori_b(data),
                self._base_ang_vel(data),
                q - default,
                qd,
                self._last_action,
            ]
        )
        if obs.shape[0] != self._jump.obs_dim:
            raise RuntimeError(
                f"jump obs dim {obs.shape[0]} != policy {self._jump.obs_dim}"
            )
        action = self._jump.infer(obs)
        self._last_action = action
        self._q_des = default + self._jump.action_scale * action
        self._motion_i = (self._motion_i + 1) % self._motion_n

    def apply(self, data: mujoco.MjData) -> np.ndarray:
        """Один physics-step: PD каждый шаг, ONNX каждые ``decimation`` шагов."""
        self.clear_xfrc(data)
        if self._physics_steps % self._decimation == 0:
            if self.mode == "jump":
                self._update_jump_action(data)
            else:
                self._update_walk_action(data)
            self._phase_t += 1.0 / self._walk.control_hz
        actor = self._jump if self.mode == "jump" else self._walk
        ctrl = self._pd_torque(data, actor)
        self._physics_steps += 1
        return ctrl
