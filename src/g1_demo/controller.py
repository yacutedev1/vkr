"""Headless-сессия демо: загрузка сцены, шаг, журнал, save/replay.

GUI и MuJoCo viewer сюда не входят — только логика, покрываемая тестами.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import mujoco
import numpy as np

from g1_assets import SCENE_XML
from datetime import datetime, timezone
import shutil
import subprocess

from g1_demo.camera import CAMERA_PRESETS, CameraPreset
from g1_demo.props import (
    Prop,
    PropLayout,
    PropType,
    default_prop,
    goal_mocap_id,
    load_layout,
    load_scene_with_props,
    prop_mocap_id,
    save_layout,
    yaw_deg_from_quat_wxyz,
    yaw_quat_wxyz,
)
from g1_demo.sim_cameras import (
    CAMERA_LABELS_RU,
    ONBOARD_FRONT,
    list_model_cameras,
    render_sim_camera,
)
from g1_demo.video import render_frame, write_episode_video
from g1_demo.local_planner import ObstacleDisk, obstacles_from_props
from g1_demo.stand_assist import StandAssist
from g1_demo.unitree_locomotion import UnitreeLocomotion, onnxruntime_available
from g1_sim.episode import reset_episode
from g1_sim.sim import step
from g1_task import AvoidObstacles, StandBalance, TaskContract
from g1_task.avoid_obstacles import DEFAULT_GOAL_XY
from g1_task.contract import ACTION_DIM
from g1_train import MlpPolicy
from g1_twin import (
    DiscrepancyMetrics,
    RunLog,
    compare_run_to_model,
    format_text_report,
    load_run,
    save_run,
)

# goto — алиас walk-к-цели (совместимость тестов/UI); walk/jump — штатные ONNX.
PolicyName = Literal[
    "zeros", "hold", "mlp", "manual", "stand", "goto", "walk", "jump"
]
_LOCO_POLICIES = frozenset({"stand", "goto", "walk", "jump"})
RunMode = Literal["continuous", "steps"]
TaskName = Literal["none", "stand_balance", "avoid_obstacles"]
EpisodeUIStatus = Literal[
    "idle", "running", "paused", "fallen", "max_steps", "replay_done", "success"
]
JOINT_GROUPS: dict[str, tuple[int, int]] = {
    "left_leg": (0, 6),
    "right_leg": (6, 12),
    "waist": (12, 15),
    "left_arm": (15, 22),
    "right_arm": (22, 29),
}

# Короткие RU-подписи слотов 0..28 для слайдеров панели.
JOINT_SLOT_LABELS_RU: tuple[str, ...] = (
    "L бед.P",
    "L бед.R",
    "L бед.Y",
    "L колено",
    "L стоп.P",
    "L стоп.R",
    "R бед.P",
    "R бед.R",
    "R бед.Y",
    "R колено",
    "R стоп.P",
    "R стоп.R",
    "талия Y",
    "талия R",
    "талия P",
    "L плеч.P",
    "L плеч.R",
    "L плеч.Y",
    "L локоть",
    "L зап.R",
    "L зап.P",
    "L зап.Y",
    "R плеч.P",
    "R плеч.R",
    "R плеч.Y",
    "R локоть",
    "R зап.R",
    "R зап.P",
    "R зап.Y",
)

# Слотов слайдеров на группу (max = left/right arm = 7).
JOINT_SLIDER_SLOTS = 7


def _copy_to_clipboard(text: str) -> bool:
    """Best-effort clipboard: xclip/xsel/pbcopy или tkinter."""
    payload = text.encode("utf-8")
    for cmd in (
        ["xclip", "-selection", "clipboard"],
        ["xsel", "--clipboard", "--input"],
        ["pbcopy"],
    ):
        if shutil.which(cmd[0]) is None:
            continue
        try:
            subprocess.run(cmd, input=payload, check=True, timeout=2)
            return True
        except Exception:
            continue
    try:
        import tkinter as tk

        root = tk.Tk()
        root.withdraw()
        root.clipboard_clear()
        root.clipboard_append(text)
        root.update()
        root.destroy()
        return True
    except Exception:
        return False


@dataclass(frozen=True)
class DemoStatus:
    """Снимок статуса для UI / CLI."""

    loaded: bool
    running: bool
    nq: int
    nv: int
    nu: int
    time: float
    policy: PolicyName
    mode: RunMode
    task: TaskName
    steps_target: int
    steps_done: int
    last_reward: float
    episode_return: float
    episode_status: EpisodeUIStatus
    upright: float
    height: float
    log_path: str
    scene_path: str
    checkpoint_path: str
    message: str = ""
    sim_speed: float = 1.0
    seed: int = 0
    control_hz: float = 0.0
    observation_dim: int = 0
    action_dim: int = 0
    fallen: bool = False
    camera_preset: str = "default"
    obs_preview: str = ""
    contract_summary: str = ""
    before_return: float = 0.0
    before_status: str = ""
    after_return: float = 0.0
    after_status: str = ""
    policy_compare: str = ""
    experiment_dir: str = ""
    experiment_summary: str = ""
    joint_group: str = "left_leg"
    props_summary: str = ""
    selected_prop_id: str = ""
    props_count: int = 0
    props_dirty: bool = False
    goal_x: float = 0.0
    goal_y: float = 0.0
    dist_to_goal: float = 0.0
    goal_progress: float = 0.0
    in_contact_props: bool = False
    avoid_summary: str = ""
    drag_mode: bool = False
    log_preview: str = ""
    last_log_path: str = ""
    preview_camera: str = "onboard_front"
    preview_paused: bool = False
    sensors_text: str = ""
    camera_list: str = ""
    # Поля для синхронизации формы панели (объект / суставы).
    prop_x: float = 0.0
    prop_y: float = 0.0
    prop_z: float = 0.0
    prop_sx: float = 0.25
    prop_sy: float = 0.25
    prop_sz: float = 0.25
    prop_yaw: float = 0.0
    joint_slot_values: tuple[float, ...] = ()
    joint_slot_labels: tuple[str, ...] = ()
    joint_slot_count: int = 0


class DemoController:
    """Управление коротким прогоном G1 без GUI (open-loop или MLP из файла)."""

    def __init__(
        self,
        *,
        log_path: Path | str = Path("demo_run.npz"),
        policy: PolicyName = "zeros",
        mode: RunMode = "continuous",
        task: TaskName = "none",
        steps_target: int = 100,
        checkpoint_path: Path | str | None = None,
    ) -> None:
        self.model: mujoco.MjModel | None = None
        self.data: mujoco.MjData | None = None
        self.contract: TaskContract | None = None
        self.stand_task: StandBalance | AvoidObstacles | None = None
        self.scene_path = Path(SCENE_XML)
        self.props_layout = PropLayout()
        self.selected_prop_id = ""
        self.props_dirty = False
        self.viewer_reload_requested = False
        self.props_path = Path("props_layout.json")
        self.goal_xy = (float(DEFAULT_GOAL_XY[0]), float(DEFAULT_GOAL_XY[1]))
        self.dist_to_goal = 0.0
        self.goal_progress = 0.0
        self.in_contact_props = False
        self.log_path = Path(log_path)
        self.policy: PolicyName = policy
        self.mode: RunMode = mode
        self.task_name: TaskName = task
        self.steps_target = max(0, int(steps_target))
        self.steps_done = 0
        self.running = False
        self.message = ""
        self.last_reward = 0.0
        self.episode_return = 0.0
        self.episode_status: EpisodeUIStatus = "idle"
        self.upright = 0.0
        self.height = 0.0
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else Path("")
        self.mlp_policy: MlpPolicy | None = None
        self._hold_ctrl: np.ndarray | None = None
        self._initial_qpos: np.ndarray | None = None
        self._initial_qvel: np.ndarray | None = None
        self._commands: list[np.ndarray] = []
        self._times: list[float] = []
        self._qpos_rows: list[np.ndarray] = []
        self._qvel_rows: list[np.ndarray] = []
        self._replay_commands: np.ndarray | None = None
        self._replay_index = 0
        self.last_compare_metrics: DiscrepancyMetrics | None = None
        self.last_compare_report: dict[str, Any] | None = None
        self.seed = 0
        self.sim_speed = 1.0
        self.camera_preset: CameraPreset = "default"
        self.joint_group = "left_leg"
        self.joint_targets = np.zeros(ACTION_DIM, dtype=float)
        self.before_return = 0.0
        self.before_status = ""
        self.before_steps = 0
        self.after_return = 0.0
        self.after_status = ""
        self.after_steps = 0
        self.policy_compare = ""
        self.last_experiment_dir = ""
        self.last_experiment_summary = ""
        self.stand_assist: StandAssist | None = None
        self.loco: UnitreeLocomotion | None = None
        self.loco_error: str = ""
        # Устаревший атрибут для совместимости тестов; всегда None.
        self.goto_assist = None
        self.drag_mode = False
        self.props_frozen = False
        self._log_lines: list[str] = []
        self.last_log_path = ""
        self._clipboard_text = ""
        self.preview_camera: str = ONBOARD_FRONT
        self.preview_paused = False
        self._preview_renderer: mujoco.Renderer | None = None
        self.last_preview_rgb: np.ndarray | None = None

    def _ensure_task(self) -> None:
        if self.model is None or self.contract is None:
            self.stand_task = None
            return
        if self.task_name == "stand_balance":
            self.stand_task = StandBalance(self.model, contract=self.contract)
            if self.stand_assist is None and self.model is not None:
                self.stand_assist = StandAssist(self.model)
                if self.data is not None:
                    self.stand_assist.capture_pose(self.data)
        elif self.task_name == "avoid_obstacles":
            self.stand_task = AvoidObstacles(
                self.model,
                contract=self.contract,
                n_props=len(self.props_layout.props),
                goal_xy=self.goal_xy,
            )
            if self.data is not None:
                self.stand_task.on_reset(self.data)
        else:
            self.stand_task = None

    def _sync_metrics_from_data(self) -> None:
        if self.data is None or self.stand_task is None:
            self.upright = 0.0
            self.height = 0.0
            self.dist_to_goal = 0.0
            self.goal_progress = 0.0
            self.in_contact_props = False
            return
        self.upright = self.stand_task.upright(self.data)
        self.height = self.stand_task.height(self.data)
        if isinstance(self.stand_task, AvoidObstacles):
            self.dist_to_goal = self.stand_task.distance_xy(self.data)
            self.goal_progress = float(self.stand_task._last_progress)
            self.in_contact_props = self.stand_task.in_contact_with_props(self.data)
        else:
            self.dist_to_goal = 0.0
            self.goal_progress = 0.0
            self.in_contact_props = False

    def load(self, xml_path: Path | str | None = None) -> DemoStatus:
        """Загрузить (или перезагрузить) сцену G1 с текущим layout props."""
        path = Path(xml_path) if xml_path is not None else SCENE_XML
        self.scene_path = Path(path)
        self.model, self.data = load_scene_with_props(
            self.props_layout, base_scene=self.scene_path
        )
        self.contract = TaskContract(self.model)
        self.stand_assist = StandAssist(self.model)
        self.loco = None
        self.loco_error = ""
        if not onnxruntime_available():
            self.loco_error = (
                "Unitree ONNX недоступна: нет пакета onnxruntime "
                "(pip install onnxruntime / пересоберите exe с demo extras)."
            )
        else:
            try:
                self.loco = UnitreeLocomotion(self.model, goal_xy=self.goal_xy)
            except Exception as exc:  # pragma: no cover - env/asset issues
                self.loco = None
                self.loco_error = f"Unitree ONNX не загрузилась: {exc}"
        if self.loco is None and self.loco_error:
            self._push_log(self.loco_error)
        # Политика walk/goto/jump без loco → тихие zeros; сбросить на безопасный режим.
        if self.loco is None and self.policy in ("goto", "walk", "jump"):
            self.policy = "zeros"
        self.goto_assist = None
        self._ensure_task()
        self.props_dirty = False
        self.viewer_reload_requested = True
        self.reset()
        if self.stand_assist is not None and self.data is not None:
            self.stand_assist.capture_pose(self.data)
        if self.loco is not None and self.data is not None:
            self.loco.reset(self.data)
            self.loco.set_goal(*self.goal_xy)
        self.sync_goal_marker()
        self._preview_renderer = None
        cams = list_model_cameras(self.model)
        if self.preview_camera not in cams and cams:
            self.preview_camera = cams[0]
        n = len(self.props_layout.props)
        self._push_log(f"loaded {self.scene_path.name} (props={n} cams={cams})")
        self.message = f"loaded {self.scene_path.name} (props={n})"
        if self.loco_error:
            self.message = f"{self.message}. {self.loco_error}"
        return self.status()

    def _push_log(self, line: str) -> None:
        ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
        self._log_lines.append(f"[{ts}] {line}")
        if len(self._log_lines) > 200:
            self._log_lines = self._log_lines[-200:]

    def reset(self) -> DemoStatus:
        """Сброс состояния и буфера журнала (синоним полного перезапуска симуляции)."""
        return self.restart()

    def restart(self) -> DemoStatus:
        """Полный перезапуск симуляции без закрытия окна.

        Сбрасывает MuJoCo state к начальной позе, очищает буфер RunLog,
        таймер/шаги и метрики эпизода. Окно viewer/панели остаётся открытым.
        """
        if self.model is None or self.data is None or self.contract is None:
            self.message = "scene not loaded"
            return self.status()
        reset_episode(self.model, self.data)
        self._hold_ctrl = np.array(self.data.ctrl, dtype=float, copy=True)
        self.joint_targets = self._read_joint_qpos()
        if self.stand_assist is not None:
            self.stand_assist.q_des = np.array(self.joint_targets, dtype=float, copy=True)
        self._initial_qpos = np.array(self.data.qpos, dtype=float, copy=True)
        self._initial_qvel = np.array(self.data.qvel, dtype=float, copy=True)
        self._commands.clear()
        self._times.clear()
        self._qpos_rows.clear()
        self._qvel_rows.clear()
        self._replay_commands = None
        self._replay_index = 0
        self.last_compare_metrics = None
        self.last_compare_report = None
        self.steps_done = 0
        self.running = False
        self.last_reward = 0.0
        self.episode_return = 0.0
        self.episode_status = "idle"
        if isinstance(self.stand_task, AvoidObstacles):
            self.stand_task.set_n_props(len(self.props_layout.props))
            self.stand_task.refresh_prop_geoms()
            self.stand_task.set_goal(*self.goal_xy)
            self.stand_task.on_reset(self.data)
        if self.stand_assist is not None:
            self.stand_assist.capture_pose(self.data)
            if self.policy not in _LOCO_POLICIES:
                self.stand_assist.clear_xfrc(self.data)
        if self.loco is not None:
            self.loco.reset(self.data)
            self.loco.set_goal(*self.goal_xy)
            if self.policy in ("goto", "walk"):
                self.loco.set_mode("walk")
            elif self.policy == "jump":
                self.loco.set_mode("jump")
            elif self.policy == "stand":
                self.loco.set_mode("stand")
        self._sync_metrics_from_data()
        self.message = "restarted"
        self._push_log("restarted")
        return self.status()

    def set_policy(self, policy: PolicyName) -> DemoStatus:
        if policy not in (
            "zeros",
            "hold",
            "mlp",
            "manual",
            "stand",
            "goto",
            "walk",
            "jump",
        ):
            raise ValueError(f"unknown policy {policy!r}")
        if policy == "mlp" and self.mlp_policy is None:
            self.message = (
                "политика=mlp недоступна — сначала «Загрузить» чекпоинт "
                "(поле ckpt). Политика не переключена."
            )
            self._push_log(self.message)
            return self.status()
        if policy in ("goto", "walk", "jump") and self.loco is None:
            detail = self.loco_error or (
                "нет onnxruntime или файлов g1_demo/policies "
                "(velocity/jumpingjacks)."
            )
            self.message = (
                f"политика={policy} недоступна — {detail} "
                "Не переключаю на zeros молча: установите onnxruntime "
                "и политики, затем Перезагрузка сцены."
            )
            self._push_log(self.message)
            return self.status()
        if self.data is not None:
            if self.stand_assist is not None and policy != "stand":
                self.stand_assist.clear_xfrc(self.data)
        self.policy = policy
        if self.data is not None:
            self._hold_ctrl = np.array(self.data.ctrl, dtype=float, copy=True)
            if policy == "manual":
                # Цели — углы qpos, не torque в ctrl (актуаторы motor).
                self.joint_targets = self._read_joint_qpos()
                if self.stand_assist is None and self.model is not None:
                    self.stand_assist = StandAssist(self.model)
                if self.stand_assist is not None:
                    self.stand_assist.q_des = np.array(
                        self.joint_targets, dtype=float, copy=True
                    )
            if policy == "stand":
                if self.loco is not None:
                    self.loco.reset(self.data)
                    self.loco.set_mode("stand")
                elif self.stand_assist is not None:
                    self.stand_assist.capture_pose(self.data)
            if policy in ("goto", "walk") and self.loco is not None:
                self.loco.reset(self.data)
                self.loco.set_goal(*self.goal_xy)
                self.loco.set_mode("walk")
            if policy == "jump" and self.loco is not None:
                self.loco.reset(self.data)
                self.loco.set_mode("jump")
        # Локомоция / стойка: сразу Старт, иначе кнопка «не работает» (idle).
        auto_start = policy in ("stand", "goto", "walk", "jump", "mlp")
        if auto_start and not self.running:
            if self.episode_status in ("fallen", "success", "max_steps", "replay_done"):
                self.restart()
                if policy in ("goto", "walk") and self.loco is not None and self.data is not None:
                    self.loco.reset(self.data)
                    self.loco.set_goal(*self.goal_xy)
                    self.loco.set_mode("walk")
                elif policy == "jump" and self.loco is not None and self.data is not None:
                    self.loco.reset(self.data)
                    self.loco.set_mode("jump")
                elif policy == "stand" and self.data is not None:
                    if self.loco is not None:
                        self.loco.reset(self.data)
                        self.loco.set_mode("stand")
                    elif self.stand_assist is not None:
                        self.stand_assist.capture_pose(self.data)
                self.policy = policy
            self.start()
        if policy == "stand":
            kind = "Unitree velocity ONNX" if self.loco is not None else "PD+assist"
            self.message = (
                f"политика=stand ({kind}); "
                f"status={self.episode_status}; running={self.running}"
            )
        elif policy in ("goto", "walk"):
            self.message = (
                f"политика={policy} (Unitree walk ONNX); "
                f"status={self.episode_status}; running={self.running}"
            )
        elif policy == "jump":
            self.message = (
                "политика=jump (разминка / JumpingJacks ONNX — "
                "не вертикальный прыжок; отдельного leap для G1 29dof нет); "
                f"status={self.episode_status}; running={self.running}"
            )
        elif policy == "mlp":
            self.message = (
                f"политика=mlp; status={self.episode_status}; running={self.running}"
            )
        else:
            self.message = f"policy={policy}"
        self._push_log(self.message)
        return self.status()

    def set_seed(self, seed: int) -> DemoStatus:
        self.seed = int(seed)
        np.random.seed(self.seed)
        self.message = f"seed={self.seed}"
        return self.status()

    def set_sim_speed(self, speed: float) -> DemoStatus:
        allowed = (0.25, 0.5, 1.0, 2.0, 4.0)
        value = float(speed)
        # Ближайшее допустимое значение (UI может передать 0.5 / 4).
        if value not in allowed:
            value = min(allowed, key=lambda a: abs(a - value))
        self.sim_speed = value
        self.message = f"sim_speed={self.sim_speed}x"
        return self.status()

    def set_camera_preset(self, preset: CameraPreset) -> DemoStatus:
        if preset not in CAMERA_PRESETS:
            raise ValueError(f"unknown camera preset {preset!r}")
        self.camera_preset = preset
        self.message = f"camera={preset}"
        return self.status()

    def available_preview_cameras(self) -> list[str]:
        if self.model is None:
            return []
        names = list_model_cameras(self.model)
        return names + ["free"]

    def set_preview_camera(self, name: str) -> DemoStatus:
        """Выбор sim-камеры для превью (не USB)."""
        allowed = self.available_preview_cameras()
        if name not in allowed:
            self.message = f"нет камеры {name!r}; доступны: {', '.join(allowed) or '—'}"
            return self.status()
        self.preview_camera = name
        label = CAMERA_LABELS_RU.get(name, name)
        self.message = f"превью камеры: {label}"
        self._push_log(self.message)
        if not self.preview_paused:
            self.refresh_camera_preview()
        return self.status()

    def set_preview_paused(self, paused: bool) -> DemoStatus:
        self.preview_paused = bool(paused)
        self.message = "превью на паузе" if self.preview_paused else "превью обновляется"
        return self.status()

    def refresh_camera_preview(
        self,
        *,
        width: int = 320,
        height: int = 240,
    ) -> np.ndarray | None:
        """Снять кадр с текущей sim-камеры → ``last_preview_rgb``."""
        if self.model is None or self.data is None:
            return None
        mujoco.mj_forward(self.model, self.data)
        free_cam = None
        if self.preview_camera == "free":
            free_cam = mujoco.MjvCamera()
            mujoco.mjv_defaultCamera(free_cam)
            from g1_demo.camera import apply_camera_preset

            apply_camera_preset(free_cam, self.camera_preset)
        try:
            rgb, self._preview_renderer = render_sim_camera(
                self.model,
                self.data,
                self.preview_camera,
                width=width,
                height=height,
                free_cam=free_cam,
                renderer=self._preview_renderer,
            )
        except ValueError as exc:
            self.message = str(exc)
            return None
        self.last_preview_rgb = rgb
        return rgb

    def sensors_panel_text(self) -> str:
        """Текстовая панель сенсоров: IMU, лучи, суставы, frame_pos."""
        if self.model is None or self.data is None or self.contract is None:
            return "сенсоры: сцена не загружена"
        obs = self.contract.observe(self.data)
        lines = [
            "Источник: симуляция MuJoCo (не USB-вебкамера).",
            f"камера превью: {CAMERA_LABELS_RU.get(self.preview_camera, self.preview_camera)}"
            f"{' [пауза]' if self.preview_paused else ''}",
            "",
            "— IMU (primary) —",
            f"quat={np.array2string(obs.imu_quat, precision=3)}",
            f"gyro={np.array2string(obs.imu_gyro, precision=3)}",
            f"acc ={np.array2string(obs.imu_acc, precision=3)}",
            "",
            "— raycast / height samples —",
            f"rays={np.array2string(obs.height_samples, precision=3)}",
            "",
            "— суставы (первые 6 q / dq) —",
            f"q ={np.array2string(obs.joint_qpos[:6], precision=3)}",
            f"dq={np.array2string(obs.joint_qvel[:6], precision=3)}",
        ]
        # frame_pos / frame_vel если есть в модели
        for sname in ("frame_pos", "frame_vel", "secondary_imu_gyro"):
            sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, sname)
            if sid < 0:
                continue
            adr = int(self.model.sensor_adr[sid])
            dim = int(self.model.sensor_dim[sid])
            val = np.array(self.data.sensordata[adr : adr + dim], dtype=float)
            lines.append(f"{sname}={np.array2string(val, precision=3)}")
        lines.append("")
        lines.append(
            f"obs_dim={self.contract.observation_dim}  "
            f"nsensor={self.model.nsensor}  ncam={self.model.ncam}"
        )
        return "\n".join(lines)

    def set_joint_group(self, group: str) -> DemoStatus:
        if group not in JOINT_GROUPS:
            raise ValueError(f"unknown joint group {group!r}")
        self.joint_group = group
        start, end = JOINT_GROUPS[group]
        self.message = f"группа суставов={group} ({end - start} DOF)"
        return self.status()

    def joint_group_slots(self) -> tuple[tuple[str, ...], tuple[float, ...], int]:
        """Подписи и значения слайдеров текущей группы (pad до JOINT_SLIDER_SLOTS)."""
        start, end = JOINT_GROUPS[self.joint_group]
        count = end - start
        labels = list(JOINT_SLOT_LABELS_RU[start:end])
        values = [float(self.joint_targets[i]) for i in range(start, end)]
        while len(labels) < JOINT_SLIDER_SLOTS:
            labels.append("—")
            values.append(0.0)
        return tuple(labels[:JOINT_SLIDER_SLOTS]), tuple(values[:JOINT_SLIDER_SLOTS]), count

    def _read_joint_qpos(self) -> np.ndarray:
        """Текущие углы 29 актуаторов (не free-joint корня)."""
        if self.data is None or self.contract is None:
            return np.zeros(ACTION_DIM, dtype=float)
        return np.array(
            [float(self.data.qpos[s.qpos_adr]) for s in self.contract.slots],
            dtype=float,
        )

    def _sync_manual_q_des(self) -> None:
        if self.stand_assist is not None:
            self.stand_assist.q_des = np.array(self.joint_targets, dtype=float, copy=True)

    def set_joint_target(self, index: int, value: float) -> DemoStatus:
        if self.model is None:
            self.message = "scene not loaded"
            return self.status()
        idx = int(index)
        if idx < 0 or idx >= self.model.nu:
            raise ValueError(f"joint index {idx} out of range")
        self.joint_targets[idx] = float(value)
        if self.policy == "manual":
            self._sync_manual_q_des()
        self.message = f"joint[{idx}]={value:.3f}"
        return self.status()

    def set_joint_targets(self, values: np.ndarray | list[float]) -> DemoStatus:
        arr = np.asarray(values, dtype=float)
        if arr.shape != (ACTION_DIM,):
            raise ValueError(f"joint targets shape {arr.shape} != ({ACTION_DIM},)")
        self.joint_targets = arr.copy()
        if self.policy == "manual":
            self._sync_manual_q_des()
        self.message = "joint targets updated"
        return self.status()

    def apply_manual_targets(self) -> DemoStatus:
        """Переключить на manual joint PD и применить цели в цикле симуляции.

        Слайдеры пишут желаемые ``qpos``; актуаторы G1 — torque, поэтому
        цели идут через StandAssist PD, а не напрямую в ``data.ctrl``.
        Walk/goto больше не перетирают цели, пока пользователь не сменит политику.
        Idle/paused → auto Start, чтобы робот visibly двигался.
        """
        if self.model is None or self.data is None:
            self.message = "scene not loaded"
            return self.status()
        targets = np.array(self.joint_targets, dtype=float, copy=True)
        if self.episode_status in ("fallen", "success", "max_steps", "replay_done"):
            self.restart()
            self.joint_targets = targets
        if self.stand_assist is None:
            self.stand_assist = StandAssist(self.model)
        self.stand_assist.q_des = targets.copy()
        self.joint_targets = targets
        self.policy = "manual"
        # Сразу выставить qpos к целям (видимый pose), затем PD удерживает в цикле.
        assert self.contract is not None
        for s in self.contract.slots:
            self.data.qpos[s.qpos_adr] = float(targets[s.index])
            self.data.qvel[s.qvel_adr] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self.data.ctrl[:] = self.stand_assist.apply(self.data)
        self._hold_ctrl = np.array(self.data.ctrl, dtype=float, copy=True)
        if not self.running:
            self.start()
        self._sync_metrics_from_data()
        self.message = (
            f"manual PD цели применены (qpos+PD); политика=manual; "
            f"status={self.episode_status}; running={self.running}"
        )
        self._push_log(self.message)
        return self.status()

    def load_checkpoint(self, path: Path | str) -> DemoStatus:
        """Загрузить numpy MLP из ``g1_train`` чекпоинта и включить policy=mlp."""
        src = Path(path)
        if not src.is_file():
            self.message = f"чекпоинт не найден: {src}"
            self._push_log(self.message)
            return self.status()
        try:
            if src.suffix.lower() == ".pt":
                from g1_train.ppo_policy import G1PpoPolicy

                policy, _meta = G1PpoPolicy.load(src)
            else:
                policy, _meta = MlpPolicy.load(src)
        except Exception as exc:  # noqa: BLE001 — UI toast
            self.message = f"чекпоинт не загружен ({src.name}): {exc}"
            self._push_log(self.message)
            return self.status()
        self.mlp_policy = policy
        self.checkpoint_path = src
        self.policy = "mlp"
        if not self.running:
            if self.episode_status in ("fallen", "success", "max_steps", "replay_done"):
                self.restart()
                self.policy = "mlp"
            self.start()
        self.message = (
            f"checkpoint={src.name} policy=mlp; "
            f"status={self.episode_status}; running={self.running}"
        )
        self._push_log(self.message)
        return self.status()

    def set_task(self, task: TaskName) -> DemoStatus:
        if task not in ("none", "stand_balance", "avoid_obstacles"):
            raise ValueError(f"unknown task {task!r}")
        self.task_name = task
        self._ensure_task()
        if task == "stand_balance":
            # Сброс позы + попытка MLP, иначе демо-assist (иначе zeros → падение ~500 шагов).
            self.restart()
            loaded = False
            for candidate in (
                self.checkpoint_path,
                Path("stand_balance_policy.npz"),
            ):
                if candidate and Path(candidate).is_file():
                    try:
                        self.load_checkpoint(candidate)
                        loaded = True
                        break
                    except Exception as exc:  # noqa: BLE001 — UI toast
                        self._push_log(f"чекпоинт не загружен: {exc}")
            if not loaded:
                self.policy = "stand"
                if self.loco is not None and self.data is not None:
                    self.loco.reset(self.data)
                    self.loco.set_mode("stand")
                    self.message = (
                        "задача=стойка; политика=stand (Unitree velocity ONNX, cmd=0)."
                    )
                else:
                    if self.stand_assist is None and self.model is not None:
                        self.stand_assist = StandAssist(self.model)
                    if self.stand_assist is not None and self.data is not None:
                        self.stand_assist.capture_pose(self.data)
                    self.message = (
                        "задача=стойка; политика=stand (PD+assist). "
                        "ONNX locomotion недоступна — pip install onnxruntime."
                    )
            else:
                self.message = (
                    f"задача=стойка; политика=mlp ({Path(self.checkpoint_path).name})"
                )
            if not self.running:
                self.start()
            self.message = (
                f"{self.message}; status={self.episode_status}; running={self.running}"
            )
            self._sync_metrics_from_data()
            self._push_log(self.message)
            return self.status()

        if task == "avoid_obstacles":
            # Обход → всегда Unitree walk (goto), не zeros/mlp/sinusoid.
            if self.loco is None:
                # Не оставляем задачу=avoid + policy=zeros (падение без предупреждения).
                self.task_name = "none"
                self._ensure_task()
                detail = self.loco_error or (
                    "нет onnxruntime или g1_demo/policies/velocity."
                )
                self.message = (
                    f"задача=обход недоступна — {detail} "
                    "Политика не переключена на zeros: сначала поставьте "
                    "onnxruntime и политики Unitree."
                )
                self._push_log(self.message)
                self._sync_metrics_from_data()
                return self.status()
            added_default = False
            if not self.props_layout.props:
                # Дефолт layout: коробка на пути к цели + зелёный waypoint.
                pid = self.props_layout.next_id("box")
                self.props_layout.add(
                    Prop(
                        id=pid,
                        type="box",
                        pos=(1.0, 0.75, 0.25),
                        size=(0.2, 0.2, 0.25),
                    )
                )
                self.selected_prop_id = pid
                self.apply_props()
                added_default = True
                if self.loco is None:
                    self.task_name = "none"
                    self._ensure_task()
                    detail = self.loco_error or "Unitree ONNX недоступна после reload"
                    self.message = f"задача=обход недоступна — {detail}"
                    self._push_log(self.message)
                    return self.status()
                # apply_props → load сбрасывает task; вернуть обход.
                self.task_name = "avoid_obstacles"
                self._ensure_task()
            if self.data is not None and self.loco is not None:
                self.loco.reset(self.data)
                self.loco.set_goal(*self.goal_xy)
                self.loco.set_mode("walk")
            if self.stand_assist is not None and self.data is not None:
                self.stand_assist.clear_xfrc(self.data)
            self.policy = "goto"
            self.sync_goal_marker()
            if self.episode_status in ("fallen", "success", "max_steps", "replay_done"):
                self.restart()
                if self.data is not None and self.loco is not None:
                    self.loco.reset(self.data)
                    self.loco.set_goal(*self.goal_xy)
                    self.loco.set_mode("walk")
                self.policy = "goto"
                self.sync_goal_marker()
            # Кнопка «обход» должна сразу запускать sim (не оставаться idle).
            if not self.running:
                self.start()
            self._sync_metrics_from_data()
            props_note = (
                f"props=дефолт box×1"
                if added_default
                else f"props={len(self.props_layout.props)}"
            )
            self.message = (
                f"задача=обход; политика=goto (Unitree walk + объезд props); "
                f"цель=({self.goal_xy[0]:.2f},{self.goal_xy[1]:.2f}); "
                f"{props_note}; status={self.episode_status}; "
                f"running={self.running}."
            )
            self._push_log(self.message)
            return self.status()

        if self.policy in ("goto", "walk", "jump") and task == "none":
            self.policy = "zeros"
        self._sync_metrics_from_data()
        self.message = f"task={task}"
        self._push_log(self.message)
        return self.status()

    def sync_goal_marker(self) -> None:
        """Поставить видимый waypoint (mocap goal_marker) в goal_xy."""
        if self.model is None or self.data is None:
            return
        mid = goal_mocap_id(self.model)
        if mid is None:
            return
        self.data.mocap_pos[mid, 0] = self.goal_xy[0]
        self.data.mocap_pos[mid, 1] = self.goal_xy[1]
        self.data.mocap_pos[mid, 2] = 0.02
        mujoco.mj_forward(self.model, self.data)

    def set_goal(self, x: float, y: float) -> DemoStatus:
        self.goal_xy = (float(x), float(y))
        if isinstance(self.stand_task, AvoidObstacles):
            self.stand_task.set_goal(*self.goal_xy)
            if self.data is not None:
                self.stand_task.on_reset(self.data)
        if self.loco is not None:
            self.loco.set_goal(*self.goal_xy)
        self.sync_goal_marker()
        self._sync_metrics_from_data()
        self.message = f"цель=({self.goal_xy[0]:.2f}, {self.goal_xy[1]:.2f})"
        return self.status()

    def _obstacle_disks(self) -> list[ObstacleDisk]:
        """Live XY props (mocap если есть) → диски для локального планировщика."""
        props = self.props_layout.props
        if not props:
            return []
        positions: list[tuple[float, float]] = []
        for prop in props:
            x, y = float(prop.pos[0]), float(prop.pos[1])
            if self.model is not None and self.data is not None:
                mid = prop_mocap_id(self.model, prop.id)
                if mid is not None:
                    x = float(self.data.mocap_pos[mid, 0])
                    y = float(self.data.mocap_pos[mid, 1])
            positions.append((x, y))
        return obstacles_from_props(props, positions_xy=positions)

    def add_prop(self, prop_type: PropType = "box") -> DemoStatus:
        prop_id = self.props_layout.next_id(prop_type)
        prop = default_prop(prop_type, prop_id)
        self.props_layout.add(prop)
        self.selected_prop_id = prop.id
        self.props_dirty = True
        self.message = f"добавлен {prop.type} id={prop.id} (нужно «Применить к физике»)"
        return self.status()

    def remove_selected_prop(self) -> DemoStatus:
        if not self.selected_prop_id:
            self.message = "объект не выбран"
            return self.status()
        removed = self.props_layout.remove(self.selected_prop_id)
        if removed:
            self.props_dirty = True
            self.message = f"удалён {self.selected_prop_id}"
            self.selected_prop_id = (
                self.props_layout.props[-1].id if self.props_layout.props else ""
            )
        else:
            self.message = "объект не найден"
        return self.status()

    def select_prop(self, prop_id: str) -> DemoStatus:
        prop = self.props_layout.get(prop_id)
        if prop is None:
            self.message = f"нет объекта {prop_id}"
            return self.status()
        self.selected_prop_id = prop.id
        self.message = f"выбран {prop.id} ({prop.type})"
        return self.status()

    def _write_prop_mocap(self, prop: Prop) -> bool:
        """Записать позу props в ``mocap_pos`` без пересборки MJCF."""
        if self.model is None or self.data is None:
            return False
        mid = prop_mocap_id(self.model, prop.id)
        if mid is None:
            return False
        self.data.mocap_pos[mid] = prop.pos
        self.data.mocap_quat[mid] = yaw_quat_wxyz(prop.yaw_deg)
        mujoco.mj_forward(self.model, self.data)
        return True

    def sync_props_from_mocap(self) -> bool:
        """Считать позы mocap (в т.ч. после drag в native viewer) в layout."""
        if self.model is None or self.data is None:
            return False
        changed = False
        for i, prop in enumerate(list(self.props_layout.props)):
            mid = prop_mocap_id(self.model, prop.id)
            if mid is None:
                continue
            pos = (
                float(self.data.mocap_pos[mid, 0]),
                float(self.data.mocap_pos[mid, 1]),
                float(self.data.mocap_pos[mid, 2]),
            )
            yaw = yaw_deg_from_quat_wxyz(self.data.mocap_quat[mid])
            if (
                abs(pos[0] - prop.pos[0]) > 1e-6
                or abs(pos[1] - prop.pos[1]) > 1e-6
                or abs(pos[2] - prop.pos[2]) > 1e-6
                or abs(yaw - prop.yaw_deg) > 1e-3
            ):
                self.props_layout.props[i] = Prop(
                    id=prop.id,
                    type=prop.type,
                    pos=pos,
                    size=prop.size,
                    yaw_deg=yaw,
                    rgba=prop.rgba,
                )
                changed = True
        return changed

    def update_selected_prop(
        self,
        *,
        x: float | None = None,
        y: float | None = None,
        z: float | None = None,
        sx: float | None = None,
        sy: float | None = None,
        sz: float | None = None,
        yaw_deg: float | None = None,
    ) -> DemoStatus:
        prop = self.props_layout.get(self.selected_prop_id)
        if prop is None:
            self.message = "объект не выбран"
            return self.status()
        pos = list(prop.pos)
        size = list(prop.size)
        if x is not None:
            pos[0] = float(x)
        if y is not None:
            pos[1] = float(y)
        if z is not None:
            pos[2] = float(z)
        size_changed = False
        if sx is not None:
            size[0] = float(sx)
            size_changed = True
        if sy is not None:
            size[1] = float(sy)
            size_changed = True
        if sz is not None:
            size[2] = float(sz)
            size_changed = True
        yaw = prop.yaw_deg if yaw_deg is None else float(yaw_deg)
        updated = Prop(
            id=prop.id,
            type=prop.type,
            pos=(pos[0], pos[1], pos[2]),
            size=(size[0], size[1], size[2]),
            yaw_deg=yaw,
            rgba=prop.rgba,
        )
        for i, p in enumerate(self.props_layout.props):
            if p.id == prop.id:
                self.props_layout.props[i] = updated
                break
        if size_changed:
            self.props_dirty = True
            self.message = f"изменён размер {updated.id} — «Применить к физике»"
            return self.status()
        if self._write_prop_mocap(updated):
            self.message = (
                f"сдвинут {updated.id} live "
                f"({updated.pos[0]:.2f},{updated.pos[1]:.2f},{updated.pos[2]:.2f})"
            )
            return self.status()
        self.props_dirty = True
        self.message = f"изменён {updated.id} (нужно «Применить к физике»)"
        return self.status()

    def nudge_prop(
        self,
        dx: float = 0.0,
        dy: float = 0.0,
        dz: float = 0.0,
        *,
        apply: bool = False,
    ) -> DemoStatus:
        """Сдвиг выбранного props (кнопки/drag). Live mocap; ``apply`` — reload при dirty."""
        prop = self.props_layout.get(self.selected_prop_id)
        if prop is None:
            self.message = "объект не выбран — сначала Выбрать / добавить"
            return self.status()
        st = self.update_selected_prop(
            x=prop.pos[0] + float(dx),
            y=prop.pos[1] + float(dy),
            z=prop.pos[2] + float(dz),
        )
        if apply and self.props_dirty:
            return self.apply_props()
        return st

    def set_drag_mode(self, enabled: bool) -> DemoStatus:
        self.drag_mode = bool(enabled)
        self.props_frozen = self.drag_mode
        if self.drag_mode:
            self.pause()
            self.message = (
                "сдвиг ВКЛ: в native — двойной клик по объекту, Ctrl+ПКМ тянуть; "
                "в панели — стрелки / drag по кадру embedded. Поза пишется в mocap сразу."
            )
        else:
            self.sync_props_from_mocap()
            self.message = "режим сдвига выключен"
        self._push_log(self.message)
        return self.status()

    def place_prop_xy(self, x: float, y: float, *, apply: bool = False) -> DemoStatus:
        """Поставить выбранный объект в (x,y), z без изменения (клик/drag по полу)."""
        prop = self.props_layout.get(self.selected_prop_id)
        if prop is None:
            self.message = "объект не выбран"
            return self.status()
        st = self.update_selected_prop(x=float(x), y=float(y), z=prop.pos[2])
        if apply and self.props_dirty:
            return self.apply_props()
        return st

    def apply_props(self) -> DemoStatus:
        """Пересобрать MjModel с props (добавление/удаление/размер). Viewer relaunch."""
        st = self.load(self.scene_path)
        self.message = (
            f"физика обновлена, props={len(self.props_layout.props)} (mocap); "
            "viewer перезапускается. Дальше позу можно двигать live без reload."
        )
        return st

    def save_props(self, path: Path | str | None = None) -> DemoStatus:
        out = Path(path) if path is not None else self.props_path
        saved = save_layout(out, self.props_layout)
        self.props_path = saved
        self.message = f"layout сохранён {saved}"
        return self.status()

    def load_props(self, path: Path | str | None = None) -> DemoStatus:
        src = Path(path) if path is not None else self.props_path
        self.props_layout = load_layout(src)
        self.props_path = src
        self.selected_prop_id = (
            self.props_layout.props[0].id if self.props_layout.props else ""
        )
        self.props_dirty = True
        self.message = f"layout загружен {src.name} (n={len(self.props_layout.props)})"
        return self.apply_props()

    def set_mode(self, mode: RunMode, steps_target: int | None = None) -> DemoStatus:
        if mode not in ("continuous", "steps"):
            raise ValueError(f"unknown mode {mode!r}")
        self.mode = mode
        if steps_target is not None:
            self.steps_target = max(0, int(steps_target))
        self.message = f"mode={mode} steps_target={self.steps_target}"
        return self.status()

    def start(self) -> DemoStatus:
        if self.model is None or self.data is None:
            self.message = "scene not loaded"
            return self.status()
        if self.mode == "steps" and self.steps_done >= self.steps_target:
            self.message = "steps target already reached; restart first"
            return self.status()
        if self.episode_status in ("fallen", "success"):
            self.message = f"{self.episode_status}; restart first"
            return self.status()
        # Обход / walk / jump без loco → zeros и мгновенное падение; блокируем старт.
        if self.task_name == "avoid_obstacles" and self.policy == "zeros":
            self.message = (
                "Старт отклонён: задача=обход при политике=zeros. "
                "Снова нажмите «обход» / «ходьба» (нужен Unitree ONNX)."
            )
            self._push_log(self.message)
            return self.status()
        if self.policy in ("goto", "walk", "jump") and self.loco is None:
            detail = self.loco_error or "Unitree ONNX недоступна"
            self.message = (
                f"Старт отклонён: политика={self.policy}, но {detail}. "
                "Не запускаю тихие zeros."
            )
            self._push_log(self.message)
            return self.status()
        if isinstance(self.stand_task, AvoidObstacles) and self.data is not None:
            self.stand_task.on_reset(self.data)
        self.running = True
        self.episode_status = "running"
        label = self.policy
        if self.policy in ("goto", "walk") and self.loco is not None:
            label = f"{self.policy}/Unitree-walk"
        self.message = f"running · политика={label}"
        return self.status()

    def pause(self) -> DemoStatus:
        self.running = False
        if self.episode_status == "running":
            self.episode_status = "paused"
        self.message = "paused"
        return self.status()

    def toggle_run(self) -> DemoStatus:
        return self.pause() if self.running else self.start()

    def _action_ctrl(self) -> np.ndarray:
        assert self.model is not None and self.contract is not None
        if self._replay_commands is not None:
            if self._replay_index >= len(self._replay_commands):
                return np.zeros(self.model.nu, dtype=float)
            return np.asarray(self._replay_commands[self._replay_index], dtype=float)
        if self.policy == "mlp":
            if self.mlp_policy is None or self.data is None:
                raise RuntimeError("mlp policy not loaded")
            obs = self.contract.observe(self.data).as_vector()
            action, _, _ = self.mlp_policy.act(obs, deterministic=True)
            return np.asarray(action, dtype=float)
        if self.policy == "hold":
            assert self._hold_ctrl is not None
            return np.asarray(self._hold_ctrl, dtype=float)
        if self.policy == "manual":
            # joint_targets = желаемые углы → torque PD (не open-loop ctrl=angle).
            if self.stand_assist is not None and self.data is not None:
                self.stand_assist.q_des = np.asarray(self.joint_targets, dtype=float)
                return self.stand_assist.apply(self.data)
            return np.asarray(self.joint_targets, dtype=float)
        if self.policy in _LOCO_POLICIES:
            if self.loco is not None and self.data is not None:
                if self.policy == "stand":
                    self.loco.set_mode("stand")
                elif self.policy == "jump":
                    self.loco.set_mode("jump")
                else:
                    self.loco.set_mode("walk")
                    # Обход / walk: cmd velocity вокруг live props, не прямой goto в куб.
                    self.loco.set_obstacles(self._obstacle_disks())
                return self.loco.apply(self.data)
            if self.policy == "stand" and self.stand_assist is not None and self.data is not None:
                return self.stand_assist.apply(self.data)
            # walk/goto/jump без loco — не маскируем нулями без статуса.
            if self.policy != "stand":
                self.running = False
                if self.episode_status == "running":
                    self.episode_status = "paused"
                self.message = (
                    f"политика={self.policy} без Unitree ONNX — остановлено "
                    f"(не zeros). {self.loco_error or ''}".strip()
                )
            return np.zeros(self.model.nu, dtype=float)
        if self.data is not None:
            if self.stand_assist is not None:
                self.stand_assist.clear_xfrc(self.data)
        return np.zeros(self.model.nu, dtype=float)

    def tick(self) -> bool:
        """Один шаг физики, если сессия running. Возвращает True, если шаг сделан."""
        if not self.running or self.model is None or self.data is None:
            return False
        if self.props_frozen:
            return False
        if self.mode == "steps" and self.steps_done >= self.steps_target:
            self.running = False
            self.episode_status = "max_steps"
            self.message = "steps target reached"
            return False
        if self._replay_commands is not None and self._replay_index >= len(
            self._replay_commands
        ):
            self.running = False
            self.episode_status = "replay_done"
            self.message = "replay finished"
            return False

        ctrl = self._action_ctrl()
        self.data.ctrl[:] = ctrl
        step(self.model, self.data, n=1)
        self._commands.append(np.array(ctrl, dtype=float, copy=True))
        self._times.append(float(self.data.time))
        self._qpos_rows.append(np.array(self.data.qpos, dtype=float, copy=True))
        self._qvel_rows.append(np.array(self.data.qvel, dtype=float, copy=True))
        self.steps_done += 1
        if self._replay_commands is not None:
            self._replay_index += 1

        if self.stand_task is not None:
            self.last_reward = float(self.stand_task.reward(self.data))
            self.episode_return += self.last_reward
            self._sync_metrics_from_data()
            if isinstance(self.stand_task, AvoidObstacles) and self.stand_task.succeeded(
                self.data
            ):
                self.running = False
                self.episode_status = "success"
                self.message = (
                    f"цель достигнута d={self.dist_to_goal:.3f} "
                    f"return={self.episode_return:.4f}"
                )
                return True
            if self.stand_task.fallen(self.data):
                self.running = False
                self.episode_status = "fallen"
                self.message = "ПАДЕНИЕ — нажмите Перезапуск"
                self._push_log(self.message)
                return True

        if self.mode == "steps" and self.steps_done >= self.steps_target:
            self.running = False
            self.episode_status = "max_steps"
            self.message = "steps target reached"
        return True

    def step_once(self) -> DemoStatus:
        """Один шаг вне зависимости от continuous/steps (пауза после)."""
        if self.model is None or self.data is None:
            self.message = "scene not loaded"
            return self.status()
        was_running = self.running
        prev_mode = self.mode
        prev_status = self.episode_status
        self.running = True
        self.mode = "continuous"
        self.tick()
        self.mode = prev_mode
        self.running = was_running
        if self.episode_status not in ("fallen", "max_steps", "replay_done", "success"):
            if was_running:
                self.episode_status = "running"
            elif prev_status == "running":
                self.episode_status = "paused"
            elif self.episode_status == "idle" and self.steps_done > 0:
                self.episode_status = "paused"
        if not was_running and self.episode_status not in ("fallen", "max_steps", "success"):
            self.message = "stepped once"
        return self.status()

    def build_runlog(self) -> RunLog:
        if self.model is None or self._initial_qpos is None or self._initial_qvel is None:
            raise RuntimeError("scene not loaded")
        if not self._commands:
            cmds = np.zeros((0, self.model.nu), dtype=float)
            times = np.zeros((0,), dtype=float)
            qpos = np.zeros((0, self.model.nq), dtype=float)
            qvel = np.zeros((0, self.model.nv), dtype=float)
        else:
            cmds = np.stack(self._commands, axis=0)
            times = np.asarray(self._times, dtype=float)
            qpos = np.stack(self._qpos_rows, axis=0)
            qvel = np.stack(self._qvel_rows, axis=0)
        return RunLog(
            nq=int(self.model.nq),
            nv=int(self.model.nv),
            nu=int(self.model.nu),
            timestep=float(self.model.opt.timestep),
            initial_qpos=self._initial_qpos,
            initial_qvel=self._initial_qvel,
            commands=cmds,
            times=times,
            qpos=qpos,
            qvel=qvel,
        )

    def save_runlog(self, path: Path | str | None = None) -> Path:
        out = Path(path) if path is not None else self.log_path
        run = self.build_runlog()
        saved = save_run(out, run)
        self.log_path = saved
        self.message = f"saved {saved} ({run.n_steps} steps)"
        return saved

    def replay_file(self, path: Path | str | None = None, *, apply_now: bool = False) -> DemoStatus:
        """Загрузить NPZ и подготовить replay команд.

        Если ``apply_now``, сразу прогнать ``replay_run`` и выставить состояние
        в конец траектории (быстрый check). Иначе — пошаговый replay через ``tick``.
        """
        if self.model is None or self.data is None:
            self.message = "scene not loaded"
            return self.status()
        src = Path(path) if path is not None else self.log_path
        if not src.is_file():
            self.message = f"RunLog не найден: {src}"
            self._push_log(self.message)
            return self.status()
        try:
            run = load_run(src)
        except Exception as exc:  # noqa: BLE001 — UI toast
            self.message = f"replay не загружен ({src.name}): {exc}"
            self._push_log(self.message)
            return self.status()
        self.log_path = src
        if apply_now:
            replayed, metrics, report = compare_run_to_model(
                self.model,
                run,
                log_path=str(src),
                scene_path=str(self.scene_path),
            )
            self.last_compare_metrics = metrics
            self.last_compare_report = report
            self.data.qpos[:] = replayed.qpos[-1] if replayed.n_steps else run.initial_qpos
            self.data.qvel[:] = replayed.qvel[-1] if replayed.n_steps else run.initial_qvel
            mujoco.mj_forward(self.model, self.data)
            self._initial_qpos = np.array(run.initial_qpos, dtype=float, copy=True)
            self._initial_qvel = np.array(run.initial_qvel, dtype=float, copy=True)
            self._commands = [np.array(c, dtype=float, copy=True) for c in run.commands]
            self._times = [float(t) for t in run.times]
            self._qpos_rows = [np.array(q, dtype=float, copy=True) for q in run.qpos]
            self._qvel_rows = [np.array(v, dtype=float, copy=True) for v in run.qvel]
            self.steps_done = run.n_steps
            self._replay_commands = None
            self._replay_index = 0
            self.running = False
            self.last_reward = 0.0
            self.episode_return = 0.0
            self.episode_status = "replay_done"
            self._sync_metrics_from_data()
            close = report["trajectories_close"]
            self.message = (
                f"replay --check {src.name}: close={close} {metrics.summary_line()}"
            )
            return self.status()

        reset_episode(self.model, self.data)
        self.data.qpos[:] = run.initial_qpos
        self.data.qvel[:] = run.initial_qvel
        mujoco.mj_forward(self.model, self.data)
        self._hold_ctrl = np.array(self.data.ctrl, dtype=float, copy=True)
        self._initial_qpos = np.array(run.initial_qpos, dtype=float, copy=True)
        self._initial_qvel = np.array(run.initial_qvel, dtype=float, copy=True)
        self._commands.clear()
        self._times.clear()
        self._qpos_rows.clear()
        self._qvel_rows.clear()
        self._replay_commands = np.asarray(run.commands, dtype=float)
        self._replay_index = 0
        self.steps_done = 0
        self.running = False
        self.mode = "continuous"
        self.last_reward = 0.0
        self.episode_return = 0.0
        self.episode_status = "idle"
        self._sync_metrics_from_data()
        self.message = f"replay armed {src.name} ({run.n_steps} steps); press Start"
        return self.status()

    def compare_replay(self, path: Path | str | None = None) -> DemoStatus:
        """Сравнить NPZ с replay модели и показать summary метрик в ``message``."""
        if self.model is None or self.data is None:
            self.message = "scene not loaded"
            return self.status()
        src = Path(path) if path is not None else self.log_path
        if not src.is_file():
            self.message = f"RunLog не найден: {src}"
            self._push_log(self.message)
            return self.status()
        try:
            run = load_run(src)
        except Exception as exc:  # noqa: BLE001 — UI toast
            self.message = f"compare не загружен ({src.name}): {exc}"
            self._push_log(self.message)
            return self.status()
        self.log_path = src
        replayed, metrics, report = compare_run_to_model(
            self.model,
            run,
            log_path=str(src),
            scene_path=str(self.scene_path),
        )
        self.last_compare_metrics = metrics
        self.last_compare_report = report
        self.data.qpos[:] = replayed.qpos[-1] if replayed.n_steps else run.initial_qpos
        self.data.qvel[:] = replayed.qvel[-1] if replayed.n_steps else run.initial_qvel
        mujoco.mj_forward(self.model, self.data)
        self._initial_qpos = np.array(run.initial_qpos, dtype=float, copy=True)
        self._initial_qvel = np.array(run.initial_qvel, dtype=float, copy=True)
        self._commands = [np.array(c, dtype=float, copy=True) for c in run.commands]
        self._times = [float(t) for t in run.times]
        self._qpos_rows = [np.array(q, dtype=float, copy=True) for q in run.qpos]
        self._qvel_rows = [np.array(v, dtype=float, copy=True) for v in run.qvel]
        self.steps_done = run.n_steps
        self._replay_commands = None
        self._replay_index = 0
        self.running = False
        self.last_reward = 0.0
        self.episode_return = 0.0
        self.episode_status = "replay_done"
        self._sync_metrics_from_data()
        # Короткий summary в status; полный текст — в last_compare_report.
        self.message = (
            f"compare {src.name}: close={report['trajectories_close']} "
            f"{metrics.summary_line()}"
        )
        return self.status()

    def compare_summary_text(self) -> str:
        """Полный текстовый отчёт последнего compare (или пустая строка)."""
        if self.last_compare_report is None:
            return ""
        return format_text_report(self.last_compare_report)

    def log_text(self) -> str:
        st = self.status()
        header = [
            "=== g1_demo лог ===",
            f"scene={st.scene_path}",
            f"task={st.task} policy={st.policy} status={st.episode_status}",
            f"steps={st.steps_done} return={st.episode_return:.4f}",
            f"props={st.props_summary}",
            f"experiment_dir={st.experiment_dir or '—'}",
            f"message={st.message}",
            "--- история ---",
        ]
        body = self._log_lines[-80:] if self._log_lines else ["(пусто)"]
        if st.experiment_summary:
            body = body + ["--- эксперимент ---", st.experiment_summary]
        if st.avoid_summary:
            body = body + ["--- обход ---", st.avoid_summary]
        return "\n".join(header + body)

    def save_log(self, path: Path | str | None = None) -> DemoStatus:
        out = Path(path) if path is not None else Path("demo_ui_log.txt")
        out.parent.mkdir(parents=True, exist_ok=True)
        text = self.log_text()
        out.write_text(text + "\n", encoding="utf-8")
        self.last_log_path = str(out)
        self._clipboard_text = text
        self.message = f"лог сохранён → {out}"
        self._push_log(self.message)
        return self.status()

    def copy_log(self) -> DemoStatus:
        """Скопировать лог в буфер обмена (best-effort) и в ``_clipboard_text``."""
        text = self.log_text()
        self._clipboard_text = text
        ok = _copy_to_clipboard(text)
        self.message = (
            "лог скопирован в буфер обмена"
            if ok
            else "лог подготовлен (буфер недоступен — см. «Сохранить лог»)"
        )
        self._push_log(self.message)
        return self.status()

    def contract_summary_text(self) -> str:
        if self.model is None or self.contract is None:
            return "контракт: сцена не загружена"
        hz = 1.0 / float(self.model.opt.timestep)
        return (
            f"obs_dim={self.contract.observation_dim}  "
            f"action_dim={self.contract.action_dim}\n"
            f"control_hz={hz:.3f}  dt={float(self.model.opt.timestep):.6f}\n"
            f"joints=0..{self.contract.action_dim - 1} (g1_29dof)"
        )

    def obs_preview_text(self) -> str:
        if self.data is None or self.contract is None:
            return "obs: —"
        obs = self.contract.observe(self.data)
        vec = obs.as_vector()
        head = " ".join(f"{x:.2f}" for x in vec[:8])
        return (
            f"obs[{len(vec)}]: [{head} …]\n"
            f"imu_quat={np.array2string(obs.imu_quat, precision=2)}\n"
            f"gyro={np.array2string(obs.imu_gyro, precision=2)} "
            f"acc={np.array2string(obs.imu_acc, precision=2)}\n"
            f"rays={np.array2string(obs.height_samples, precision=2)}"
        )

    def train_avoid_checkpoint(
        self,
        *,
        out: Path | str = Path("avoid_obstacles_policy.npz"),
        steps: int = 400,
        max_episode_steps: int = 80,
        seed: int | None = None,
    ) -> DemoStatus:
        """Короткое CPU-обучение обхода → чекпоинт → policy=mlp."""
        from g1_train import TrainConfig, train_avoid_obstacles

        result = train_avoid_obstacles(
            TrainConfig(
                total_env_steps=int(steps),
                max_episode_steps=int(max_episode_steps),
                hidden=64,
                seed=int(self.seed if seed is None else seed),
                log_every=0,
            ),
            checkpoint_path=out,
            goal_xy=self.goal_xy,
        )
        self.load_checkpoint(result.checkpoint)
        self.set_task("avoid_obstacles")
        self.message = (
            f"обучен обход → {result.checkpoint.name} "
            f"episodes={result.episodes} mean_return={result.mean_return:.3f}"
        )
        self._push_log(self.message)
        return self.status()

    def record_episode_video(
        self,
        path: Path | str | None = None,
        *,
        max_steps: int = 200,
        every: int = 4,
        width: int = 320,
        height: int = 240,
    ) -> DemoStatus:
        """Прогнать эпизод и сохранить короткий GIF/MP4."""
        if self.model is None or self.data is None:
            self.message = "scene not loaded"
            return self.status()
        out = Path(path) if path is not None else Path("episode.gif")
        self.restart()
        self.sync_goal_marker()
        self.start()
        frames: list[np.ndarray] = []
        renderer = None
        look = (float(self.goal_xy[0]) * 0.4, 0.0, 0.7)
        steps = 0
        while steps < max_steps and self.running:
            if not self.tick():
                break
            steps += 1
            if steps % max(1, every) != 0 and self.running:
                continue
            rgb, renderer = render_frame(
                self.model,
                self.data,
                width=width,
                height=height,
                lookat=look,
                renderer=renderer,
            )
            frames.append(rgb)
        if not frames:
            # хотя бы один кадр в конце
            rgb, _ = render_frame(
                self.model, self.data, width=width, height=height, lookat=look
            )
            frames.append(rgb)
        saved = write_episode_video(out, frames, fps=8.0)
        self.message = (
            f"видео → {saved} frames={len(frames)} status={self.episode_status}"
        )
        self._push_log(self.message)
        return self.status()

    def capture_before_eval(self, max_steps: int | None = None) -> DemoStatus:
        """Базовый прогон (обычно zeros/hold) до загрузки политики."""
        if self.policy == "mlp":
            self.set_policy("zeros")
        st = self.run_eval(max_steps=max_steps)
        self.before_return = float(st.episode_return)
        self.before_status = str(st.episode_status)
        self.before_steps = int(st.steps_done)
        self.policy_compare = (
            f"до: return={self.before_return:.4f} status={self.before_status} "
            f"steps={self.before_steps}"
        )
        self.message = f"before captured: {self.policy_compare}"
        return self.status()

    def run_after_policy_eval(self, max_steps: int | None = None) -> DemoStatus:
        """Прогон с текущей политикой (mlp) и сравнение с «до»."""
        if self.mlp_policy is not None and self.policy != "mlp":
            self.set_policy("mlp")
        st = self.run_eval(max_steps=max_steps)
        self.after_return = float(st.episode_return)
        self.after_status = str(st.episode_status)
        self.after_steps = int(st.steps_done)
        delta = self.after_return - self.before_return
        self.policy_compare = (
            f"до: return={self.before_return:.4f} ({self.before_status}, "
            f"{self.before_steps} шаг.) | "
            f"после: return={self.after_return:.4f} ({self.after_status}, "
            f"{self.after_steps} шаг.) | Δreturn={delta:+.4f}"
        )
        self.message = self.policy_compare
        return self.status()

    def run_experiment(
        self,
        *,
        out_dir: Path | str = Path("experiment_out"),
        seed: int | None = None,
        steps: int | None = None,
        checkpoint: Path | str | None = None,
    ) -> DemoStatus:
        """Воспроизводимый эксперимент → артефакты в ``out_dir``."""
        from g1_demo.experiment import run_experiment

        task = "avoid_obstacles" if self.task_name == "none" else self.task_name
        result = run_experiment(
            out_dir=out_dir,
            seed=self.seed if seed is None else int(seed),
            steps=self.steps_target if steps is None else int(steps),
            task=task,
            checkpoint=checkpoint
            if checkpoint is not None
            else (self.checkpoint_path if self.checkpoint_path else None),
            scene=self.scene_path if self.model is not None else None,
            goal_xy=self.goal_xy,
            with_default_box=(task == "avoid_obstacles" and not self.props_layout.props),
            record_video=True,
            ctrl=self,
        )
        self.message = (
            f"эксперимент → {result.out_dir} "
            f"status={result.status.episode_status} "
            f"return={result.status.episode_return:.4f}"
        )
        return self.status()

    def status(self) -> DemoStatus:
        loaded = self.model is not None and self.data is not None
        hz = 0.0
        obs_dim = 0
        act_dim = 0
        if self.model is not None:
            hz = 1.0 / float(self.model.opt.timestep)
        if self.contract is not None:
            obs_dim = int(self.contract.observation_dim)
            act_dim = int(self.contract.action_dim)
        prop = self.props_layout.get(self.selected_prop_id)
        prop_x = prop_y = prop_z = prop_yaw = 0.0
        prop_sx = prop_sy = prop_sz = 0.25
        if prop is not None:
            prop_x, prop_y, prop_z = (
                float(prop.pos[0]),
                float(prop.pos[1]),
                float(prop.pos[2]),
            )
            prop_sx, prop_sy, prop_sz = (
                float(prop.size[0]),
                float(prop.size[1]),
                float(prop.size[2]),
            )
            prop_yaw = float(prop.yaw_deg)
        j_labels, j_values, j_count = self.joint_group_slots()
        return DemoStatus(
            loaded=loaded,
            running=self.running,
            nq=int(self.model.nq) if self.model is not None else 0,
            nv=int(self.model.nv) if self.model is not None else 0,
            nu=int(self.model.nu) if self.model is not None else 0,
            time=float(self.data.time) if self.data is not None else 0.0,
            policy=self.policy,
            mode=self.mode,
            task=self.task_name,
            steps_target=self.steps_target,
            steps_done=self.steps_done,
            last_reward=float(self.last_reward),
            episode_return=float(self.episode_return),
            episode_status=self.episode_status,
            upright=float(self.upright),
            height=float(self.height),
            log_path=str(self.log_path),
            scene_path=str(self.scene_path),
            checkpoint_path=str(self.checkpoint_path) if self.checkpoint_path else "",
            message=self.message,
            sim_speed=float(self.sim_speed),
            seed=int(self.seed),
            control_hz=float(hz),
            observation_dim=obs_dim,
            action_dim=act_dim,
            fallen=self.episode_status == "fallen",
            camera_preset=str(self.camera_preset),
            obs_preview=self.obs_preview_text() if loaded else "",
            contract_summary=self.contract_summary_text() if loaded else "",
            before_return=float(self.before_return),
            before_status=str(self.before_status),
            after_return=float(self.after_return),
            after_status=str(self.after_status),
            policy_compare=str(self.policy_compare),
            experiment_dir=str(self.last_experiment_dir),
            experiment_summary=str(self.last_experiment_summary),
            joint_group=str(self.joint_group),
            props_summary=self.props_layout.summary(),
            selected_prop_id=str(self.selected_prop_id),
            props_count=len(self.props_layout.props),
            props_dirty=bool(self.props_dirty),
            goal_x=float(self.goal_xy[0]),
            goal_y=float(self.goal_xy[1]),
            dist_to_goal=float(self.dist_to_goal),
            goal_progress=float(self.goal_progress),
            in_contact_props=bool(self.in_contact_props),
            avoid_summary=(
                f"цель=({self.goal_xy[0]:.2f},{self.goal_xy[1]:.2f}) "
                f"d={self.dist_to_goal:.3f} Δ={self.goal_progress:+.4f} "
                f"контакт={'ДА' if self.in_contact_props else 'нет'}"
                if self.task_name == "avoid_obstacles"
                else ""
            ),
            drag_mode=bool(self.drag_mode),
            log_preview="\n".join(self._log_lines[-12:]) if self._log_lines else "",
            last_log_path=str(self.last_log_path),
            preview_camera=str(self.preview_camera),
            preview_paused=bool(self.preview_paused),
            sensors_text=self.sensors_panel_text() if loaded else "",
            camera_list=(
                ", ".join(
                    CAMERA_LABELS_RU.get(n, n) for n in self.available_preview_cameras()
                )
                if loaded
                else ""
            ),
            prop_x=prop_x,
            prop_y=prop_y,
            prop_z=prop_z,
            prop_sx=prop_sx,
            prop_sy=prop_sy,
            prop_sz=prop_sz,
            prop_yaw=prop_yaw,
            joint_slot_values=j_values,
            joint_slot_labels=j_labels,
            joint_slot_count=j_count,
        )

    def run_eval(self, max_steps: int | None = None) -> DemoStatus:
        """Headless-прогон до падения / max_steps; печатает метрики через status."""
        if self.model is None or self.data is None:
            self.message = "scene not loaded"
            return self.status()
        target = self.steps_target if max_steps is None else max(0, int(max_steps))
        self.reset()
        prev_mode = self.mode
        self.mode = "steps"
        self.steps_target = target
        self.start()
        while self.running:
            self.tick()
        self.mode = prev_mode
        if self.episode_status not in ("fallen", "max_steps", "success"):
            self.episode_status = "max_steps"
        self.message = (
            f"eval done status={self.episode_status} "
            f"return={self.episode_return:.4f} steps={self.steps_done}"
        )
        return self.status()
