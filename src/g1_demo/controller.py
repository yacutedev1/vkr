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
from g1_sim.episode import reset_episode
from g1_sim.sim import load_scene, step
from g1_task import StandBalance, TaskContract
from g1_train import MlpPolicy
from g1_twin import (
    DiscrepancyMetrics,
    RunLog,
    compare_run_to_model,
    format_text_report,
    load_run,
    save_run,
)

PolicyName = Literal["zeros", "hold", "mlp"]
RunMode = Literal["continuous", "steps"]
TaskName = Literal["none", "stand_balance"]
EpisodeUIStatus = Literal["idle", "running", "paused", "fallen", "max_steps", "replay_done"]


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
        self.stand_task: StandBalance | None = None
        self.scene_path = Path(SCENE_XML)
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

    def _ensure_task(self) -> None:
        if self.model is None or self.contract is None:
            self.stand_task = None
            return
        if self.task_name == "stand_balance":
            self.stand_task = StandBalance(self.model, contract=self.contract)
        else:
            self.stand_task = None

    def _sync_metrics_from_data(self) -> None:
        if self.data is None or self.stand_task is None:
            self.upright = 0.0
            self.height = 0.0
            return
        self.upright = self.stand_task.upright(self.data)
        self.height = self.stand_task.height(self.data)

    def load(self, xml_path: Path | str | None = None) -> DemoStatus:
        """Загрузить (или перезагрузить) сцену G1."""
        path = Path(xml_path) if xml_path is not None else SCENE_XML
        self.model, self.data = load_scene(path)
        self.scene_path = Path(path)
        self.contract = TaskContract(self.model)
        self._ensure_task()
        self.reset()
        self.message = f"loaded {self.scene_path.name}"
        return self.status()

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
        self._sync_metrics_from_data()
        self.message = "restarted"
        return self.status()

    def set_policy(self, policy: PolicyName) -> DemoStatus:
        if policy not in ("zeros", "hold", "mlp"):
            raise ValueError(f"unknown policy {policy!r}")
        if policy == "mlp" and self.mlp_policy is None:
            raise ValueError("mlp policy requires load_checkpoint() first")
        self.policy = policy
        if self.data is not None:
            self._hold_ctrl = np.array(self.data.ctrl, dtype=float, copy=True)
        self.message = f"policy={policy}"
        return self.status()

    def load_checkpoint(self, path: Path | str) -> DemoStatus:
        """Загрузить numpy MLP из ``g1_train`` чекпоинта и включить policy=mlp."""
        src = Path(path)
        policy, _meta = MlpPolicy.load(src)
        self.mlp_policy = policy
        self.checkpoint_path = src
        self.policy = "mlp"
        self.message = f"checkpoint={src.name} policy=mlp"
        return self.status()

    def set_task(self, task: TaskName) -> DemoStatus:
        if task not in ("none", "stand_balance"):
            raise ValueError(f"unknown task {task!r}")
        self.task_name = task
        self._ensure_task()
        self._sync_metrics_from_data()
        self.message = f"task={task}"
        return self.status()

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
        if self.episode_status == "fallen":
            self.message = "fallen; restart first"
            return self.status()
        self.running = True
        self.episode_status = "running"
        self.message = "running"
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
        return np.zeros(self.model.nu, dtype=float)

    def tick(self) -> bool:
        """Один шаг физики, если сессия running. Возвращает True, если шаг сделан."""
        if not self.running or self.model is None or self.data is None:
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
            if self.stand_task.fallen(self.data):
                self.running = False
                self.episode_status = "fallen"
                self.message = "fallen"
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
        if self.episode_status not in ("fallen", "max_steps", "replay_done"):
            if was_running:
                self.episode_status = "running"
            elif prev_status == "running":
                self.episode_status = "paused"
            elif self.episode_status == "idle" and self.steps_done > 0:
                self.episode_status = "paused"
        if not was_running and self.episode_status not in ("fallen", "max_steps"):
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
        run = load_run(src)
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
        run = load_run(src)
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

    def status(self) -> DemoStatus:
        loaded = self.model is not None and self.data is not None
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
        if self.episode_status not in ("fallen", "max_steps"):
            self.episode_status = "max_steps"
        self.message = (
            f"eval done status={self.episode_status} "
            f"return={self.episode_return:.4f} steps={self.steps_done}"
        )
        return self.status()
