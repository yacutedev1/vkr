"""G1 demo session for Sim Lab: controller commands + optional MuJoCo viewer process."""

from __future__ import annotations

import time
from dataclasses import asdict, is_dataclass
from multiprocessing import Process, Queue
from pathlib import Path
from queue import Empty
from typing import Any

from g1_demo.controller import DemoController, DemoStatus


def status_to_dict(st: DemoStatus) -> dict[str, Any]:
    if is_dataclass(st):
        raw = asdict(st)
    else:
        raw = dict(st.__dict__)
    out: dict[str, Any] = {}
    for key, value in raw.items():
        if isinstance(value, Path):
            out[key] = str(value)
        else:
            out[key] = value
    return out


def apply_g1_command(ctrl: DemoController, msg: dict[str, Any]) -> DemoStatus:
    cmd = str(msg.get("cmd", ""))
    if cmd == "load":
        return ctrl.load()
    if cmd == "start":
        return ctrl.start()
    if cmd == "pause":
        return ctrl.pause()
    if cmd == "restart":
        return ctrl.restart()
    if cmd == "step":
        ctrl.step_once()
        return ctrl.status()
    if cmd == "set_task":
        return ctrl.set_task(msg.get("task", "none"))
    if cmd == "set_policy":
        return ctrl.set_policy(msg.get("policy", "zeros"))
    if cmd == "set_goal":
        return ctrl.set_goal(float(msg.get("x", 2.0)), float(msg.get("y", 0.0)))
    if cmd == "add_prop":
        return ctrl.add_prop(msg.get("prop_type", "box"))
    if cmd == "remove_prop":
        return ctrl.remove_selected_prop()
    if cmd == "apply_props":
        return ctrl.apply_props()
    if cmd == "save_props":
        return ctrl.save_props(msg.get("path"))
    if cmd == "load_props":
        return ctrl.load_props(msg.get("path"))
    if cmd == "save_runlog":
        ctrl.save_runlog(msg.get("path"))
        return ctrl.status()
    if cmd == "replay":
        return ctrl.replay_file(msg.get("path"), apply_now=bool(msg.get("apply_now", False)))
    if cmd == "compare":
        return ctrl.compare_replay()
    if cmd == "load_checkpoint":
        return ctrl.load_checkpoint(msg.get("path", ""))
    if cmd == "set_speed":
        return ctrl.set_sim_speed(float(msg.get("speed", 1.0)))
    if cmd == "quit":
        ctrl.pause()
        ctrl.message = "сессия закрыта"
        return ctrl.status()
    ctrl.message = f"неизвестная команда {cmd!r}"
    return ctrl.status()


def run_g1_viewer_session(
    cmd_q: Queue,
    status_q: Queue,
    *,
    log_path: str = "sim_lab_g1_demo/run.npz",
    policy: str = "stand",
    task: str = "stand_balance",
    sim_speed: float = 1.0,
) -> None:
    """Отдельный процесс: DemoController + native MuJoCo viewer.

    По умолчанию стойка (stand), не zeros — иначе G1 сразу падает.
    """
    import mujoco
    from mujoco import viewer as mj_viewer

    from g1_demo.camera import apply_camera_preset

    log = Path(log_path)
    log.parent.mkdir(parents=True, exist_ok=True)
    # zeros/hold open-loop не держат гуманоида на torque-актуаторах.
    init_policy = policy if policy not in ("", "zeros") else "stand"
    init_task = task if task not in ("", "none") else "stand_balance"
    ctrl = DemoController(
        log_path=log,
        policy=init_policy,  # type: ignore[arg-type]
        mode="continuous",
        task=init_task,  # type: ignore[arg-type]
    )
    ctrl.load()
    try:
        ctrl.set_sim_speed(float(sim_speed))
    except Exception:
        pass
    # Явно применить стойку (PD/ONNX), даже если load оставил zeros.
    try:
        ctrl.set_task(init_task)  # type: ignore[arg-type]
        if ctrl.policy in ("zeros", "hold"):
            ctrl.set_policy("stand")
    except Exception as exc:  # noqa: BLE001
        ctrl.message = f"авто-стойка: {exc}"
    user_quit = False

    def key_callback(keycode: int) -> None:
        try:
            ch = chr(keycode).lower()
        except ValueError:
            return
        if ch == " ":
            if ctrl.running:
                ctrl.pause()
            else:
                ctrl.start()
        elif ch == "r":
            ctrl.restart()
        elif ch == "s":
            ctrl.save_runlog()
        elif ch == "b":
            ctrl.set_task("stand_balance")
        elif ch == "n":
            ctrl.set_task("none")
        elif ch == "v":
            ctrl.set_task("avoid_obstacles")

    while not user_quit:
        assert ctrl.model is not None and ctrl.data is not None
        ctrl.viewer_reload_requested = False
        last = time.time()
        with mj_viewer.launch_passive(
            ctrl.model,
            ctrl.data,
            key_callback=key_callback,
        ) as handle:
            apply_camera_preset(handle.cam, ctrl.camera_preset)
            status_q.put(status_to_dict(ctrl.status()))
            while handle.is_running() and not user_quit:
                try:
                    while True:
                        msg = cmd_q.get_nowait()
                        if msg.get("cmd") == "quit":
                            user_quit = True
                            break
                        try:
                            apply_g1_command(ctrl, msg)
                        except Exception as exc:  # noqa: BLE001
                            ctrl.message = f"ошибка команды: {exc}"
                except Empty:
                    pass

                if ctrl.viewer_reload_requested:
                    break

                now = time.time()
                if ctrl.running and ctrl.model is not None:
                    dt = float(ctrl.model.opt.timestep) / max(ctrl.sim_speed, 1e-6)
                    while last + dt <= now:
                        if not ctrl.tick():
                            break
                        last += dt
                    if not ctrl.running:
                        last = now
                else:
                    last = now

                ctrl.sync_props_from_mocap()
                handle.sync()
                try:
                    status_q.put_nowait(status_to_dict(ctrl.status()))
                except Exception:
                    pass
                time.sleep(0.001)

            if not handle.is_running() and not ctrl.viewer_reload_requested:
                user_quit = True

        if not ctrl.viewer_reload_requested:
            break

    try:
        status_q.put_nowait({"closed": True, "message": "G1 viewer закрыт"})
    except Exception:
        pass


class G1SessionHandle:
    """Управление процессом G1 viewer из Sim Lab."""

    def __init__(self) -> None:
        self._proc: Process | None = None
        self._cmd: Queue | None = None
        self._status: Queue | None = None
        self.last_status: dict[str, Any] = {}

    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.is_alive()

    def start(
        self,
        *,
        log_path: Path | str = "sim_lab_g1_demo/run.npz",
        policy: str = "stand",
        task: str = "stand_balance",
        sim_speed: float = 1.0,
    ) -> None:
        if self.alive:
            return
        self._cmd = Queue()
        self._status = Queue()
        self._proc = Process(
            target=run_g1_viewer_session,
            kwargs={
                "cmd_q": self._cmd,
                "status_q": self._status,
                "log_path": str(log_path),
                "policy": policy,
                "task": task,
                "sim_speed": float(sim_speed),
            },
            daemon=True,
            name="sim-lab-g1-demo",
        )
        self._proc.start()

    def send(self, msg: dict[str, Any]) -> None:
        if self._cmd is None or not self.alive:
            raise RuntimeError("G1 сессия не запущена — нажмите «Открыть G1 viewer»")
        self._cmd.put(msg)

    def poll_status(self) -> dict[str, Any] | None:
        if self._status is None:
            return None
        latest = None
        try:
            while True:
                latest = self._status.get_nowait()
        except Empty:
            pass
        if latest is not None:
            self.last_status = latest
        return latest

    def stop(self) -> None:
        if self._cmd is not None and self.alive:
            try:
                self._cmd.put({"cmd": "quit"})
            except Exception:
                pass
        if self._proc is not None:
            self._proc.join(timeout=2.0)
            if self._proc.is_alive():
                self._proc.terminate()
                self._proc.join(timeout=1.0)
        self._proc = None
        self._cmd = None
        self._status = None
