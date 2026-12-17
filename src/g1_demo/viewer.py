"""Официальный MuJoCo passive viewer + панель управления."""

from __future__ import annotations

import time
from multiprocessing import Process, Queue
from pathlib import Path

import mujoco
from mujoco import viewer as mj_viewer

from g1_demo.controller import DemoController
from g1_demo.panel import run_companion_panel


_HELP = """
G1 Visual Demo — mujoco.viewer (passive)
  Space  Start / Pause
  R      Restart / Перезапуск (full sim reset)
  S      Save RunLog (NPZ)
  L      Replay from log path
  M      Compare replay (metrics summary)
  .      Single step
  C      Continuous mode
  T      Steps mode
  1/2/3  Policy zeros / hold / mlp
  B/N    Task stand_balance / none
  Q      Quit (close window)
"""


def _apply_command(ctrl: DemoController, msg: dict) -> None:
    cmd = msg.get("cmd")
    if cmd == "load":
        ctrl.load()
    elif cmd in ("restart", "reset"):
        ctrl.restart()
    elif cmd == "start":
        ctrl.start()
    elif cmd == "pause":
        ctrl.pause()
    elif cmd == "step_once":
        ctrl.step_once()
    elif cmd == "set_mode":
        mode = msg.get("mode", ctrl.mode)
        steps_target = msg.get("steps_target")
        ctrl.set_mode(mode, steps_target=steps_target)
    elif cmd == "set_policy":
        ctrl.set_policy(msg.get("policy", ctrl.policy))
    elif cmd == "set_task":
        ctrl.set_task(msg.get("task", ctrl.task_name))
    elif cmd == "load_checkpoint":
        path = msg.get("path")
        if path:
            ctrl.load_checkpoint(path)
    elif cmd == "save":
        path = msg.get("path")
        if path:
            ctrl.log_path = Path(path)
        ctrl.save_runlog()
    elif cmd == "replay":
        path = msg.get("path")
        ctrl.replay_file(path, apply_now=False)
    elif cmd == "compare":
        path = msg.get("path")
        ctrl.compare_replay(path)
    elif cmd == "quit":
        ctrl.pause()
        ctrl.message = "panel closed"


def run_native_viewer(
    *,
    log_path: Path | str = Path("demo_run.npz"),
    policy: str = "zeros",
    mode: str = "continuous",
    task: str = "none",
    steps_target: int = 100,
    panel: bool = True,
    checkpoint_path: Path | str | None = None,
) -> int:
    """Запуск ``mujoco.viewer.launch_passive`` и опциональной панели dearpygui."""
    init_policy = "zeros" if policy == "mlp" else policy
    ctrl = DemoController(
        log_path=log_path,
        policy=init_policy,  # type: ignore[arg-type]
        mode=mode,  # type: ignore[arg-type]
        task=task,  # type: ignore[arg-type]
        steps_target=steps_target,
    )
    ctrl.load()
    if checkpoint_path is not None:
        ctrl.load_checkpoint(checkpoint_path)
    assert ctrl.model is not None and ctrl.data is not None

    print(_HELP.strip())
    print(f"scene={ctrl.scene_path}")
    print(
        f"nq={ctrl.model.nq} nv={ctrl.model.nv} nu={ctrl.model.nu} "
        f"policy={ctrl.policy} log={ctrl.log_path}"
        + (f" ckpt={ctrl.checkpoint_path}" if ctrl.checkpoint_path else "")
    )

    cmd_q: Queue | None = None
    status_q: Queue | None = None
    panel_proc: Process | None = None
    if panel:
        try:
            import dearpygui  # noqa: F401
        except ImportError:
            print("dearpygui not installed — keyboard-only controls")
            panel = False
    if panel:
        cmd_q = Queue()
        status_q = Queue()
        panel_proc = Process(
            target=run_companion_panel,
            args=(cmd_q, status_q),
            daemon=True,
        )
        panel_proc.start()

    def key_callback(keycode: int) -> None:
        # GLFW keycodes: printable ASCII for letters when unmodified
        try:
            ch = chr(keycode)
        except ValueError:
            return
        ch = ch.lower()
        if ch == " ":
            ctrl.toggle_run()
        elif ch == "r":
            ctrl.restart()
        elif ch == "s":
            ctrl.save_runlog()
        elif ch == "l":
            ctrl.replay_file(apply_now=False)
        elif ch == "m":
            ctrl.compare_replay()
        elif ch == ".":
            ctrl.step_once()
        elif ch == "c":
            ctrl.set_mode("continuous")
        elif ch == "t":
            ctrl.set_mode("steps")
        elif ch == "1":
            ctrl.set_policy("zeros")
        elif ch == "2":
            ctrl.set_policy("hold")
        elif ch == "3":
            if ctrl.mlp_policy is not None:
                ctrl.set_policy("mlp")
            else:
                ctrl.message = "mlp: load checkpoint first"
        elif ch == "b":
            ctrl.set_task("stand_balance")
        elif ch == "n":
            ctrl.set_task("none")

    last = time.time()
    with mj_viewer.launch_passive(
        ctrl.model,
        ctrl.data,
        key_callback=key_callback,
    ) as handle:
        # Ракурс на весь G1 (голова + ноги), удобный для демо.
        handle.cam.lookat[:] = [0.0, 0.0, 0.8]
        handle.cam.distance = 3.5
        handle.cam.azimuth = 135.0
        handle.cam.elevation = -20.0
        if status_q is not None:
            status_q.put(ctrl.status())
        while handle.is_running():
            if cmd_q is not None:
                try:
                    while True:
                        msg = cmd_q.get_nowait()
                        if msg.get("cmd") == "quit":
                            pass
                        else:
                            _apply_command(ctrl, msg)
                except Exception:
                    pass

            now = time.time()
            if ctrl.running and ctrl.model is not None:
                dt = float(ctrl.model.opt.timestep)
                while last + dt <= now:
                    if not ctrl.tick():
                        break
                    last += dt
                if not ctrl.running:
                    last = now
            else:
                last = now

            handle.sync()
            if status_q is not None:
                try:
                    status_q.put_nowait(ctrl.status())
                except Exception:
                    pass
            time.sleep(0.001)

    if panel_proc is not None and panel_proc.is_alive():
        panel_proc.terminate()
        panel_proc.join(timeout=1.0)
    return 0
