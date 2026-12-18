"""Официальный MuJoCo passive viewer + панель управления."""

from __future__ import annotations

import time
from multiprocessing import Process, Queue
from pathlib import Path
from queue import Empty

import mujoco
from mujoco import viewer as mj_viewer

from g1_demo.camera import apply_camera_preset
from g1_demo.controller import JOINT_GROUPS, DemoController
from g1_demo.panel import run_companion_panel


_HELP = """
Визуальное демо G1 — mujoco.viewer (passive)
  Пробел  Старт / Пауза
  R       Перезапуск (полный сброс)
  S       Сохранить RunLog (NPZ)
  L       Replay из пути журнала
  M       Сравнить replay (метрики)
  .       Один шаг
  C       Непрерывный режим
  T       Режим шагов
  1/2/3/4/5 Политика нули / hold / mlp / ручная / goto
  B/N/V   Задача стойка / нет / обход (включает goto)
  F/G/H/J Камера: спереди / сбоку / сверху / по умолчанию
  -/=     Скорость 0.25× / 1× ; 0 → 2×
  E       Эксперимент (артефакты в experiment_out)
  Props: после «Применить» — двойной клик по объекту, Ctrl+ПКМ тянуть (mocap)
  Q       Выход (закрыть окно)
"""


def _apply_command(ctrl: DemoController, msg: dict, cam: object | None = None) -> None:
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
    elif cmd == "set_goal":
        ctrl.set_goal(float(msg.get("x", 2.0)), float(msg.get("y", 0.0)))
    elif cmd == "nudge_prop":
        ctrl.nudge_prop(
            float(msg.get("dx", 0.0)),
            float(msg.get("dy", 0.0)),
            float(msg.get("dz", 0.0)),
            apply=bool(msg.get("apply", False)),
        )
    elif cmd == "set_drag_mode":
        ctrl.set_drag_mode(bool(msg.get("enabled", False)))
    elif cmd == "place_prop_xy":
        ctrl.place_prop_xy(
            float(msg.get("x", 0.0)),
            float(msg.get("y", 0.0)),
            apply=bool(msg.get("apply", False)),
        )
    elif cmd == "save_log":
        ctrl.save_log(msg.get("path"))
    elif cmd == "copy_log":
        ctrl.copy_log()
    elif cmd == "show_experiment_path":
        path = ctrl.last_experiment_dir or "(ещё не запускали)"
        ctrl.message = f"experiment_dir={path}"
        ctrl._push_log(ctrl.message)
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
    elif cmd == "set_sim_speed":
        ctrl.set_sim_speed(float(msg.get("speed", 1.0)))
    elif cmd == "set_camera":
        preset = msg.get("preset", "default")
        ctrl.set_camera_preset(preset)
        if cam is not None:
            apply_camera_preset(cam, preset)
    elif cmd == "set_preview_camera":
        ctrl.set_preview_camera(str(msg.get("name", "onboard_front")))
    elif cmd == "set_preview_paused":
        ctrl.set_preview_paused(bool(msg.get("paused", False)))
    elif cmd == "refresh_preview":
        ctrl.refresh_camera_preview()
    elif cmd == "set_joint_group":
        ctrl.set_joint_group(str(msg.get("group", "left_leg")))
    elif cmd == "set_joint_slider":
        slot = int(msg.get("slot", 0))
        start, end = JOINT_GROUPS[ctrl.joint_group]
        idx = start + slot
        if idx < end:
            ctrl.set_joint_target(idx, float(msg.get("value", 0.0)))
    elif cmd == "apply_manual":
        ctrl.apply_manual_targets()
    elif cmd == "capture_before":
        ctrl.capture_before_eval()
    elif cmd == "run_after":
        ctrl.run_after_policy_eval()
    elif cmd == "train_avoid":
        ctrl.train_avoid_checkpoint(
            out=msg.get("out", "avoid_obstacles_policy.npz"),
            steps=int(msg.get("steps", 400)),
        )
    elif cmd == "record_video":
        ctrl.record_episode_video(
            msg.get("path", "episode.gif"),
            max_steps=int(msg.get("max_steps", 200)),
        )
    elif cmd == "run_experiment":
        ctrl.set_seed(int(msg.get("seed", ctrl.seed)))
        if msg.get("steps_target") is not None:
            ctrl.set_mode("steps", steps_target=int(msg["steps_target"]))
        ckpt = msg.get("checkpoint")
        ctrl.run_experiment(
            out_dir=msg.get("out_dir", "experiment_out"),
            checkpoint=ckpt if ckpt else None,
        )
    elif cmd == "add_prop":
        ctrl.add_prop(msg.get("prop_type", "box"))
    elif cmd == "remove_prop":
        ctrl.remove_selected_prop()
    elif cmd == "select_prop":
        ctrl.select_prop(str(msg.get("prop_id", "")))
    elif cmd == "update_prop":
        ctrl.update_selected_prop(
            x=msg.get("x"),
            y=msg.get("y"),
            z=msg.get("z"),
            sx=msg.get("sx"),
            sy=msg.get("sy"),
            sz=msg.get("sz"),
            yaw_deg=msg.get("yaw_deg"),
        )
    elif cmd == "apply_props":
        ctrl.apply_props()
    elif cmd == "save_props":
        ctrl.save_props(msg.get("path"))
    elif cmd == "load_props":
        ctrl.load_props(msg.get("path"))
    elif cmd == "quit":
        ctrl.pause()
        ctrl.message = "панель закрыта"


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
    init_policy = "zeros" if policy in ("mlp", "manual") else policy
    ctrl = DemoController(
        log_path=log_path,
        policy=init_policy,  # type: ignore[arg-type]
        mode=mode,  # type: ignore[arg-type]
        task=task,  # type: ignore[arg-type]
        steps_target=steps_target,
    )
    ctrl.load()
    ctrl.viewer_reload_requested = False
    if checkpoint_path is not None:
        ctrl.load_checkpoint(checkpoint_path)
    assert ctrl.model is not None and ctrl.data is not None

    print(_HELP.strip())
    print(f"сцена={ctrl.scene_path}")
    print(
        f"nq={ctrl.model.nq} nv={ctrl.model.nv} nu={ctrl.model.nu} "
        f"политика={ctrl.policy} лог={ctrl.log_path}"
        + (f" ckpt={ctrl.checkpoint_path}" if ctrl.checkpoint_path else "")
    )
    print(
        "Props: «Применить» пересоздаёт viewer (добавление/размер). "
        "Позу двигайте на сцене: двойной клик + Ctrl+ПКМ (mocap)."
    )

    cmd_q: Queue | None = None
    status_q: Queue | None = None
    panel_proc: Process | None = None
    if panel:
        try:
            import dearpygui  # noqa: F401
        except ImportError:
            print("dearpygui не установлен — только клавиатура")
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

    cam_holder: dict[str, object] = {}
    user_quit = False

    def key_callback(keycode: int) -> None:
        try:
            ch = chr(keycode)
        except ValueError:
            return
        ch = ch.lower()
        cam = cam_holder.get("cam")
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
                ctrl.message = "mlp: сначала загрузите чекпоинт"
        elif ch == "4":
            ctrl.set_policy("manual")
        elif ch == "5":
            ctrl.set_policy("goto")
        elif ch == "b":
            ctrl.set_task("stand_balance")
        elif ch == "n":
            ctrl.set_task("none")
        elif ch == "v":
            ctrl.set_task("avoid_obstacles")
        elif ch == "f" and cam is not None:
            ctrl.set_camera_preset("front")
            apply_camera_preset(cam, "front")
        elif ch == "g" and cam is not None:
            ctrl.set_camera_preset("side")
            apply_camera_preset(cam, "side")
        elif ch == "h" and cam is not None:
            ctrl.set_camera_preset("top")
            apply_camera_preset(cam, "top")
        elif ch == "j" and cam is not None:
            ctrl.set_camera_preset("default")
            apply_camera_preset(cam, "default")
        elif ch == "-":
            ctrl.set_sim_speed(0.25)
        elif ch == "=":
            ctrl.set_sim_speed(1.0)
        elif ch == "0":
            ctrl.set_sim_speed(2.0)
        elif ch == "e":
            ctrl.run_experiment(out_dir="experiment_out")

    while not user_quit:
        assert ctrl.model is not None and ctrl.data is not None
        ctrl.viewer_reload_requested = False
        last = time.time()
        with mj_viewer.launch_passive(
            ctrl.model,
            ctrl.data,
            key_callback=key_callback,
        ) as handle:
            cam_holder["cam"] = handle.cam
            apply_camera_preset(handle.cam, ctrl.camera_preset)
            if status_q is not None:
                status_q.put(ctrl.status())
            preview_tick = 0
            while handle.is_running():
                if cmd_q is not None:
                    try:
                        while True:
                            msg = cmd_q.get_nowait()
                            if msg.get("cmd") == "quit":
                                user_quit = True
                            else:
                                try:
                                    _apply_command(ctrl, msg, cam=handle.cam)
                                except Exception as exc:  # noqa: BLE001 — UI toast
                                    ctrl.message = f"ошибка команды: {exc}"
                                    ctrl._push_log(ctrl.message)
                    except Empty:
                        pass

                if ctrl.viewer_reload_requested:
                    print("перезапуск viewer после обновления props…")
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

                # Native mocap-drag → layout (позы объектов на сцене).
                ctrl.sync_props_from_mocap()
                handle.sync()
                preview_tick += 1
                if status_q is not None:
                    try:
                        if preview_tick % 5 == 0:
                            status_q.put_nowait(ctrl.status())
                        if not ctrl.preview_paused and preview_tick % 3 == 0:
                            rgb = ctrl.refresh_camera_preview(width=320, height=240)
                            if rgb is not None:
                                status_q.put_nowait(
                                    {"cmd": "preview_frame", "rgb": rgb}
                                )
                    except Exception:
                        pass
                time.sleep(0.001)

            if not handle.is_running() and not ctrl.viewer_reload_requested:
                user_quit = True

        if not ctrl.viewer_reload_requested:
            break

    if panel_proc is not None and panel_proc.is_alive():
        panel_proc.terminate()
        panel_proc.join(timeout=1.0)
    return 0
