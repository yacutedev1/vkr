"""Панель управления на dearpygui (кнопки + статус).

Может работать:
- companion: шлёт команды в Queue (рядом с mujoco.viewer);
- embedded: рисует offscreen-кадр MuJoCo внутри окна.
"""

from __future__ import annotations

import time
from multiprocessing import Queue
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from g1_demo.controller import DemoController, DemoStatus

# Шрифт с кириллицей (иначе «Перезапуск» рисуется как «????»).
_CYRILLIC_FONT_CANDIDATES = (
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    Path("/usr/share/fonts/TTF/DejaVuSans.ttf"),
    Path("C:/Windows/Fonts/arial.ttf"),
    Path("C:/Windows/Fonts/segoeui.ttf"),
)


def _bind_cyrillic_font(dpg: Any) -> None:
    """Подключить TTF с кириллицей как default font, если файл найден."""
    for path in _CYRILLIC_FONT_CANDIDATES:
        if not path.is_file():
            continue
        with dpg.font_registry():
            with dpg.font(str(path), 16) as font:
                dpg.bind_font(font)
        return


def _status_lines(st: DemoStatus) -> str:
    ckpt = st.checkpoint_path or "—"
    return (
        f"nq={st.nq}  nv={st.nv}  nu={st.nu}\n"
        f"time={st.time:.4f}  steps={st.steps_done}"
        f"{'' if st.mode == 'continuous' else f'/{st.steps_target}'}\n"
        f"policy={st.policy}  mode={st.mode}  task={st.task}\n"
        f"status={st.episode_status}  running={st.running}\n"
        f"reward={st.last_reward:.4f}  return={st.episode_return:.4f}\n"
        f"upright={st.upright:.3f}  height={st.height:.3f}\n"
        f"log={st.log_path}\n"
        f"ckpt={ckpt}\n"
        f"{st.message}"
    )


def run_companion_panel(cmd_q: Queue, status_q: Queue) -> None:
    """Отдельный процесс: кнопки → cmd_q, статус ← status_q."""
    import dearpygui.dearpygui as dpg

    latest = {"text": "waiting for viewer…"}

    def put(cmd: str, **payload: Any) -> None:
        cmd_q.put({"cmd": cmd, **payload})

    def refresh_status() -> None:
        try:
            while True:
                st = status_q.get_nowait()
                if isinstance(st, DemoStatus):
                    latest["text"] = _status_lines(st)
                elif isinstance(st, dict) and "text" in st:
                    latest["text"] = str(st["text"])
        except Exception:
            pass
        if dpg.does_item_exist("status_text"):
            dpg.set_value("status_text", latest["text"])

    dpg.create_context()
    _bind_cyrillic_font(dpg)
    dpg.create_viewport(title="G1 Demo Controls", width=420, height=560)
    with dpg.window(label="G1 29 DOF", tag="root", width=400, height=540):
        dpg.add_text("Scene / sim")
        with dpg.group(horizontal=True):
            dpg.add_button(label="Load scene", callback=lambda: put("load"))
            dpg.add_button(
                label="Restart / Перезапуск",
                callback=lambda: put("restart"),
            )
        with dpg.group(horizontal=True):
            dpg.add_button(label="Start", callback=lambda: put("start"))
            dpg.add_button(label="Pause", callback=lambda: put("pause"))
            dpg.add_button(label="Step", callback=lambda: put("step_once"))
        dpg.add_separator()
        dpg.add_text("Run mode")
        with dpg.group(horizontal=True):
            dpg.add_button(
                label="Continuous",
                callback=lambda: put("set_mode", mode="continuous"),
            )
            dpg.add_button(
                label="Steps",
                callback=lambda: put("set_mode", mode="steps"),
            )
        dpg.add_input_int(
            label="steps_target",
            default_value=100,
            min_value=0,
            max_value=1_000_000,
            tag="steps_target",
            width=120,
            callback=lambda: put(
                "set_mode",
                mode="steps",
                steps_target=int(dpg.get_value("steps_target")),
            ),
        )
        dpg.add_separator()
        dpg.add_text("Task (MVP)")
        with dpg.group(horizontal=True):
            dpg.add_button(
                label="none",
                callback=lambda: put("set_task", task="none"),
            )
            dpg.add_button(
                label="stand_balance",
                callback=lambda: put("set_task", task="stand_balance"),
            )
        dpg.add_separator()
        dpg.add_text("Policy")
        with dpg.group(horizontal=True):
            dpg.add_button(
                label="zeros",
                callback=lambda: put("set_policy", policy="zeros"),
            )
            dpg.add_button(
                label="hold",
                callback=lambda: put("set_policy", policy="hold"),
            )
            dpg.add_button(
                label="mlp",
                callback=lambda: put("set_policy", policy="mlp"),
            )
        dpg.add_input_text(
            label="checkpoint",
            default_value="stand_balance_policy.npz",
            tag="ckpt_path",
            width=220,
        )
        dpg.add_button(
            label="Load checkpoint",
            callback=lambda: put("load_checkpoint", path=dpg.get_value("ckpt_path")),
        )
        dpg.add_separator()
        dpg.add_text("RunLog")
        dpg.add_input_text(
            label="path",
            default_value="demo_run.npz",
            tag="log_path",
            width=220,
        )
        with dpg.group(horizontal=True):
            dpg.add_button(
                label="Save NPZ",
                callback=lambda: put("save", path=dpg.get_value("log_path")),
            )
            dpg.add_button(
                label="Replay",
                callback=lambda: put("replay", path=dpg.get_value("log_path")),
            )
            dpg.add_button(
                label="Compare replay",
                callback=lambda: put("compare", path=dpg.get_value("log_path")),
            )
        dpg.add_separator()
        dpg.add_text("Status")
        dpg.add_text(_status_lines(DemoStatus(
            loaded=False,
            running=False,
            nq=0,
            nv=0,
            nu=0,
            time=0.0,
            policy="zeros",
            mode="continuous",
            task="none",
            steps_target=100,
            steps_done=0,
            last_reward=0.0,
            episode_return=0.0,
            episode_status="idle",
            upright=0.0,
            height=0.0,
            log_path="demo_run.npz",
            scene_path="",
            checkpoint_path="",
            message="",
        )), tag="status_text")
        dpg.add_separator()
        dpg.add_text(
            "Viewer keys: Space Start/Pause | R Restart | S Save | "
            "L Replay | M Compare | . Step | C Continuous | B stand_balance | N none"
        )

    dpg.setup_dearpygui()
    dpg.show_viewport()
    dpg.set_primary_window("root", True)
    while dpg.is_dearpygui_running():
        refresh_status()
        dpg.render_dearpygui_frame()
        time.sleep(0.01)
    dpg.destroy_context()
    cmd_q.put({"cmd": "quit"})


def run_embedded_app(
    *,
    log_path: Path | str = Path("demo_run.npz"),
    policy: str = "zeros",
    mode: str = "continuous",
    task: str = "none",
    steps_target: int = 100,
    width: int = 960,
    height: int = 720,
    checkpoint_path: Path | str | None = None,
) -> int:
    """Одно окно dearpygui: live-кадр MuJoCo + кнопки (без native viewer)."""
    import dearpygui.dearpygui as dpg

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

    off_h = int(getattr(ctrl.model.vis.global_, "offheight", 480) or 480)
    off_w = int(getattr(ctrl.model.vis.global_, "offwidth", 640) or 640)
    img_h = min(height, off_h)
    img_w = min(width, off_w)
    renderer = mujoco.Renderer(ctrl.model, height=img_h, width=img_w)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.azimuth = 135.0
    cam.elevation = -20.0
    cam.distance = 3.5
    cam.lookat[:] = [0.0, 0.0, 0.8]

    texture_data = np.zeros((img_h, img_w, 4), dtype=np.float32)

    def sync_texture() -> None:
        assert ctrl.data is not None
        renderer.update_scene(ctrl.data, camera=cam)
        rgb = renderer.render()
        texture_data[..., :3] = rgb.astype(np.float32) / 255.0
        texture_data[..., 3] = 1.0
        if dpg.does_item_exist("scene_tex"):
            # contiguous float32 buffer — без .tolist() (иначе UI зависает)
            dpg.set_value("scene_tex", texture_data)

    def refresh_labels() -> None:
        st = ctrl.status()
        if dpg.does_item_exist("status_text"):
            dpg.set_value("status_text", _status_lines(st))

    def on_load() -> None:
        ctrl.load()
        refresh_labels()

    def on_restart() -> None:
        ctrl.restart()
        refresh_labels()

    def on_start() -> None:
        ctrl.start()
        refresh_labels()

    def on_pause() -> None:
        ctrl.pause()
        refresh_labels()

    def on_step() -> None:
        ctrl.step_once()
        refresh_labels()

    def on_continuous() -> None:
        ctrl.set_mode("continuous")
        refresh_labels()

    def on_steps() -> None:
        n = int(dpg.get_value("steps_target"))
        ctrl.set_mode("steps", steps_target=n)
        refresh_labels()

    def on_zeros() -> None:
        ctrl.set_policy("zeros")
        refresh_labels()

    def on_hold() -> None:
        ctrl.set_policy("hold")
        refresh_labels()

    def on_task_none() -> None:
        ctrl.set_task("none")
        refresh_labels()

    def on_task_stand() -> None:
        ctrl.set_task("stand_balance")
        refresh_labels()

    def on_save() -> None:
        path = dpg.get_value("log_path")
        ctrl.log_path = Path(path)
        ctrl.save_runlog(path)
        refresh_labels()

    def on_replay() -> None:
        path = dpg.get_value("log_path")
        ctrl.replay_file(path, apply_now=False)
        refresh_labels()

    def on_compare() -> None:
        path = dpg.get_value("log_path")
        ctrl.compare_replay(path)
        refresh_labels()

    dpg.create_context()
    _bind_cyrillic_font(dpg)
    with dpg.texture_registry():
        dpg.add_raw_texture(
            img_w,
            img_h,
            texture_data,
            format=dpg.mvFormat_Float_rgba,
            tag="scene_tex",
        )

    dpg.create_viewport(title="G1 Visual Demo", width=img_w + 360, height=img_h + 40)
    with dpg.window(label="G1 Visual Demo", tag="root"):
        with dpg.group(horizontal=True):
            dpg.add_image("scene_tex")
            with dpg.child_window(width=340, height=img_h):
                dpg.add_text("G1 29 DOF demo")
                with dpg.group(horizontal=True):
                    dpg.add_button(label="Load scene", callback=lambda: on_load())
                    dpg.add_button(
                        label="Restart / Перезапуск",
                        callback=lambda: on_restart(),
                    )
                with dpg.group(horizontal=True):
                    dpg.add_button(label="Start", callback=lambda: on_start())
                    dpg.add_button(label="Pause", callback=lambda: on_pause())
                    dpg.add_button(label="Step", callback=lambda: on_step())
                dpg.add_separator()
                with dpg.group(horizontal=True):
                    dpg.add_button(label="Continuous", callback=lambda: on_continuous())
                    dpg.add_button(label="Steps", callback=lambda: on_steps())
                dpg.add_input_int(
                    label="steps_target",
                    default_value=steps_target,
                    tag="steps_target",
                    width=120,
                )
                dpg.add_separator()
                dpg.add_text("Task")
                with dpg.group(horizontal=True):
                    dpg.add_button(label="none", callback=lambda: on_task_none())
                    dpg.add_button(
                        label="stand_balance",
                        callback=lambda: on_task_stand(),
                    )
                dpg.add_separator()
                with dpg.group(horizontal=True):
                    dpg.add_button(label="zeros", callback=lambda: on_zeros())
                    dpg.add_button(label="hold", callback=lambda: on_hold())
                dpg.add_separator()
                dpg.add_input_text(
                    label="log",
                    default_value=str(log_path),
                    tag="log_path",
                    width=200,
                )
                with dpg.group(horizontal=True):
                    dpg.add_button(label="Save NPZ", callback=lambda: on_save())
                    dpg.add_button(label="Replay", callback=lambda: on_replay())
                dpg.add_button(
                    label="Compare replay",
                    callback=lambda: on_compare(),
                )
                dpg.add_separator()
                dpg.add_text("", tag="status_text")

    dpg.setup_dearpygui()
    dpg.show_viewport()
    dpg.set_primary_window("root", True)
    sync_texture()
    refresh_labels()

    last = time.time()
    while dpg.is_dearpygui_running():
        now = time.time()
        # realtime-ish: столько шагов, сколько прошло wall-time
        if ctrl.model is not None and ctrl.running:
            dt = float(ctrl.model.opt.timestep)
            while last + dt <= now:
                if not ctrl.tick():
                    break
                last += dt
            if not ctrl.running:
                last = now
        else:
            last = now
        sync_texture()
        refresh_labels()
        dpg.render_dearpygui_frame()

    dpg.destroy_context()
    return 0
