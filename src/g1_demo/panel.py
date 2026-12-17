"""Панель управления на dearpygui (кнопки + статус), интерфейс на русском.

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

from g1_demo.camera import apply_camera_preset
from g1_demo.controller import JOINT_GROUPS, DemoController, DemoStatus

# Шрифт с кириллицей (иначе русские подписи рисуются как «????»).
_CYRILLIC_FONT_CANDIDATES = (
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    Path("/usr/share/fonts/TTF/DejaVuSans.ttf"),
    Path("C:/Windows/Fonts/arial.ttf"),
    Path("C:/Windows/Fonts/segoeui.ttf"),
)

_STATUS_LABELS = {
    "idle": "ожидание",
    "running": "идёт",
    "paused": "пауза",
    "fallen": "ПАДЕНИЕ",
    "max_steps": "лимит шагов",
    "replay_done": "replay готов",
    "success": "УСПЕХ (цель)",
}


def _bind_cyrillic_font(dpg: Any) -> None:
    """Подключить TTF с кириллицей как default font, если файл найден."""
    for path in _CYRILLIC_FONT_CANDIDATES:
        if not path.is_file():
            continue
        with dpg.font_registry():
            with dpg.font(str(path), 15) as font:
                dpg.bind_font(font)
        return


def _status_lines(st: DemoStatus) -> str:
    ckpt = st.checkpoint_path or "—"
    ep = _STATUS_LABELS.get(st.episode_status, st.episode_status)
    fall = "ДА — ПАДЕНИЕ" if st.fallen else "нет"
    lines = [
        f"nq={st.nq}  nv={st.nv}  nu={st.nu}",
        f"время={st.time:.4f}  шаги={st.steps_done}"
        f"{'' if st.mode == 'continuous' else f'/{st.steps_target}'}",
        f"политика={st.policy}  режим={st.mode}  задача={st.task}",
        f"статус={ep}  running={st.running}  скорость={st.sim_speed}x",
        f"падение: {fall}",
        f"drag={'ВКЛ' if st.drag_mode else 'выкл'}",
        f"награда={st.last_reward:.4f}  return={st.episode_return:.4f}",
        f"upright={st.upright:.3f}  высота={st.height:.3f}",
        f"seed={st.seed}  камера={st.camera_preset}",
        f"лог={st.log_path}",
        f"чекпоинт={ckpt}",
        f"{st.props_summary}",
        f"выбран={st.selected_prop_id or '—'}  dirty={st.props_dirty}",
        "",
        "— обход —",
        st.avoid_summary or "задача обхода не выбрана",
        "",
        "— лог (хвост) —",
        st.log_preview or "(пусто)",
        f"файл лога={st.last_log_path or '—'}",
        "",
        "— контракт sim↔real —",
        st.contract_summary or "—",
        "",
        "— наблюдение —",
        st.obs_preview or "—",
        "",
        "— камеры / сенсоры —",
        f"превью={st.preview_camera}"
        f"{' пауза' if st.preview_paused else ''}",
        f"доступны: {st.camera_list or '—'}",
        st.sensors_text or "—",
        "",
        "— политика до/после —",
        st.policy_compare or "ещё не сравнивали",
        "",
        "— эксперимент —",
        st.experiment_summary or (st.experiment_dir or "ещё не запускали"),
        "",
        st.message,
    ]
    return "\n".join(lines)


def _empty_status() -> DemoStatus:
    return DemoStatus(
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
    )


def _add_common_controls(dpg: Any, put: Any, *, embedded: bool = False) -> None:
    """Общие секции панели (русский UI)."""
    dpg.add_text("Сцена / симуляция")
    with dpg.group(horizontal=True):
        dpg.add_button(label="Загрузить сцену", callback=lambda: put("load"))
        dpg.add_button(label="Перезапуск", callback=lambda: put("restart"))
    with dpg.group(horizontal=True):
        dpg.add_button(label="Старт", callback=lambda: put("start"))
        dpg.add_button(label="Пауза", callback=lambda: put("pause"))
        dpg.add_button(label="Шаг", callback=lambda: put("step_once"))

    dpg.add_separator()
    dpg.add_text("Скорость симуляции")
    with dpg.group(horizontal=True):
        dpg.add_button(label="0.25×", callback=lambda: put("set_sim_speed", speed=0.25))
        dpg.add_button(label="1×", callback=lambda: put("set_sim_speed", speed=1.0))
        dpg.add_button(label="2×", callback=lambda: put("set_sim_speed", speed=2.0))

    dpg.add_separator()
    dpg.add_text("Камера вида (viewer / free)")
    with dpg.group(horizontal=True):
        dpg.add_button(
            label="По умолч.",
            callback=lambda: put("set_camera", preset="default"),
        )
        dpg.add_button(label="Спереди", callback=lambda: put("set_camera", preset="front"))
        dpg.add_button(label="Сбоку", callback=lambda: put("set_camera", preset="side"))
        dpg.add_button(label="Сверху", callback=lambda: put("set_camera", preset="top"))

    dpg.add_separator()
    dpg.add_text("Превью sim-камеры (не USB)")
    with dpg.group(horizontal=True):
        dpg.add_button(
            label="Борт вперёд",
            callback=lambda: put("set_preview_camera", name="onboard_front"),
        )
        dpg.add_button(
            label="Борт вниз",
            callback=lambda: put("set_preview_camera", name="onboard_down"),
        )
        dpg.add_button(
            label="Обзор сцены",
            callback=lambda: put("set_preview_camera", name="scene_overview"),
        )
    with dpg.group(horizontal=True):
        dpg.add_button(
            label="Free/пресет",
            callback=lambda: put("set_preview_camera", name="free"),
        )
        dpg.add_button(label="Обновить кадр", callback=lambda: put("refresh_preview"))
        dpg.add_button(
            label="Пауза превью",
            callback=lambda: put("set_preview_paused", paused=True),
        )
        dpg.add_button(
            label="Превью ВКЛ",
            callback=lambda: put("set_preview_paused", paused=False),
        )
    dpg.add_text(
        "Картинка — рендер MuJoCo с бортовой/обзорной камеры сцены. "
        "USB-вебкамера не подключена (для twin важнее sim)."
    )

    dpg.add_separator()
    dpg.add_text("Режим прогона")
    with dpg.group(horizontal=True):
        dpg.add_button(
            label="Непрерывно",
            callback=lambda: put("set_mode", mode="continuous"),
        )
        dpg.add_button(
            label="Шаги",
            callback=lambda: put("set_mode", mode="steps"),
        )
    dpg.add_input_int(
        label="лимит шагов",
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
    dpg.add_text("Задача (MVP)")
    with dpg.group(horizontal=True):
        dpg.add_button(label="нет", callback=lambda: put("set_task", task="none"))
        dpg.add_button(
            label="стойка",
            callback=lambda: put("set_task", task="stand_balance"),
        )
        dpg.add_button(
            label="обход",
            callback=lambda: put("set_task", task="avoid_obstacles"),
        )
    dpg.add_text("Цель обхода (waypoint xy)")
    with dpg.group(horizontal=True):
        dpg.add_input_float(label="goal_x", default_value=2.0, tag="goal_x", width=90)
        dpg.add_input_float(label="goal_y", default_value=0.0, tag="goal_y", width=90)
    dpg.add_button(
        label="Задать цель",
        callback=lambda: put(
            "set_goal",
            x=float(dpg.get_value("goal_x")),
            y=float(dpg.get_value("goal_y")),
        ),
    )

    dpg.add_separator()
    dpg.add_text("Логи")
    dpg.add_input_text(
        label="файл лога",
        default_value="demo_ui_log.txt",
        tag="log_file",
        width=200,
    )
    with dpg.group(horizontal=True):
        dpg.add_button(
            label="Сохранить лог",
            callback=lambda: put("save_log", path=dpg.get_value("log_file")),
        )
        dpg.add_button(label="Копировать лог", callback=lambda: put("copy_log"))
    dpg.add_button(
        label="Путь эксперимента",
        callback=lambda: put("show_experiment_path"),
    )

    dpg.add_separator()
    dpg.add_text("Объекты сцены (физика)")
    with dpg.group(horizontal=True):
        dpg.add_button(label="+ коробка", callback=lambda: put("add_prop", prop_type="box"))
        dpg.add_button(
            label="+ цилиндр",
            callback=lambda: put("add_prop", prop_type="cylinder"),
        )
        dpg.add_button(label="+ сфера", callback=lambda: put("add_prop", prop_type="sphere"))
    dpg.add_input_text(
        label="id объекта",
        default_value="",
        tag="prop_id",
        width=160,
    )
    with dpg.group(horizontal=True):
        dpg.add_button(
            label="Выбрать",
            callback=lambda: put("select_prop", prop_id=dpg.get_value("prop_id")),
        )
        dpg.add_button(label="Удалить", callback=lambda: put("remove_prop"))
    dpg.add_text("Позиция / размер / yaw")
    with dpg.group(horizontal=True):
        dpg.add_input_float(label="x", default_value=1.2, tag="prop_x", width=80)
        dpg.add_input_float(label="y", default_value=0.0, tag="prop_y", width=80)
        dpg.add_input_float(label="z", default_value=0.25, tag="prop_z", width=80)
    with dpg.group(horizontal=True):
        dpg.add_input_float(label="sx", default_value=0.25, tag="prop_sx", width=80)
        dpg.add_input_float(label="sy", default_value=0.25, tag="prop_sy", width=80)
        dpg.add_input_float(label="sz", default_value=0.25, tag="prop_sz", width=80)
    dpg.add_input_float(label="yaw°", default_value=0.0, tag="prop_yaw", width=80)
    dpg.add_button(
        label="Записать позу/размер",
        callback=lambda: put(
            "update_prop",
            x=float(dpg.get_value("prop_x")),
            y=float(dpg.get_value("prop_y")),
            z=float(dpg.get_value("prop_z")),
            sx=float(dpg.get_value("prop_sx")),
            sy=float(dpg.get_value("prop_sy")),
            sz=float(dpg.get_value("prop_sz")),
            yaw_deg=float(dpg.get_value("prop_yaw")),
        ),
    )
    dpg.add_button(
        label="Применить к физике",
        callback=lambda: put("apply_props"),
    )
    dpg.add_input_text(
        label="layout",
        default_value="props_layout.json",
        tag="props_path",
        width=200,
    )
    with dpg.group(horizontal=True):
        dpg.add_button(
            label="Сохранить layout",
            callback=lambda: put("save_props", path=dpg.get_value("props_path")),
        )
        dpg.add_button(
            label="Загрузить layout",
            callback=lambda: put("load_props", path=dpg.get_value("props_path")),
        )
    dpg.add_text("Сдвиг на сцене (mocap, без reload позы)")
    with dpg.group(horizontal=True):
        dpg.add_button(
            label="Сдвиг ВКЛ",
            callback=lambda: put("set_drag_mode", enabled=True),
        )
        dpg.add_button(
            label="Сдвиг ВЫКЛ",
            callback=lambda: put("set_drag_mode", enabled=False),
        )
    with dpg.group(horizontal=True):
        dpg.add_button(label="←", callback=lambda: put("nudge_prop", dx=-0.05))
        dpg.add_button(label="→", callback=lambda: put("nudge_prop", dx=0.05))
        dpg.add_button(label="↑", callback=lambda: put("nudge_prop", dy=0.05))
        dpg.add_button(label="↓", callback=lambda: put("nudge_prop", dy=-0.05))
        dpg.add_button(label="z+", callback=lambda: put("nudge_prop", dz=0.05))
        dpg.add_button(label="z-", callback=lambda: put("nudge_prop", dz=-0.05))
    dpg.add_button(
        label="Синхронизировать сцену",
        callback=lambda: put("nudge_prop", dx=0.0, dy=0.0, dz=0.0, apply=True),
    )
    dpg.add_text(
        "1) Добавить объект → «Применить к физике» (один раз).\n"
        "2) Native viewer: двойной клик по объекту, Ctrl+ПКМ тянуть.\n"
        "3) Embedded: «Сдвиг ВКЛ» и тянуть мышью по кадру.\n"
        "4) Стрелки ←→↑↓ двигают сразу. Reload только для размера/добавления."
    )

    dpg.add_separator()
    dpg.add_text("Политика")
    with dpg.group(horizontal=True):
        dpg.add_button(label="нули", callback=lambda: put("set_policy", policy="zeros"))
        dpg.add_button(label="hold", callback=lambda: put("set_policy", policy="hold"))
        dpg.add_button(label="stand", callback=lambda: put("set_policy", policy="stand"))
        dpg.add_button(label="goto", callback=lambda: put("set_policy", policy="goto"))
        dpg.add_button(label="mlp", callback=lambda: put("set_policy", policy="mlp"))
        dpg.add_button(
            label="ручная",
            callback=lambda: put("set_policy", policy="manual"),
        )
    dpg.add_input_text(
        label="чекпоинт",
        default_value="stand_balance_policy.npz",
        tag="ckpt_path",
        width=220,
    )
    dpg.add_button(
        label="Загрузить чекпоинт",
        callback=lambda: put("load_checkpoint", path=dpg.get_value("ckpt_path")),
    )
    with dpg.group(horizontal=True):
        dpg.add_button(
            label="До (база)",
            callback=lambda: put("capture_before"),
        )
        dpg.add_button(
            label="После (политика)",
            callback=lambda: put("run_after"),
        )
    dpg.add_button(
        label="Обучить обход (CPU)",
        callback=lambda: put(
            "train_avoid",
            out=dpg.get_value("ckpt_path") or "avoid_obstacles_policy.npz",
        ),
    )
    dpg.add_text(
        "Обход: обучить → До (база) → загрузить чекпоинт → После (политика)."
    )

    dpg.add_separator()
    dpg.add_text("Слайдеры суставов (группа → цели ctrl)")
    with dpg.group(horizontal=True):
        for gname, label in (
            ("left_leg", "нога L"),
            ("right_leg", "нога R"),
            ("waist", "талия"),
            ("left_arm", "рука L"),
            ("right_arm", "рука R"),
        ):
            dpg.add_button(
                label=label,
                callback=lambda s=gname: put("set_joint_group", group=s),
            )
    # До 7 слайдеров на группу; индексы обновляются командой sync из статуса.
    for i in range(7):
        dpg.add_slider_float(
            label=f"сустав[{i}]",
            default_value=0.0,
            min_value=-1.0,
            max_value=1.0,
            tag=f"joint_slider_{i}",
            width=180,
            callback=lambda sender, app_data, user_data=i: put(
                "set_joint_slider",
                slot=user_data,
                value=float(app_data),
            ),
        )
    dpg.add_button(
        label="Применить цели (пауза/ручная)",
        callback=lambda: put("apply_manual"),
    )

    dpg.add_separator()
    dpg.add_text("Эксперимент (props+цель+seed→отчёт+график+видео)")
    dpg.add_input_int(label="seed", default_value=0, tag="exp_seed", width=100)
    dpg.add_input_text(
        label="папка",
        default_value="experiment_out",
        tag="exp_dir",
        width=200,
    )
    dpg.add_button(
        label="Запустить эксперимент",
        callback=lambda: put(
            "run_experiment",
            out_dir=dpg.get_value("exp_dir"),
            seed=int(dpg.get_value("exp_seed")),
            checkpoint=dpg.get_value("ckpt_path"),
            steps_target=int(dpg.get_value("steps_target")),
        ),
    )
    dpg.add_button(
        label="Записать видео эпизода",
        callback=lambda: put(
            "record_video",
            path=str(Path(dpg.get_value("exp_dir") or "experiment_out") / "episode.gif"),
        ),
    )
    dpg.add_text(
        "Эксперимент пишет config/metrics/summary, twin-отчёт, "
        "trajectory_vs_goal.svg и episode.gif. Зелёный маркер на сцене — цель."
    )

    dpg.add_separator()
    dpg.add_text("Журнал RunLog")
    dpg.add_input_text(
        label="путь",
        default_value="demo_run.npz",
        tag="log_path",
        width=220,
    )
    with dpg.group(horizontal=True):
        dpg.add_button(
            label="Сохранить NPZ",
            callback=lambda: put("save", path=dpg.get_value("log_path")),
        )
        dpg.add_button(
            label="Replay",
            callback=lambda: put("replay", path=dpg.get_value("log_path")),
        )
        if not embedded:
            dpg.add_button(
                label="Сравнить replay",
                callback=lambda: put("compare", path=dpg.get_value("log_path")),
            )
    if embedded:
        dpg.add_button(
            label="Сравнить replay",
            callback=lambda: put("compare", path=dpg.get_value("log_path")),
        )

    dpg.add_separator()
    dpg.add_text("Статус")
    dpg.add_text(_status_lines(_empty_status()), tag="status_text")


def run_companion_panel(cmd_q: Queue, status_q: Queue) -> None:
    """Отдельный процесс: кнопки → cmd_q, статус ← status_q (+ превью кадра)."""
    import dearpygui.dearpygui as dpg

    prev_w, prev_h = 320, 240
    latest = {
        "text": "ожидание viewer…",
        "group": "left_leg",
        "sensors": "сенсоры: ожидание…",
    }
    texture_data = np.zeros((prev_h, prev_w, 4), dtype=np.float32)

    def put(cmd: str, **payload: Any) -> None:
        cmd_q.put({"cmd": cmd, **payload})

    def refresh_status() -> None:
        try:
            while True:
                st = status_q.get_nowait()
                if isinstance(st, DemoStatus):
                    latest["text"] = _status_lines(st)
                    latest["group"] = st.joint_group
                    latest["sensors"] = st.sensors_text or latest["sensors"]
                elif isinstance(st, dict):
                    if "text" in st:
                        latest["text"] = str(st["text"])
                    if st.get("cmd") == "preview_frame":
                        rgb = st.get("rgb")
                        if rgb is not None:
                            arr = np.asarray(rgb, dtype=np.float32)
                            if arr.ndim == 3 and arr.shape[2] >= 3:
                                h = min(prev_h, arr.shape[0])
                                w = min(prev_w, arr.shape[1])
                                texture_data[:h, :w, :3] = arr[:h, :w, :3] / 255.0
                                texture_data[..., 3] = 1.0
                                if dpg.does_item_exist("preview_tex"):
                                    dpg.set_value("preview_tex", texture_data)
        except Exception:
            pass
        if dpg.does_item_exist("status_text"):
            dpg.set_value("status_text", latest["text"])
        if dpg.does_item_exist("sensors_text"):
            dpg.set_value("sensors_text", latest["sensors"])

    dpg.create_context()
    _bind_cyrillic_font(dpg)
    with dpg.texture_registry():
        dpg.add_raw_texture(
            prev_w,
            prev_h,
            texture_data,
            format=dpg.mvFormat_Float_rgba,
            tag="preview_tex",
        )
    dpg.create_viewport(title="Управление демо G1", width=480, height=980)
    with dpg.window(label="G1 29 DOF", tag="root", width=460, height=960):
        with dpg.child_window(width=440, height=940):
            dpg.add_text("Превью sim-камеры")
            dpg.add_image("preview_tex")
            dpg.add_separator()
            _add_common_controls(dpg, put, embedded=False)
            dpg.add_separator()
            dpg.add_text("Данные сенсоров")
            dpg.add_text("сенсоры: ожидание…", tag="sensors_text", wrap=420)
            dpg.add_separator()
            dpg.add_text(
                "Клавиши viewer: Пробел Старт/Пауза | R Перезапуск | S Сохранить | "
                "L Replay | M Сравнить | . Шаг | C Непрерывно"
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

    init_policy = "zeros" if policy in ("mlp", "manual") else policy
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
    apply_camera_preset(cam, ctrl.camera_preset)

    texture_data = np.zeros((img_h, img_w, 4), dtype=np.float32)
    prev_w, prev_h = 320, 240
    preview_tex = np.zeros((prev_h, prev_w, 4), dtype=np.float32)

    def sync_texture() -> None:
        assert ctrl.data is not None
        renderer.update_scene(ctrl.data, camera=cam)
        rgb = renderer.render()
        texture_data[..., :3] = rgb.astype(np.float32) / 255.0
        texture_data[..., 3] = 1.0
        if dpg.does_item_exist("scene_tex"):
            dpg.set_value("scene_tex", texture_data)
        if not ctrl.preview_paused:
            prev = ctrl.refresh_camera_preview(width=prev_w, height=prev_h)
            if prev is not None and dpg.does_item_exist("preview_tex"):
                h = min(prev_h, prev.shape[0])
                w = min(prev_w, prev.shape[1])
                preview_tex[:h, :w, :3] = prev[:h, :w, :3].astype(np.float32) / 255.0
                preview_tex[..., 3] = 1.0
                dpg.set_value("preview_tex", preview_tex)

    def refresh_labels() -> None:
        st = ctrl.status()
        if dpg.does_item_exist("status_text"):
            dpg.set_value("status_text", _status_lines(st))
        if dpg.does_item_exist("sensors_text"):
            dpg.set_value("sensors_text", st.sensors_text or "—")

    def dispatch(cmd: str, **payload: Any) -> None:
        nonlocal renderer
        if cmd == "load":
            ctrl.load()
            assert ctrl.model is not None
            renderer = mujoco.Renderer(ctrl.model, height=img_h, width=img_w)
        elif cmd in ("restart", "reset"):
            ctrl.restart()
        elif cmd == "start":
            ctrl.start()
        elif cmd == "pause":
            ctrl.pause()
        elif cmd == "step_once":
            ctrl.step_once()
        elif cmd == "set_mode":
            ctrl.set_mode(payload.get("mode", ctrl.mode), steps_target=payload.get("steps_target"))
        elif cmd == "set_policy":
            ctrl.set_policy(payload.get("policy", ctrl.policy))
        elif cmd == "set_task":
            ctrl.set_task(payload.get("task", ctrl.task_name))
        elif cmd == "set_goal":
            ctrl.set_goal(float(payload.get("x", 2.0)), float(payload.get("y", 0.0)))
        elif cmd == "nudge_prop":
            ctrl.nudge_prop(
                float(payload.get("dx", 0.0)),
                float(payload.get("dy", 0.0)),
                float(payload.get("dz", 0.0)),
                apply=bool(payload.get("apply", False)),
            )
            if payload.get("apply"):
                assert ctrl.model is not None
                renderer = mujoco.Renderer(ctrl.model, height=img_h, width=img_w)
        elif cmd == "set_drag_mode":
            ctrl.set_drag_mode(bool(payload.get("enabled", False)))
        elif cmd == "place_prop_xy":
            ctrl.place_prop_xy(
                float(payload.get("x", 0.0)),
                float(payload.get("y", 0.0)),
                apply=bool(payload.get("apply", False)),
            )
            if payload.get("apply"):
                assert ctrl.model is not None
                renderer = mujoco.Renderer(ctrl.model, height=img_h, width=img_w)
        elif cmd == "save_log":
            ctrl.save_log(payload.get("path"))
        elif cmd == "copy_log":
            ctrl.copy_log()
        elif cmd == "show_experiment_path":
            path = ctrl.last_experiment_dir or "(ещё не запускали)"
            ctrl.message = f"experiment_dir={path}"
            ctrl._push_log(ctrl.message)
        elif cmd == "load_checkpoint":
            path = payload.get("path")
            if path:
                ctrl.load_checkpoint(path)
        elif cmd == "save":
            path = payload.get("path")
            if path:
                ctrl.log_path = Path(path)
            ctrl.save_runlog()
        elif cmd == "replay":
            ctrl.replay_file(payload.get("path"), apply_now=False)
        elif cmd == "compare":
            ctrl.compare_replay(payload.get("path"))
        elif cmd == "set_sim_speed":
            ctrl.set_sim_speed(float(payload.get("speed", 1.0)))
        elif cmd == "set_camera":
            preset = payload.get("preset", "default")
            ctrl.set_camera_preset(preset)
            apply_camera_preset(cam, preset)
        elif cmd == "set_preview_camera":
            ctrl.set_preview_camera(str(payload.get("name", "onboard_front")))
        elif cmd == "set_preview_paused":
            ctrl.set_preview_paused(bool(payload.get("paused", False)))
        elif cmd == "refresh_preview":
            ctrl.refresh_camera_preview()
        elif cmd == "set_joint_group":
            ctrl.set_joint_group(str(payload.get("group", "left_leg")))
        elif cmd == "set_joint_slider":
            slot = int(payload.get("slot", 0))
            start, end = JOINT_GROUPS[ctrl.joint_group]
            idx = start + slot
            if idx < end:
                ctrl.set_joint_target(idx, float(payload.get("value", 0.0)))
        elif cmd == "apply_manual":
            ctrl.apply_manual_targets()
        elif cmd == "capture_before":
            ctrl.capture_before_eval()
        elif cmd == "run_after":
            ctrl.run_after_policy_eval()
        elif cmd == "train_avoid":
            ctrl.train_avoid_checkpoint(
                out=payload.get("out", "avoid_obstacles_policy.npz"),
                steps=int(payload.get("steps", 400)),
            )
        elif cmd == "record_video":
            ctrl.record_episode_video(
                payload.get("path", "episode.gif"),
                max_steps=int(payload.get("max_steps", 200)),
            )
        elif cmd == "run_experiment":
            ctrl.set_seed(int(payload.get("seed", 0)))
            if payload.get("steps_target") is not None:
                ctrl.set_mode("steps", steps_target=int(payload["steps_target"]))
            ckpt = payload.get("checkpoint")
            ctrl.run_experiment(
                out_dir=payload.get("out_dir", "experiment_out"),
                checkpoint=ckpt if ckpt else None,
            )
        elif cmd == "add_prop":
            ctrl.add_prop(payload.get("prop_type", "box"))
        elif cmd == "remove_prop":
            ctrl.remove_selected_prop()
        elif cmd == "select_prop":
            ctrl.select_prop(str(payload.get("prop_id", "")))
        elif cmd == "update_prop":
            ctrl.update_selected_prop(
                x=payload.get("x"),
                y=payload.get("y"),
                z=payload.get("z"),
                sx=payload.get("sx"),
                sy=payload.get("sy"),
                sz=payload.get("sz"),
                yaw_deg=payload.get("yaw_deg"),
            )
        elif cmd == "apply_props":
            ctrl.apply_props()
            assert ctrl.model is not None
            renderer = mujoco.Renderer(ctrl.model, height=img_h, width=img_w)
        elif cmd == "save_props":
            ctrl.save_props(payload.get("path"))
        elif cmd == "load_props":
            ctrl.load_props(payload.get("path"))
            assert ctrl.model is not None
            renderer = mujoco.Renderer(ctrl.model, height=img_h, width=img_w)
        refresh_labels()
        sync_texture()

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
        dpg.add_raw_texture(
            prev_w,
            prev_h,
            preview_tex,
            format=dpg.mvFormat_Float_rgba,
            tag="preview_tex",
        )

    drag_state = {"down": False}

    def _floor_xy_from_mouse() -> tuple[float, float] | None:
        if not dpg.does_item_exist("scene_image"):
            return None
        try:
            mx, my = dpg.get_mouse_pos(local=False)
            ix, iy = dpg.get_item_rect_min("scene_image")
            iw, ih = dpg.get_item_rect_size("scene_image")
            if iw <= 1 or ih <= 1:
                return None
            u = (mx - ix) / iw
            v = (my - iy) / ih
            if not (0.0 <= u <= 1.0 and 0.0 <= v <= 1.0):
                return None
            # Грубая проекция на пол вокруг lookat камеры.
            span = float(cam.distance) * 0.9
            x = float(cam.lookat[0]) + (u - 0.5) * span
            y = float(cam.lookat[1]) + (0.5 - v) * span
            return x, y
        except Exception:
            return None

    def on_scene_mouse_down() -> None:
        if not ctrl.drag_mode:
            return
        drag_state["down"] = True
        xy = _floor_xy_from_mouse()
        if xy is not None:
            ctrl.place_prop_xy(xy[0], xy[1], apply=False)
            refresh_labels()

    def on_scene_mouse_release() -> None:
        if not drag_state["down"]:
            return
        drag_state["down"] = False
        # Поза уже в mocap; reload только если layout dirty (размер/добавление).
        if ctrl.drag_mode and ctrl.props_dirty:
            ctrl.apply_props()
            nonlocal renderer
            assert ctrl.model is not None
            renderer = mujoco.Renderer(ctrl.model, height=img_h, width=img_w)
        refresh_labels()
        sync_texture()

    def on_scene_mouse_drag() -> None:
        if not (ctrl.drag_mode and drag_state["down"]):
            return
        xy = _floor_xy_from_mouse()
        if xy is not None:
            ctrl.place_prop_xy(xy[0], xy[1], apply=False)
            refresh_labels()
            sync_texture()

    dpg.create_viewport(title="Визуальное демо G1", width=img_w + 420, height=max(img_h + 40, 980))
    with dpg.window(label="Визуальное демо G1", tag="root"):
        with dpg.group(horizontal=True):
            with dpg.group():
                dpg.add_image("scene_tex", tag="scene_image")
                dpg.add_text("Превью sim-камеры (бортовая / обзор)")
                dpg.add_image("preview_tex", tag="preview_image")
            with dpg.child_window(width=400, height=max(img_h, 920)):
                dpg.add_text("Демо G1 29 DOF")
                _add_common_controls(dpg, dispatch, embedded=True)
                dpg.add_separator()
                dpg.add_text("Данные сенсоров")
                dpg.add_text("—", tag="sensors_text", wrap=380)

    with dpg.handler_registry():
        dpg.add_mouse_click_handler(callback=lambda: on_scene_mouse_down())
        dpg.add_mouse_release_handler(callback=lambda: on_scene_mouse_release())
        dpg.add_mouse_drag_handler(callback=lambda: on_scene_mouse_drag())

    dpg.setup_dearpygui()
    dpg.show_viewport()
    dpg.set_primary_window("root", True)
    sync_texture()
    refresh_labels()

    last = time.time()
    while dpg.is_dearpygui_running():
        now = time.time()
        if ctrl.model is not None and ctrl.running:
            dt = float(ctrl.model.opt.timestep) / max(ctrl.sim_speed, 1e-6)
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
