"""Панель управления на dearpygui (кнопки + статус), интерфейс на русском.

Может работать:
- companion: шлёт команды в Queue (рядом с mujoco.viewer);
- embedded: рисует offscreen-кадр MuJoCo внутри окна.

Layout: отдельные группы верхнего уровня (Симуляция / Задача / Политика /
Суставы / Объекты / Камера / Сенсоры / Логи), короткие RU-подписи,
подсказки в tooltip, синхронизация полей формы из DemoStatus.
"""

from __future__ import annotations

import time
from multiprocessing import Queue
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from g1_demo.camera import apply_camera_preset
from g1_demo.controller import (
    JOINT_GROUPS,
    JOINT_SLIDER_SLOTS,
    DemoController,
    DemoStatus,
)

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

_TASK_LABELS = {
    "none": "нет",
    "stand_balance": "стойка",
    "avoid_obstacles": "обход",
}

_POLICY_LABELS = {
    "zeros": "нули",
    "hold": "hold",
    "mlp": "mlp",
    "manual": "ручная",
    "stand": "стойка",
    "goto": "к цели",
    "walk": "ходьба",
    "jump": "разминка",
}

# Ритм панели: ширина полей и отступ между блоками.
_FIELD_W = 160
_SLIDER_W = 168
_GAP = 8
_PANEL_W = 388
_BTN = 72
_BTN_SM = 56


def _bind_cyrillic_font(dpg: Any) -> None:
    """Подключить TTF с кириллицей как default font, если файл найден."""
    for path in _CYRILLIC_FONT_CANDIDATES:
        if not path.is_file():
            continue
        with dpg.font_registry():
            with dpg.font(str(path), 15) as font:
                dpg.bind_font(font)
        return


def _apply_panel_theme(dpg: Any) -> None:
    """Спокойная графитовая тема: песочный акцент, без purple/glow."""
    with dpg.theme() as theme:
        with dpg.theme_component(dpg.mvAll):
            dpg.add_theme_color(dpg.mvThemeCol_WindowBg, (22, 24, 26, 255))
            dpg.add_theme_color(dpg.mvThemeCol_ChildBg, (22, 24, 26, 255))
            dpg.add_theme_color(dpg.mvThemeCol_PopupBg, (30, 32, 34, 255))
            dpg.add_theme_color(dpg.mvThemeCol_Border, (52, 56, 60, 255))
            dpg.add_theme_color(dpg.mvThemeCol_FrameBg, (36, 39, 42, 255))
            dpg.add_theme_color(dpg.mvThemeCol_FrameBgHovered, (46, 50, 54, 255))
            dpg.add_theme_color(dpg.mvThemeCol_FrameBgActive, (54, 58, 62, 255))
            dpg.add_theme_color(dpg.mvThemeCol_TitleBg, (26, 28, 30, 255))
            dpg.add_theme_color(dpg.mvThemeCol_TitleBgActive, (34, 36, 38, 255))
            dpg.add_theme_color(dpg.mvThemeCol_Button, (42, 46, 50, 255))
            dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (60, 66, 70, 255))
            dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, (76, 84, 88, 255))
            dpg.add_theme_color(dpg.mvThemeCol_Header, (40, 46, 50, 255))
            dpg.add_theme_color(dpg.mvThemeCol_HeaderHovered, (52, 60, 64, 255))
            dpg.add_theme_color(dpg.mvThemeCol_HeaderActive, (66, 76, 80, 255))
            dpg.add_theme_color(dpg.mvThemeCol_Text, (226, 224, 220, 255))
            dpg.add_theme_color(dpg.mvThemeCol_TextDisabled, (132, 130, 126, 255))
            dpg.add_theme_color(dpg.mvThemeCol_Separator, (52, 56, 60, 255))
            dpg.add_theme_color(dpg.mvThemeCol_CheckMark, (188, 160, 104, 255))
            dpg.add_theme_color(dpg.mvThemeCol_SliderGrab, (160, 140, 100, 255))
            dpg.add_theme_color(dpg.mvThemeCol_SliderGrabActive, (188, 160, 104, 255))
            dpg.add_theme_color(dpg.mvThemeCol_ScrollbarBg, (22, 24, 26, 255))
            dpg.add_theme_color(dpg.mvThemeCol_ScrollbarGrab, (68, 72, 76, 255))
            dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 3)
            dpg.add_theme_style(dpg.mvStyleVar_WindowRounding, 4)
            dpg.add_theme_style(dpg.mvStyleVar_ChildRounding, 3)
            dpg.add_theme_style(dpg.mvStyleVar_FramePadding, 6, 4)
            dpg.add_theme_style(dpg.mvStyleVar_ItemSpacing, 7, 6)
            dpg.add_theme_style(dpg.mvStyleVar_IndentSpacing, 12)
            dpg.add_theme_style(dpg.mvStyleVar_ScrollbarSize, 11)
    dpg.bind_theme(theme)


def _tip(dpg: Any, parent: Any, text: str) -> None:
    """Короткий tooltip вместо длинного лейбла на панели."""
    with dpg.tooltip(parent):
        dpg.add_text(text, wrap=280)


def _gap(dpg: Any) -> None:
    dpg.add_spacer(height=_GAP)


def _subhead(dpg: Any, title: str) -> None:
    dpg.add_text(title, color=(160, 156, 148, 255))


def _section(dpg: Any, label: str, *, open_: bool) -> Any:
    return dpg.collapsing_header(label=label, default_open=open_)


def _status_summary(st: DemoStatus) -> str:
    """Компактная строка статуса — всегда на виду."""
    ep = _STATUS_LABELS.get(st.episode_status, st.episode_status)
    task = _TASK_LABELS.get(st.task, st.task)
    pol = _POLICY_LABELS.get(st.policy, st.policy)
    steps = f"{st.steps_done}"
    if st.mode != "continuous":
        steps = f"{st.steps_done}/{st.steps_target}"
    return (
        f"{ep} · t={st.time:.2f} · шаги {steps} · {st.sim_speed}×\n"
        f"задача={task} · политика={pol} · upright={st.upright:.2f}\n"
        f"{st.message or '—'}"
    )


def _status_lines(st: DemoStatus) -> str:
    ckpt = st.checkpoint_path or "—"
    ep = _STATUS_LABELS.get(st.episode_status, st.episode_status)
    fall = "ДА — ПАДЕНИЕ" if st.fallen else "нет"
    task = _TASK_LABELS.get(st.task, st.task)
    pol = _POLICY_LABELS.get(st.policy, st.policy)
    lines = [
        f"nq={st.nq}  nv={st.nv}  nu={st.nu}",
        f"время={st.time:.4f}  шаги={st.steps_done}"
        f"{'' if st.mode == 'continuous' else f'/{st.steps_target}'}",
        f"политика={pol} ({st.policy})  режим={st.mode}  задача={task}",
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


def _add_simulation_section(dpg: Any, put: Any) -> None:
    with _section(dpg, "1 · Симуляция", open_=True):
        with dpg.group(horizontal=True):
            b = dpg.add_button(label="Загрузить", callback=lambda: put("load"), width=88)
            _tip(dpg, b, "Загрузить сцену MuJoCo")
            dpg.add_button(label="Перезапуск", callback=lambda: put("restart"), width=96)
        with dpg.group(horizontal=True):
            dpg.add_button(label="Старт", callback=lambda: put("start"), width=_BTN)
            dpg.add_button(label="Пауза", callback=lambda: put("pause"), width=_BTN)
            dpg.add_button(label="Шаг", callback=lambda: put("step_once"), width=_BTN)

        _gap(dpg)
        _subhead(dpg, "Скорость")
        with dpg.group(horizontal=True):
            dpg.add_button(
                label="0.25×",
                callback=lambda: put("set_sim_speed", speed=0.25),
                width=64,
            )
            dpg.add_button(
                label="1×",
                callback=lambda: put("set_sim_speed", speed=1.0),
                width=48,
            )
            dpg.add_button(
                label="2×",
                callback=lambda: put("set_sim_speed", speed=2.0),
                width=48,
            )

        _gap(dpg)
        _subhead(dpg, "Режим")
        with dpg.group(horizontal=True):
            dpg.add_button(
                label="Непрерывно",
                callback=lambda: put("set_mode", mode="continuous"),
                width=100,
            )
            dpg.add_button(
                label="Шаги",
                callback=lambda: put("set_mode", mode="steps"),
                width=_BTN,
            )
        with dpg.group(horizontal=True):
            dpg.add_text("лимит")
            dpg.add_input_int(
                label="##steps_target",
                default_value=100,
                min_value=0,
                max_value=1_000_000,
                tag="steps_target",
                width=100,
                callback=lambda: put(
                    "set_mode",
                    mode="steps",
                    steps_target=int(dpg.get_value("steps_target")),
                ),
            )


def _add_task_section(dpg: Any, put: Any) -> None:
    with _section(dpg, "2 · Задача", open_=True):
        with dpg.group(horizontal=True):
            dpg.add_button(
                label="нет",
                callback=lambda: put("set_task", task="none"),
                width=_BTN_SM,
            )
            dpg.add_button(
                label="стойка",
                callback=lambda: put("set_task", task="stand_balance"),
                width=_BTN,
            )
            b_avoid = dpg.add_button(
                label="обход",
                callback=lambda: put("set_task", task="avoid_obstacles"),
                width=_BTN,
            )
            _tip(
                dpg,
                b_avoid,
                "Задача=обход + политика=к цели (Unitree walk) и авто-Старт. "
                "Пустой layout → дефолт box + зелёная цель.",
            )

        _gap(dpg)
        _subhead(dpg, "Цель обхода (XY)")
        with dpg.group(horizontal=True):
            dpg.add_text("x")
            dpg.add_input_float(label="##goal_x", default_value=2.0, tag="goal_x", width=70)
            dpg.add_text("y")
            dpg.add_input_float(label="##goal_y", default_value=0.0, tag="goal_y", width=70)
            dpg.add_button(
                label="Задать",
                callback=lambda: put(
                    "set_goal",
                    x=float(dpg.get_value("goal_x")),
                    y=float(dpg.get_value("goal_y")),
                ),
                width=_BTN,
            )


def _add_policy_section(dpg: Any, put: Any) -> None:
    with _section(dpg, "3 · Политика", open_=True):
        _subhead(dpg, "Локомоция (ONNX)")
        with dpg.group(horizontal=True):
            dpg.add_button(
                label="стойка",
                callback=lambda: put("set_policy", policy="stand"),
                width=_BTN,
            )
            dpg.add_button(
                label="ходьба",
                callback=lambda: put("set_policy", policy="walk"),
                width=_BTN,
            )
            b_jacks = dpg.add_button(
                label="разминка",
                callback=lambda: put("set_policy", policy="jump"),
                width=88,
            )
            _tip(
                dpg,
                b_jacks,
                "Jumping jacks на месте — не вертикальный прыжок.",
            )
        with dpg.group(horizontal=True):
            b_goto = dpg.add_button(
                label="к цели",
                callback=lambda: put("set_policy", policy="goto"),
                width=_BTN,
            )
            _tip(dpg, b_goto, "Walk ONNX к goal XY (без смены задачи на обход)")

        _gap(dpg)
        _subhead(dpg, "Базовые")
        with dpg.group(horizontal=True):
            dpg.add_button(
                label="нули",
                callback=lambda: put("set_policy", policy="zeros"),
                width=_BTN_SM,
            )
            dpg.add_button(
                label="hold",
                callback=lambda: put("set_policy", policy="hold"),
                width=_BTN_SM,
            )
            dpg.add_button(
                label="mlp",
                callback=lambda: put("set_policy", policy="mlp"),
                width=_BTN_SM,
            )
            dpg.add_button(
                label="ручная",
                callback=lambda: put("set_policy", policy="manual"),
                width=_BTN,
            )

        _gap(dpg)
        _subhead(dpg, "Чекпоинт MLP")
        with dpg.group(horizontal=True):
            dpg.add_text("ckpt")
            dpg.add_input_text(
                label="##ckpt_path",
                default_value="stand_balance_policy.npz",
                tag="ckpt_path",
                width=220,
            )
        with dpg.group(horizontal=True):
            dpg.add_button(
                label="Загрузить",
                callback=lambda: put("load_checkpoint", path=dpg.get_value("ckpt_path")),
                width=96,
            )
            b_train = dpg.add_button(
                label="Обучить обход",
                callback=lambda: put(
                    "train_avoid",
                    out=dpg.get_value("ckpt_path") or "avoid_obstacles_policy.npz",
                ),
                width=120,
            )
            _tip(dpg, b_train, "Короткое CPU-обучение → ckpt → mlp")
        with dpg.group(horizontal=True):
            dpg.add_button(
                label="До",
                callback=lambda: put("capture_before"),
                width=_BTN_SM,
            )
            dpg.add_button(
                label="После",
                callback=lambda: put("run_after"),
                width=_BTN,
            )


def _add_joints_section(dpg: Any, put: Any) -> None:
    with _section(dpg, "4 · Суставы", open_=False):
        _subhead(dpg, "Группа")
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
                    width=64,
                )
        dpg.add_text("группа: left_leg", tag="joint_group_label", color=(160, 156, 148, 255))
        for i in range(JOINT_SLIDER_SLOTS):
            with dpg.group(horizontal=True):
                # tag на тексте — для смены подписи при смене группы суставов.
                dpg.add_text(f"j{i}", tag=f"joint_label_{i}")
                dpg.add_slider_float(
                    label=f"##joint_slider_{i}",
                    default_value=0.0,
                    min_value=-1.2,
                    max_value=1.2,
                    tag=f"joint_slider_{i}",
                    width=_SLIDER_W,
                    callback=lambda sender, app_data, user_data=i: put(
                        "set_joint_slider",
                        slot=user_data,
                        value=float(app_data),
                    ),
                )
        b_apply = dpg.add_button(
            label="Применить цели",
            callback=lambda: put("apply_manual"),
            width=140,
        )
        _tip(
            dpg,
            b_apply,
            "Цели слайдеров → qpos PD (политика=ручная) и авто-Старт.",
        )


def _add_props_section(dpg: Any, put: Any) -> None:
    with _section(dpg, "5 · Объекты сцены", open_=False):
        with dpg.group(horizontal=True):
            dpg.add_button(
                label="+ коробка",
                callback=lambda: put("add_prop", prop_type="box"),
                width=88,
            )
            dpg.add_button(
                label="+ цилиндр",
                callback=lambda: put("add_prop", prop_type="cylinder"),
                width=96,
            )
            dpg.add_button(
                label="+ сфера",
                callback=lambda: put("add_prop", prop_type="sphere"),
                width=80,
            )
        with dpg.group(horizontal=True):
            dpg.add_text("id")
            dpg.add_input_text(
                label="##prop_id",
                default_value="",
                tag="prop_id",
                width=_FIELD_W,
            )
        with dpg.group(horizontal=True):
            dpg.add_button(
                label="Выбрать",
                callback=lambda: put("select_prop", prop_id=dpg.get_value("prop_id")),
                width=80,
            )
            dpg.add_button(label="Удалить", callback=lambda: put("remove_prop"), width=80)

        _gap(dpg)
        _subhead(dpg, "Поза / размер")
        with dpg.group(horizontal=True):
            dpg.add_text("xyz")
            dpg.add_input_float(label="##prop_x", default_value=1.2, tag="prop_x", width=60)
            dpg.add_input_float(label="##prop_y", default_value=0.0, tag="prop_y", width=60)
            dpg.add_input_float(label="##prop_z", default_value=0.25, tag="prop_z", width=60)
        with dpg.group(horizontal=True):
            dpg.add_text("size")
            dpg.add_input_float(label="##prop_sx", default_value=0.25, tag="prop_sx", width=60)
            dpg.add_input_float(label="##prop_sy", default_value=0.25, tag="prop_sy", width=60)
            dpg.add_input_float(label="##prop_sz", default_value=0.25, tag="prop_sz", width=60)
        with dpg.group(horizontal=True):
            dpg.add_text("yaw°")
            dpg.add_input_float(label="##prop_yaw", default_value=0.0, tag="prop_yaw", width=70)
        with dpg.group(horizontal=True):
            b_pose = dpg.add_button(
                label="Записать",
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
                width=88,
            )
            _tip(dpg, b_pose, "Записать позу и размер выбранного объекта")
            b_phys = dpg.add_button(
                label="В физику",
                callback=lambda: put("apply_props"),
                width=88,
            )
            _tip(dpg, b_phys, "Применить объекты к физике (reload MJCF)")

        with dpg.group(horizontal=True):
            dpg.add_text("layout")
            dpg.add_input_text(
                label="##props_path",
                default_value="props_layout.json",
                tag="props_path",
                width=_FIELD_W,
            )
        with dpg.group(horizontal=True):
            dpg.add_button(
                label="Сохранить",
                callback=lambda: put("save_props", path=dpg.get_value("props_path")),
                width=88,
            )
            dpg.add_button(
                label="Загрузить",
                callback=lambda: put("load_props", path=dpg.get_value("props_path")),
                width=88,
            )

        _gap(dpg)
        _subhead(dpg, "Сдвиг")
        with dpg.group(horizontal=True):
            b_on = dpg.add_button(
                label="Сдвиг ВКЛ",
                callback=lambda: put("set_drag_mode", enabled=True),
                width=96,
            )
            _tip(
                dpg,
                b_on,
                "Пауза физики / freeze. Native: Ctrl+ПКМ. Embedded: тянуть по кадру.",
            )
            dpg.add_button(
                label="Сдвиг ВЫКЛ",
                callback=lambda: put("set_drag_mode", enabled=False),
                width=100,
            )
        with dpg.group(horizontal=True):
            dpg.add_button(label="←", callback=lambda: put("nudge_prop", dx=-0.05), width=36)
            dpg.add_button(label="→", callback=lambda: put("nudge_prop", dx=0.05), width=36)
            dpg.add_button(label="↑", callback=lambda: put("nudge_prop", dy=0.05), width=36)
            dpg.add_button(label="↓", callback=lambda: put("nudge_prop", dy=-0.05), width=36)
            dpg.add_button(label="z+", callback=lambda: put("nudge_prop", dz=0.05), width=36)
            dpg.add_button(label="z−", callback=lambda: put("nudge_prop", dz=-0.05), width=36)
        b_sync = dpg.add_button(
            label="Синхронизировать",
            callback=lambda: put("nudge_prop", dx=0.0, dy=0.0, dz=0.0, apply=True),
            width=140,
        )
        _tip(
            dpg,
            b_sync,
            "1) Добавить → «В физику». 2) Сдвиг ВКЛ + стрелки / мышь.",
        )


def _add_camera_section(dpg: Any, put: Any) -> None:
    with _section(dpg, "6 · Камера", open_=True):
        _subhead(dpg, "Вид сцены")
        with dpg.group(horizontal=True):
            dpg.add_button(
                label="По умолч.",
                callback=lambda: put("set_camera", preset="default"),
                width=80,
            )
            dpg.add_button(
                label="Спереди",
                callback=lambda: put("set_camera", preset="front"),
                width=_BTN,
            )
            dpg.add_button(
                label="Сбоку",
                callback=lambda: put("set_camera", preset="side"),
                width=_BTN_SM,
            )
            dpg.add_button(
                label="Сверху",
                callback=lambda: put("set_camera", preset="top"),
                width=_BTN,
            )

        _gap(dpg)
        _subhead(dpg, "Превью бортовых")
        with dpg.group(horizontal=True):
            b1 = dpg.add_button(
                label="Вперёд",
                callback=lambda: put("set_preview_camera", name="onboard_front"),
                width=_BTN,
            )
            _tip(dpg, b1, "Бортовая камера вперёд (рендер MuJoCo, не USB)")
            dpg.add_button(
                label="Вниз",
                callback=lambda: put("set_preview_camera", name="onboard_down"),
                width=_BTN_SM,
            )
            dpg.add_button(
                label="Обзор",
                callback=lambda: put("set_preview_camera", name="scene_overview"),
                width=_BTN_SM,
            )
            dpg.add_button(
                label="Free",
                callback=lambda: put("set_preview_camera", name="free"),
                width=_BTN_SM,
            )
        with dpg.group(horizontal=True):
            dpg.add_button(
                label="Обновить",
                callback=lambda: put("refresh_preview"),
                width=80,
            )
            dpg.add_button(
                label="Пауза превью",
                callback=lambda: put("set_preview_paused", paused=True),
                width=110,
            )
            dpg.add_button(
                label="Превью ВКЛ",
                callback=lambda: put("set_preview_paused", paused=False),
                width=100,
            )


def _add_sensors_section(dpg: Any) -> None:
    with _section(dpg, "7 · Сенсоры", open_=False):
        dpg.add_text("—", tag="sensors_text", wrap=_PANEL_W - 24)


def _add_logs_section(dpg: Any, put: Any) -> None:
    with _section(dpg, "8 · Логи и эксперимент", open_=False):
        _subhead(dpg, "Текст лога")
        with dpg.group(horizontal=True):
            dpg.add_text("файл")
            dpg.add_input_text(
                label="##log_file",
                default_value="demo_ui_log.txt",
                tag="log_file",
                width=_FIELD_W,
            )
        with dpg.group(horizontal=True):
            dpg.add_button(
                label="Сохранить",
                callback=lambda: put("save_log", path=dpg.get_value("log_file")),
                width=88,
            )
            dpg.add_button(label="Копировать", callback=lambda: put("copy_log"), width=96)
            b_exp = dpg.add_button(
                label="Путь эксп.",
                callback=lambda: put("show_experiment_path"),
                width=88,
            )
            _tip(dpg, b_exp, "Показать experiment_dir в статусе")

        _gap(dpg)
        _subhead(dpg, "RunLog NPZ")
        with dpg.group(horizontal=True):
            dpg.add_text("путь")
            dpg.add_input_text(
                label="##log_path",
                default_value="demo_run.npz",
                tag="log_path",
                width=_FIELD_W,
            )
        with dpg.group(horizontal=True):
            dpg.add_button(
                label="Сохранить",
                callback=lambda: put("save", path=dpg.get_value("log_path")),
                width=88,
            )
            dpg.add_button(
                label="Replay",
                callback=lambda: put("replay", path=dpg.get_value("log_path")),
                width=_BTN,
            )
            dpg.add_button(
                label="Сравнить",
                callback=lambda: put("compare", path=dpg.get_value("log_path")),
                width=80,
            )

        _gap(dpg)
        _subhead(dpg, "Эксперимент")
        with dpg.group(horizontal=True):
            dpg.add_text("seed")
            dpg.add_input_int(label="##exp_seed", default_value=0, tag="exp_seed", width=80)
        with dpg.group(horizontal=True):
            dpg.add_text("папка")
            dpg.add_input_text(
                label="##exp_dir",
                default_value="experiment_out",
                tag="exp_dir",
                width=_FIELD_W,
            )
        b_run = dpg.add_button(
            label="Запустить",
            callback=lambda: put(
                "run_experiment",
                out_dir=dpg.get_value("exp_dir"),
                seed=int(dpg.get_value("exp_seed")),
                checkpoint=dpg.get_value("ckpt_path"),
                steps_target=int(dpg.get_value("steps_target")),
            ),
            width=100,
        )
        _tip(
            dpg,
            b_run,
            "Пишет config/metrics/summary, twin-отчёт, trajectory и episode.gif",
        )
        dpg.add_button(
            label="Видео эпизода",
            callback=lambda: put(
                "record_video",
                path=str(
                    Path(dpg.get_value("exp_dir") or "experiment_out") / "episode.gif"
                ),
            ),
            width=120,
        )

        _gap(dpg)
        with dpg.collapsing_header(label="Подробный статус", default_open=False):
            dpg.add_text(_status_lines(_empty_status()), tag="status_text", wrap=_PANEL_W - 24)


def _add_common_controls(dpg: Any, put: Any, *, embedded: bool = False) -> None:
    """Общие секции панели: 8 групп верхнего уровня."""
    empty = _empty_status()
    dpg.add_text(_status_summary(empty), tag="status_summary", wrap=_PANEL_W - 16)
    _gap(dpg)

    _add_simulation_section(dpg, put)
    _add_task_section(dpg, put)
    _add_policy_section(dpg, put)
    _add_joints_section(dpg, put)
    _add_props_section(dpg, put)
    _add_camera_section(dpg, put)
    _add_sensors_section(dpg)
    _add_logs_section(dpg, put)

    if not embedded:
        _gap(dpg)
        hint = dpg.add_text("Горячие клавиши viewer", color=(132, 130, 126, 255))
        _tip(
            dpg,
            hint,
            "Пробел Старт/Пауза · R Перезапуск · S Сохранить · "
            "L Replay · M Сравнить · . Шаг · C Непрерывно",
        )


def _safe_set(dpg: Any, tag: str, value: Any) -> None:
    if dpg.does_item_exist(tag):
        try:
            dpg.set_value(tag, value)
        except Exception:
            pass


# Не затирать поля формы каждый кадр — только при смене выбора/группы.
_form_sync_state: dict[str, Any] = {
    "prop_id": None,
    "joint_group": None,
    "goal_init": False,
}


def _sync_form_from_status(dpg: Any, st: DemoStatus) -> None:
    """Подтянуть поля формы при смене выбранного объекта / группы суставов."""
    if not _form_sync_state["goal_init"]:
        _safe_set(dpg, "goal_x", float(st.goal_x))
        _safe_set(dpg, "goal_y", float(st.goal_y))
        _safe_set(dpg, "steps_target", int(st.steps_target))
        _form_sync_state["goal_init"] = True

    if st.selected_prop_id and st.selected_prop_id != _form_sync_state["prop_id"]:
        _form_sync_state["prop_id"] = st.selected_prop_id
        _safe_set(dpg, "prop_id", st.selected_prop_id)
        _safe_set(dpg, "prop_x", float(st.prop_x))
        _safe_set(dpg, "prop_y", float(st.prop_y))
        _safe_set(dpg, "prop_z", float(st.prop_z))
        _safe_set(dpg, "prop_sx", float(st.prop_sx))
        _safe_set(dpg, "prop_sy", float(st.prop_sy))
        _safe_set(dpg, "prop_sz", float(st.prop_sz))
        _safe_set(dpg, "prop_yaw", float(st.prop_yaw))

    if st.joint_group != _form_sync_state["joint_group"]:
        _form_sync_state["joint_group"] = st.joint_group
        if dpg.does_item_exist("joint_group_label"):
            dpg.set_value(
                "joint_group_label",
                f"группа: {st.joint_group} ({st.joint_slot_count} DOF)",
            )
        labels = st.joint_slot_labels or ()
        values = st.joint_slot_values or ()
        for i in range(JOINT_SLIDER_SLOTS):
            label = labels[i] if i < len(labels) else "—"
            _safe_set(dpg, f"joint_label_{i}", label)
            if i < st.joint_slot_count and i < len(values):
                _safe_set(dpg, f"joint_slider_{i}", float(values[i]))
                if dpg.does_item_exist(f"joint_slider_{i}"):
                    try:
                        dpg.configure_item(f"joint_slider_{i}", enabled=True)
                    except Exception:
                        pass
            elif dpg.does_item_exist(f"joint_slider_{i}"):
                try:
                    dpg.configure_item(f"joint_slider_{i}", enabled=False)
                except Exception:
                    pass


def _refresh_status_widgets(dpg: Any, st: DemoStatus | None, text: str, sensors: str) -> None:
    if st is not None and dpg.does_item_exist("status_summary"):
        dpg.set_value("status_summary", _status_summary(st))
        _sync_form_from_status(dpg, st)
    if dpg.does_item_exist("status_text"):
        dpg.set_value("status_text", text)
    if dpg.does_item_exist("sensors_text"):
        dpg.set_value("sensors_text", sensors)


def run_companion_panel(cmd_q: Queue, status_q: Queue) -> None:
    """Отдельный процесс: кнопки → cmd_q, статус ← status_q (+ превью кадра)."""
    import dearpygui.dearpygui as dpg

    prev_w, prev_h = 320, 240
    latest: dict[str, Any] = {
        "text": "ожидание viewer…",
        "group": "left_leg",
        "sensors": "сенсоры: ожидание…",
        "status": None,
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
                    latest["status"] = st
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
        _refresh_status_widgets(
            dpg,
            latest["status"],
            latest["text"],
            latest["sensors"],
        )

    dpg.create_context()
    _bind_cyrillic_font(dpg)
    _apply_panel_theme(dpg)
    with dpg.texture_registry():
        dpg.add_raw_texture(
            prev_w,
            prev_h,
            texture_data,
            format=dpg.mvFormat_Float_rgba,
            tag="preview_tex",
        )
    dpg.create_viewport(title="Управление демо G1", width=440, height=980)
    with dpg.window(label="G1 29 DOF", tag="root", width=420, height=960):
        with dpg.child_window(width=400, height=940, border=False):
            dpg.add_text("Демо G1 · настройки", color=(188, 160, 104, 255))
            dpg.add_image("preview_tex")
            _gap(dpg)
            _add_common_controls(dpg, put, embedded=False)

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
        _refresh_status_widgets(dpg, st, _status_lines(st), st.sensors_text or "—")

    def dispatch(cmd: str, **payload: Any) -> None:
        nonlocal renderer
        try:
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
                ctrl.set_mode(
                    payload.get("mode", ctrl.mode),
                    steps_target=payload.get("steps_target"),
                )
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
        except Exception as exc:  # noqa: BLE001 — show in status, don't crash UI
            ctrl.message = f"ошибка команды: {exc}"
            ctrl._push_log(ctrl.message)
        refresh_labels()
        sync_texture()

    dpg.create_context()
    _bind_cyrillic_font(dpg)
    _apply_panel_theme(dpg)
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

    side_h = max(img_h, 920)
    dpg.create_viewport(
        title="Визуальное демо G1",
        width=img_w + 420,
        height=max(img_h + 40, 980),
    )
    with dpg.window(label="Визуальное демо G1", tag="root"):
        with dpg.group(horizontal=True):
            with dpg.group():
                dpg.add_image("scene_tex", tag="scene_image")
                dpg.add_text("Превью sim", color=(160, 156, 148, 255))
                dpg.add_image("preview_tex", tag="preview_image")
            with dpg.child_window(width=_PANEL_W + 12, height=side_h, border=False):
                dpg.add_text("Демо G1 · настройки", color=(188, 160, 104, 255))
                _add_common_controls(dpg, dispatch, embedded=True)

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
