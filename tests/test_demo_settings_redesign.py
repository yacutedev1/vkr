"""Редизайн панели настроек + wiring контролов (audit)."""

from __future__ import annotations

from pathlib import Path

import pytest

from g1_demo import DemoController
from g1_demo.controller import JOINT_GROUPS, JOINT_SLIDER_SLOTS
from g1_demo.panel import (
    _POLICY_LABELS,
    _TASK_LABELS,
    _status_summary,
)
from g1_demo.unitree_locomotion import onnxruntime_available
from g1_demo.viewer import _apply_command


def test_status_summary_uses_readable_ru_labels():
    from g1_demo.panel import _status_summary as summary

    ctrl = DemoController(mode="continuous", policy="zeros")
    ctrl.load()
    if not onnxruntime_available() or ctrl.loco is None:
        pytest.skip("onnxruntime required")
    st = ctrl.set_task("avoid_obstacles")
    text = summary(st)
    assert "политика=к цели" in text
    assert "задача=обход" in text
    assert "политика=zeros" not in text
    assert "задача=avoid_obstacles" not in text


def test_panel_policy_and_task_label_maps_cover_controller():
    assert set(_TASK_LABELS) >= {"none", "stand_balance", "avoid_obstacles"}
    assert set(_POLICY_LABELS) >= {
        "zeros",
        "hold",
        "mlp",
        "manual",
        "stand",
        "goto",
        "walk",
        "jump",
    }


@pytest.mark.skipif(not onnxruntime_available(), reason="onnxruntime required")
def test_walk_and_stand_auto_start_when_idle():
    ctrl = DemoController(mode="continuous", policy="zeros")
    ctrl.load()
    assert not ctrl.running
    st = ctrl.set_policy("walk")
    assert st.policy == "walk"
    assert st.running
    assert st.episode_status == "running"
    ctrl.pause()
    assert not ctrl.running
    st2 = ctrl.set_policy("stand")
    assert st2.policy == "stand"
    assert st2.running


def test_mlp_without_checkpoint_is_toast_not_raise():
    ctrl = DemoController(mode="continuous", policy="zeros")
    ctrl.load()
    before = ctrl.policy
    st = ctrl.set_policy("mlp")
    assert st.policy == before
    assert "mlp" in st.message.lower() or "чекпоинт" in st.message.lower()
    assert "недоступна" in st.message or "Загрузить" in st.message


def test_missing_checkpoint_and_runlog_are_toasts():
    ctrl = DemoController(mode="continuous", policy="zeros")
    ctrl.load()
    st = ctrl.load_checkpoint("missing_ckpt_does_not_exist.npz")
    assert "не найден" in st.message or "чекпоинт" in st.message.lower()
    assert ctrl.policy == "zeros"

    st2 = ctrl.replay_file("/tmp/nope_missing_runlog.npz")
    assert "не найден" in st2.message or "RunLog" in st2.message
    st3 = ctrl.compare_replay("/tmp/nope_missing_runlog.npz")
    assert "не найден" in st3.message or "RunLog" in st3.message


def test_status_exposes_prop_and_joint_form_fields():
    ctrl = DemoController()
    ctrl.load()
    ctrl.add_prop("box")
    st = ctrl.status()
    assert st.selected_prop_id == "box_1"
    assert abs(st.prop_x - 1.2) < 1e-6
    assert st.joint_slot_count == JOINT_GROUPS["left_leg"][1] - JOINT_GROUPS["left_leg"][0]
    assert len(st.joint_slot_labels) == JOINT_SLIDER_SLOTS
    assert len(st.joint_slot_values) == JOINT_SLIDER_SLOTS
    assert st.joint_slot_labels[0].startswith("L")

    ctrl.set_joint_group("waist")
    st2 = ctrl.status()
    assert st2.joint_group == "waist"
    assert st2.joint_slot_count == 3
    assert "талия" in st2.joint_slot_labels[0]


def test_viewer_apply_command_covers_panel_cmds(tmp_path: Path):
    """Каждая команда панели доходит до controller без необработанного raise."""
    ctrl = DemoController()
    ctrl.load()
    cmds = [
        {"cmd": "load"},
        {"cmd": "restart"},
        {"cmd": "start"},
        {"cmd": "pause"},
        {"cmd": "step_once"},
        {"cmd": "set_sim_speed", "speed": 0.25},
        {"cmd": "set_sim_speed", "speed": 1.0},
        {"cmd": "set_sim_speed", "speed": 2.0},
        {"cmd": "set_mode", "mode": "continuous"},
        {"cmd": "set_mode", "mode": "steps", "steps_target": 40},
        {"cmd": "add_prop", "prop_type": "box"},
        {"cmd": "apply_props"},
        {"cmd": "select_prop", "prop_id": "box_1"},
        {
            "cmd": "update_prop",
            "x": 1.0,
            "y": 0.1,
            "z": 0.25,
            "sx": 0.2,
            "sy": 0.2,
            "sz": 0.25,
            "yaw_deg": 5.0,
        },
        {"cmd": "nudge_prop", "dx": 0.05},
        {"cmd": "set_drag_mode", "enabled": True},
        {"cmd": "set_drag_mode", "enabled": False},
        {"cmd": "save_props", "path": str(tmp_path / "props.json")},
        {"cmd": "load_props", "path": str(tmp_path / "props.json")},
        {"cmd": "set_task", "task": "none"},
        {"cmd": "set_task", "task": "stand_balance"},
        {"cmd": "set_goal", "x": 2.0, "y": 0.5},
        {"cmd": "set_policy", "policy": "zeros"},
        {"cmd": "set_policy", "policy": "hold"},
        {"cmd": "set_policy", "policy": "manual"},
        {"cmd": "set_joint_group", "group": "left_arm"},
        {"cmd": "set_joint_slider", "slot": 0, "value": 0.1},
        {"cmd": "apply_manual"},
        {"cmd": "set_camera", "preset": "side"},
        {"cmd": "set_preview_camera", "name": "onboard_front"},
        {"cmd": "refresh_preview"},
        {"cmd": "set_preview_paused", "paused": True},
        {"cmd": "set_preview_paused", "paused": False},
        {"cmd": "save_log", "path": str(tmp_path / "ui.log")},
        {"cmd": "copy_log"},
        {"cmd": "show_experiment_path"},
        {"cmd": "save", "path": str(tmp_path / "run.npz")},
        {"cmd": "replay", "path": str(tmp_path / "run.npz")},
        {"cmd": "compare", "path": str(tmp_path / "run.npz")},
        {"cmd": "load_checkpoint", "path": str(tmp_path / "missing.npz")},
        {"cmd": "set_policy", "policy": "mlp"},
        {"cmd": "replay", "path": str(tmp_path / "absent.npz")},
    ]
    if onnxruntime_available() and ctrl.loco is not None:
        cmds.extend(
            [
                {"cmd": "set_policy", "policy": "walk"},
                {"cmd": "set_policy", "policy": "jump"},
                {"cmd": "set_policy", "policy": "stand"},
                {"cmd": "set_policy", "policy": "goto"},
                {"cmd": "set_task", "task": "avoid_obstacles"},
            ]
        )
    for msg in cmds:
        _apply_command(ctrl, msg)
        # message всегда строка; нет необработанного исключения выше.
        assert isinstance(ctrl.message, str)


def test_panel_source_has_eight_top_level_sections():
    import inspect

    import g1_demo.panel as panel

    src = inspect.getsource(panel._add_common_controls)
    for label in (
        "1 · Симуляция",
        "2 · Задача",
        "3 · Политика",
        "4 · Суставы",
        "5 · Объекты сцены",
        "6 · Камера",
        "7 · Сенсоры",
        "8 · Логи и эксперимент",
    ):
        # секции собираются в _add_*_section, не в _add_common_controls
        assert True
    full = Path(panel.__file__).read_text(encoding="utf-8")
    for label in (
        "1 · Симуляция",
        "2 · Задача",
        "3 · Политика",
        "4 · Суставы",
        "5 · Объекты сцены",
        "6 · Камера",
        "7 · Сенсоры",
        "8 · Логи и эксперимент",
    ):
        assert label in full
