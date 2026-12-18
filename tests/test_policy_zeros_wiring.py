"""Регрессия: ходьба/обход не оставляют policy=zeros; ONNX fail → явная ошибка."""

from __future__ import annotations

import pytest

from g1_demo import DemoController
from g1_demo.unitree_locomotion import onnxruntime_available


pytestmark = pytest.mark.skipif(
    not onnxruntime_available(),
    reason="onnxruntime required for Unitree locomotion wiring",
)


def test_walk_button_sets_unitree_walk_not_zeros():
    ctrl = DemoController(mode="continuous", policy="zeros")
    ctrl.load()
    assert ctrl.loco is not None
    st = ctrl.set_policy("walk")
    assert st.policy == "walk"
    assert st.policy != "zeros"
    assert "Unitree" in st.message or "walk" in st.message.lower()
    assert ctrl.loco.mode == "walk"


def test_avoid_obstacles_sets_goto_not_zeros():
    ctrl = DemoController(mode="continuous", policy="zeros")
    ctrl.load()
    assert ctrl.loco is not None
    st = ctrl.set_task("avoid_obstacles")
    assert st.task == "avoid_obstacles"
    assert st.policy == "goto"
    assert st.policy != "zeros"
    assert ctrl.loco.mode == "walk"
    assert "Unitree" in st.message


def test_avoid_from_stand_and_mlp_forces_goto():
    ctrl = DemoController(mode="continuous", policy="zeros")
    ctrl.load()
    ctrl.set_task("stand_balance")
    assert ctrl.policy in ("stand", "mlp")
    st = ctrl.set_task("avoid_obstacles")
    assert st.policy == "goto"
    assert st.task == "avoid_obstacles"


def test_jump_and_stand_buttons_switch_policy():
    ctrl = DemoController(mode="continuous", policy="zeros")
    ctrl.load()
    st_j = ctrl.set_policy("jump")
    assert st_j.policy == "jump"
    assert ctrl.loco is not None and ctrl.loco.mode == "jump"
    st_s = ctrl.set_policy("stand")
    assert st_s.policy == "stand"
    assert ctrl.loco is not None and ctrl.loco.mode == "stand"


def test_missing_loco_avoid_does_not_leave_avoid_zeros():
    """Без ONNX: не оставляем задача=avoid + политика=zeros (как на скрине Евы)."""
    ctrl = DemoController(mode="continuous", policy="zeros")
    ctrl.load()
    ctrl.loco = None
    ctrl.loco_error = "simulated missing ONNX"
    st = ctrl.set_task("avoid_obstacles")
    assert st.policy == "zeros"
    assert st.task != "avoid_obstacles"
    assert "недоступна" in st.message or "ONNX" in st.message
    # Если всё же задача=avoid при zeros — start должен отказать.
    ctrl.task_name = "avoid_obstacles"
    ctrl._ensure_task()
    st2 = ctrl.start()
    assert not st2.running
    assert "отклонён" in st2.message or "zeros" in st2.message


def test_missing_loco_walk_keeps_zeros_with_explicit_error():
    ctrl = DemoController(mode="continuous", policy="zeros")
    ctrl.load()
    ctrl.loco = None
    ctrl.loco_error = "simulated missing ONNX"
    st = ctrl.set_policy("walk")
    assert st.policy == "zeros"
    assert "недоступна" in st.message or "ONNX" in st.message
    # Не глотаем: статус показывает ошибку, политика не «притворяется» walk.
    assert "walk" in st.message.lower() or "политик" in st.message.lower()


def test_status_summary_shows_active_policy_after_avoid():
    from g1_demo.panel import _status_summary

    ctrl = DemoController(mode="continuous", policy="zeros")
    ctrl.load()
    st = ctrl.set_task("avoid_obstacles")
    text = _status_summary(st)
    # RU-лейблы на панели; внутренние имена — в message / DemoStatus.policy.
    assert "политика=к цели" in text or "политика=goto" in text
    assert "политика=zeros" not in text
    assert "задача=обход" in text or "задача=avoid_obstacles" in text
    assert st.policy == "goto"
    assert st.task == "avoid_obstacles"
