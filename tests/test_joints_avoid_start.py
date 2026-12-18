"""Регрессии: «Применить цели» двигает суставы; «обход» сам стартует sim."""

from __future__ import annotations

import math

import mujoco
import pytest

from g1_demo import DemoController
from g1_demo.unitree_locomotion import onnxruntime_available


def _joint_q(ctrl: DemoController, index: int) -> float:
    assert ctrl.data is not None and ctrl.contract is not None
    return float(ctrl.data.qpos[ctrl.contract.slots[index].qpos_adr])


def _pelvis_xy(ctrl: DemoController) -> tuple[float, float]:
    assert ctrl.model is not None and ctrl.data is not None
    bid = mujoco.mj_name2id(ctrl.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    return float(ctrl.data.xpos[bid, 0]), float(ctrl.data.xpos[bid, 1])


def test_apply_manual_targets_tracks_qpos_and_auto_starts():
    """Слайдеры → qpos PD (не open-loop ctrl=angle); idle → auto Start."""
    ctrl = DemoController(mode="continuous", policy="zeros")
    ctrl.load()
    assert not ctrl.running
    assert ctrl.episode_status == "idle"

    # Левая нога: заметный hip pitch + knee (не нули keyframe).
    ctrl.set_joint_group("left_leg")
    ctrl.set_joint_target(0, 0.45)  # left_hip_pitch
    ctrl.set_joint_target(3, 0.55)  # left_knee
    q0_hip = _joint_q(ctrl, 0)
    q0_knee = _joint_q(ctrl, 3)
    assert abs(q0_hip) < 0.05
    assert abs(q0_knee) < 0.05

    st = ctrl.apply_manual_targets()
    assert st.policy == "manual"
    assert st.running, "Apply must auto-start when idle"
    assert st.episode_status == "running"
    assert ctrl.stand_assist is not None
    assert abs(float(ctrl.stand_assist.q_des[0]) - 0.45) < 1e-9
    assert abs(float(ctrl.stand_assist.q_des[3]) - 0.55) < 1e-9
    # Сразу после Apply qpos = цели (видимый pose); ctrl — torque PD (err≈0 → ~0).
    assert abs(_joint_q(ctrl, 0) - 0.45) < 1e-6
    assert abs(_joint_q(ctrl, 3) - 0.55) < 1e-6
    assert abs(float(ctrl.data.ctrl[0]) - 0.45) > 1e-6  # type: ignore[index]

    for _ in range(200):
        if not ctrl.tick():
            break

    q1_hip = _joint_q(ctrl, 0)
    q1_knee = _joint_q(ctrl, 3)
    # PD удерживает позу (допускаем дрейф, но не возврат к нулю).
    assert abs(q1_hip - 0.45) < 0.35, f"hip pitch must hold near 0.45, got {q1_hip}"
    assert abs(q1_knee - 0.55) < 0.35, f"knee must hold near 0.55, got {q1_knee}"
    assert abs(q1_hip - q0_hip) > 0.2
    assert abs(q1_knee - q0_knee) > 0.2


def test_apply_manual_overrides_walk_policy():
    """Walk не должен перетирать цели после Apply."""
    ctrl = DemoController(mode="continuous", policy="zeros")
    ctrl.load()
    if ctrl.loco is not None:
        ctrl.set_policy("walk")
        assert ctrl.policy == "walk"
        ctrl.start()
        for _ in range(10):
            ctrl.tick()
    ctrl.set_joint_target(15, -0.4)  # left_shoulder_pitch
    st = ctrl.apply_manual_targets()
    assert st.policy == "manual"
    assert st.running
    for _ in range(300):
        ctrl.tick()
    assert ctrl.policy == "manual"
    assert abs(_joint_q(ctrl, 15) - (-0.4)) < 0.25


@pytest.mark.skipif(
    not onnxruntime_available(),
    reason="onnxruntime required for avoid auto-start",
)
def test_avoid_button_auto_starts_goto_with_default_props():
    """«обход»: set_task → goto ONNX + running, не idle; пустой layout → box."""
    ctrl = DemoController(mode="continuous", policy="zeros")
    ctrl.load()
    assert not ctrl.props_layout.props
    assert not ctrl.running
    assert ctrl.episode_status == "idle"

    st = ctrl.set_task("avoid_obstacles")
    assert st.task == "avoid_obstacles"
    assert st.policy == "goto"
    assert st.running, "Avoid must auto-Start when idle"
    assert st.episode_status == "running"
    assert ctrl.loco is not None and ctrl.loco.mode == "walk"
    assert len(ctrl.props_layout.props) >= 1
    assert "running=True" in st.message or st.running

    x0, y0 = _pelvis_xy(ctrl)
    d0 = ctrl.dist_to_goal
    for _ in range(800):
        if not ctrl.tick():
            break
    x1, y1 = _pelvis_xy(ctrl)
    translate = math.hypot(x1 - x0, y1 - y0)
    assert ctrl.episode_status != "fallen"
    assert translate > 0.15, f"pelvis must move after Avoid auto-start, Δ={translate:.3f}"
    assert ctrl.dist_to_goal < d0 - 0.1 or translate > 0.3


@pytest.mark.skipif(
    not onnxruntime_available(),
    reason="onnxruntime required for avoid resume",
)
def test_avoid_from_paused_resumes_running():
    ctrl = DemoController(mode="continuous", policy="zeros")
    ctrl.load()
    ctrl.add_prop("box")
    ctrl.apply_props()
    ctrl.set_policy("stand")
    ctrl.start()
    for _ in range(5):
        ctrl.tick()
    ctrl.pause()
    assert not ctrl.running
    assert ctrl.episode_status == "paused"

    st = ctrl.set_task("avoid_obstacles")
    assert st.policy == "goto"
    assert st.running
    assert st.episode_status == "running"
