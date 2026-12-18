"""Штатная Unitree ONNX locomotion: walk к цели, stand, jump mimic."""

from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest

from g1_demo import DemoController
from g1_demo.unitree_locomotion import onnxruntime_available


pytestmark = pytest.mark.skipif(
    not onnxruntime_available(),
    reason="onnxruntime required for Unitree locomotion",
)


def _pelvis_xy(ctrl: DemoController) -> tuple[float, float]:
    assert ctrl.model is not None and ctrl.data is not None
    bid = mujoco.mj_name2id(ctrl.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    return float(ctrl.data.xpos[bid, 0]), float(ctrl.data.xpos[bid, 1])


def test_avoid_uses_unitree_walk_not_sinusoid():
    ctrl = DemoController(mode="continuous", policy="zeros")
    ctrl.load()
    assert ctrl.loco is not None
    ctrl.set_task("stand_balance")
    ctrl.set_task("avoid_obstacles")
    assert ctrl.policy == "goto"
    assert ctrl.loco is not None
    assert ctrl.loco.mode == "walk"
    ctrl.set_goal(2.0, 0.0)
    x0, y0 = _pelvis_xy(ctrl)
    d0 = ctrl.dist_to_goal
    ctrl.start()
    upright: list[float] = []
    for _ in range(2500):
        if not ctrl.tick():
            break
        assert ctrl.data is not None and ctrl.model is not None
        pid = mujoco.mj_name2id(ctrl.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        upright.append(float(ctrl.data.xmat[pid].reshape(3, 3)[2, 2]))
    st = ctrl.status()
    x1, y1 = _pelvis_xy(ctrl)
    translate = math.hypot(x1 - x0, y1 - y0)
    assert st.episode_status != "fallen", f"fallen at step {st.steps_done}"
    assert translate > 0.5, f"pelvis XY translate too small: {translate:.3f}"
    assert st.dist_to_goal < d0 - 0.4
    assert x1 > x0 + 0.4
    assert float(np.mean(upright)) > 0.95
    assert float(np.min(upright)) > 0.85


def _pelvis_upright(ctrl: DemoController) -> float:
    assert ctrl.model is not None and ctrl.data is not None
    pid = mujoco.mj_name2id(ctrl.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    return float(ctrl.data.xmat[pid].reshape(3, 3)[2, 2])


def test_stand_onnx_holds():
    ctrl = DemoController(mode="continuous", policy="zeros")
    ctrl.load()
    ctrl.set_policy("stand")
    assert ctrl.loco is not None
    assert ctrl.loco.mode == "stand"
    ctrl.start()
    for _ in range(2000):
        if not ctrl.tick():
            break
    st = ctrl.status()
    assert st.episode_status != "fallen"
    assert _pelvis_upright(ctrl) > 0.7


def test_jump_policy_stays_up():
    ctrl = DemoController(mode="continuous", policy="zeros")
    ctrl.load()
    ctrl.set_policy("jump")
    assert ctrl.loco is not None
    assert ctrl.loco.mode == "jump"
    ctrl.start()
    for _ in range(1500):
        if not ctrl.tick():
            break
    st = ctrl.status()
    assert st.episode_status != "fallen", f"jump mimic fallen at {st.steps_done}"
    assert _pelvis_upright(ctrl) > 0.6
