"""Регрессия: обход идёт штатной Unitree walk, не lean-only / sinusoid GotoAssist."""

from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest

from g1_demo import DemoController
from g1_demo.unitree_locomotion import onnxruntime_available
from g1_device.joint_map import actuator_map


pytestmark = pytest.mark.skipif(
    not onnxruntime_available(),
    reason="onnxruntime required for Unitree locomotion",
)


def _pelvis_xy(ctrl: DemoController) -> tuple[float, float]:
    assert ctrl.model is not None and ctrl.data is not None
    bid = mujoco.mj_name2id(ctrl.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    return float(ctrl.data.xpos[bid, 0]), float(ctrl.data.xpos[bid, 1])


def _leg_series(ctrl: DemoController, n_steps: int = 1600) -> dict[str, np.ndarray]:
    assert ctrl.model is not None and ctrl.data is not None
    idx = {s.actuator_name: s for s in actuator_map(ctrl.model)}
    names = (
        "left_hip_pitch",
        "right_hip_pitch",
        "left_knee",
        "right_knee",
        "waist_pitch",
    )
    series = {n: [] for n in names}
    lid = mujoco.mj_name2id(ctrl.model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
    rid = mujoco.mj_name2id(ctrl.model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
    pid = mujoco.mj_name2id(ctrl.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    tid = mujoco.mj_name2id(ctrl.model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    foot_dx: list[float] = []
    foot_z_l: list[float] = []
    foot_z_r: list[float] = []
    upright: list[float] = []
    torso_up: list[float] = []
    for _ in range(n_steps):
        if not ctrl.tick():
            break
        for n in names:
            series[n].append(float(ctrl.data.qpos[idx[n].qpos_adr]))
        foot_dx.append(
            float(ctrl.data.xpos[lid, 0]) - float(ctrl.data.xpos[rid, 0])
        )
        foot_z_l.append(float(ctrl.data.xpos[lid, 2]))
        foot_z_r.append(float(ctrl.data.xpos[rid, 2]))
        upright.append(float(ctrl.data.xmat[pid].reshape(3, 3)[:, 2][2]))
        torso_up.append(float(ctrl.data.xmat[tid].reshape(3, 3)[:, 2][2]))
    out = {n: np.asarray(v, dtype=float) for n, v in series.items()}
    out["foot_dx"] = np.asarray(foot_dx, dtype=float)
    out["foot_z_l"] = np.asarray(foot_z_l, dtype=float)
    out["foot_z_r"] = np.asarray(foot_z_r, dtype=float)
    out["upright"] = np.asarray(upright, dtype=float)
    out["torso_upright"] = np.asarray(torso_up, dtype=float)
    return out


def test_goto_gait_is_antiphase_not_lean_only():
    """Стойка→обход: ΔXY + шаги (не lean-cruise)."""
    ctrl = DemoController(mode="continuous", policy="zeros")
    ctrl.load()
    assert ctrl.loco is not None
    ctrl.set_task("stand_balance")
    ctrl.set_task("avoid_obstacles")
    assert ctrl.policy == "goto"
    ctrl.set_goal(2.0, 0.0)
    x0, y0 = _pelvis_xy(ctrl)
    d0 = ctrl.dist_to_goal
    ctrl.start()
    series = _leg_series(ctrl, n_steps=2000)
    st = ctrl.status()
    x1, y1 = _pelvis_xy(ctrl)
    translate = math.hypot(x1 - x0, y1 - y0)

    assert st.episode_status != "fallen", f"fallen at step {st.steps_done}"
    assert translate > 0.4, (
        f"pelvis must translate in XY: "
        f"({x0:.3f},{y0:.3f})→({x1:.3f},{y1:.3f}) |Δ|={translate:.3f}"
    )
    assert st.dist_to_goal < d0 - 0.4
    assert x1 > x0 + 0.3

    lh = series["left_hip_pitch"]
    rh = series["right_hip_pitch"]
    assert len(lh) > 200, "need enough samples for gait"
    hip_diff_span = float(np.ptp(lh - rh))
    assert hip_diff_span > 0.15, (
        f"left-right hip_pitch difference too small for stepping: span={hip_diff_span:.3f}"
    )
    foot_rel_span = float(np.ptp(series["foot_dx"]))
    assert foot_rel_span > 0.04, (
        f"feet must step relative to each other, not stay glued: "
        f"foot_dx span={foot_rel_span:.4f}"
    )


def test_goto_gait_stays_upright_with_swing_clearance():
    """Unitree walk: upright≈1, клиренс, без падения."""
    ctrl = DemoController(mode="continuous", policy="zeros")
    ctrl.load()
    ctrl.set_task("stand_balance")
    ctrl.set_task("avoid_obstacles")
    assert ctrl.policy == "goto"
    assert ctrl.loco is not None
    ctrl.set_goal(2.0, 0.0)
    ctrl.start()
    series = _leg_series(ctrl, n_steps=2000)
    st = ctrl.status()
    assert st.episode_status != "fallen", f"fallen at step {st.steps_done}"

    upright = series["upright"]
    assert float(np.mean(upright)) > 0.95, (
        f"mean pelvis upright too low: {float(np.mean(upright)):.3f}"
    )
    assert float(np.percentile(upright, 5)) > 0.85, (
        f"pelvis upright p5 too low: {float(np.percentile(upright, 5)):.3f}"
    )
    torso_up = series["torso_upright"]
    assert float(np.mean(torso_up)) > 0.90, (
        f"mean torso upright too low: {float(np.mean(torso_up)):.3f}"
    )

    knee_span = float(
        max(np.ptp(series["left_knee"]), np.ptp(series["right_knee"]))
    )
    assert knee_span > 0.15, (
        f"knee ROM too small for walking: knee_span={knee_span:.3f}"
    )


def test_legacy_avoid_xy_progress_still_holds():
    """Сохраняем регрессию: pelvis едет к цели после stand→avoid."""
    ctrl = DemoController(mode="continuous", policy="zeros")
    ctrl.load()
    ctrl.set_task("stand_balance")
    ctrl.set_task("avoid_obstacles")
    assert ctrl.policy == "goto"
    ctrl.set_goal(2.0, 0.0)
    d0 = ctrl.dist_to_goal
    x0, _ = _pelvis_xy(ctrl)
    ctrl.start()
    for _ in range(2500):
        if not ctrl.tick():
            break
    st = ctrl.status()
    x1, _ = _pelvis_xy(ctrl)
    assert st.episode_status != "fallen"
    assert math.hypot(x1 - x0, 0.0) > 0.4
    assert st.dist_to_goal < d0 - 0.4
    assert x1 > x0 + 0.3
