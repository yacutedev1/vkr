"""Регрессия: обход даёт шаги (антифаза ног), не lean-only / cruise-arabesque."""

from __future__ import annotations

import math

import mujoco
import numpy as np

from g1_demo import DemoController
from g1_device.joint_map import actuator_map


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
    """Стойка→обход: ΔXY + антифаза hip + относительный шаг стоп."""
    ctrl = DemoController(mode="continuous", policy="zeros")
    ctrl.load()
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
    # Lean-only (старый goto): corr ≈ +1 и |L−R|≈0. Gait: антифаза после
    # вычитания common-mode (наклон корпуса), |L−R| заметный.
    common = 0.5 * (lh + rh)
    corr_raw = float(np.corrcoef(lh, rh)[0, 1])
    corr_gait = float(np.corrcoef(lh - common, rh - common)[0, 1])
    assert corr_gait < -0.7, (
        f"hip L/R gait component must be antiphase: "
        f"corr_gait={corr_gait:.3f} corr_raw={corr_raw:.3f}"
    )
    hip_diff_span = float(np.ptp(lh - rh))
    assert hip_diff_span > 0.4, (
        f"left-right hip_pitch difference too small for stepping: span={hip_diff_span:.3f}"
    )
    # Старый lean: common-mode почти весь ROM, diff≈0. Требуем diff не крошечный.
    assert hip_diff_span > 0.5 * float(np.ptp(common) + 1e-6), (
        f"gait diff should dominate lean common-mode: "
        f"diff_span={hip_diff_span:.3f} common_span={float(np.ptp(common)):.3f}"
    )
    knee_diff_span = float(np.ptp(series["left_knee"] - series["right_knee"]))
    assert knee_diff_span > 0.25, (
        f"left-right knee difference too small: span={knee_diff_span:.3f}"
    )
    foot_rel_span = float(np.ptp(series["foot_dx"]))
    assert foot_rel_span > 0.05, (
        f"feet must step relative to each other, not stay glued: "
        f"foot_dx span={foot_rel_span:.4f}"
    )


def test_goto_gait_stays_upright_with_swing_clearance():
    """Natural walk: upright≈1, клиренс колена/стопы, без длительного arabesque."""
    ctrl = DemoController(mode="continuous", policy="zeros")
    ctrl.load()
    ctrl.set_task("stand_balance")
    ctrl.set_task("avoid_obstacles")
    assert ctrl.policy == "goto"
    ctrl.set_goal(2.0, 0.0)
    ctrl.start()
    series = _leg_series(ctrl, n_steps=2000)
    st = ctrl.status()
    assert st.episode_status != "fallen", f"fallen at step {st.steps_done}"

    upright = series["upright"]
    assert float(np.mean(upright)) > 0.97, (
        f"mean pelvis upright too low: {float(np.mean(upright)):.3f}"
    )
    assert float(np.percentile(upright, 5)) > 0.92, (
        f"pelvis upright p5 too low: {float(np.percentile(upright, 5)):.3f}"
    )
    # Визуальный lean был в waist/torso при upright pelvis.
    torso_up = series["torso_upright"]
    assert float(np.mean(torso_up)) > 0.95, (
        f"mean torso upright too low (waist lean): {float(np.mean(torso_up)):.3f}"
    )
    assert float(np.percentile(torso_up, 5)) > 0.88, (
        f"torso upright p5 too low: {float(np.percentile(torso_up, 5)):.3f}"
    )
    waist = series["waist_pitch"]
    assert float(np.mean(np.abs(waist))) < 0.20, (
        f"waist_pitch drift too large: mean|q|={float(np.mean(np.abs(waist))):.3f}"
    )

    knee_max = float(
        max(np.max(series["left_knee"]), np.max(series["right_knee"]))
    )
    assert knee_max > 0.55, (
        f"swing knee flexion too small for clearance: knee_max={knee_max:.3f}"
    )
    foot_clear = float(
        max(np.ptp(series["foot_z_l"]), np.ptp(series["foot_z_r"]))
    )
    assert foot_clear > 0.08, (
        f"foot height span too small (shuffling): clear={foot_clear:.3f}"
    )

    lh = series["left_hip_pitch"]
    rh = series["right_hip_pitch"]
    # G1 hip+: бедро назад (arabesque). PR #19 sinusoid била в +hip.
    # Natural walk: swing в hip−; длительный сильный +hip — регрессия.
    rear_frac = float(np.mean((lh > 0.40) | (rh > 0.40)))
    assert rear_frac < 0.30, (
        f"too much time with hip extended rear (arabesque): frac={rear_frac:.3f}"
    )
    assert ctrl.goto_assist is not None
    assert float(ctrl.goto_assist.hip_rear) <= 0.10


def test_legacy_avoid_xy_progress_still_holds():
    """Сохраняем регрессию PR #16: pelvis едет к цели после stand→avoid."""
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
