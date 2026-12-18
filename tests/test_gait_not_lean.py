"""Регрессия: обход даёт шаги (антифаза ног), не lean-only root tilt."""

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
    )
    series = {n: [] for n in names}
    lid = mujoco.mj_name2id(ctrl.model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
    rid = mujoco.mj_name2id(ctrl.model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
    foot_dx: list[float] = []
    for _ in range(n_steps):
        if not ctrl.tick():
            break
        for n in names:
            series[n].append(float(ctrl.data.qpos[idx[n].qpos_adr]))
        foot_dx.append(
            float(ctrl.data.xpos[lid, 0]) - float(ctrl.data.xpos[rid, 0])
        )
    out = {n: np.asarray(v, dtype=float) for n, v in series.items()}
    out["foot_dx"] = np.asarray(foot_dx, dtype=float)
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
