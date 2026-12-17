"""Регрессии: обход реально двигается; props drag live через mocap."""

import math

import mujoco

from g1_demo import DemoController
from g1_demo.props import Prop, prop_mocap_id


def _pelvis_xy(ctrl: DemoController) -> tuple[float, float]:
    assert ctrl.model is not None and ctrl.data is not None
    bid = mujoco.mj_name2id(ctrl.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    return float(ctrl.data.xpos[bid, 0]), float(ctrl.data.xpos[bid, 1])


def test_avoid_switches_off_stand_and_progresses():
    """Стойка→обход: политика goto и pelvis XY едет к цели (не только наклон)."""
    ctrl = DemoController(mode="continuous", policy="zeros")
    ctrl.load()
    ctrl.add_prop("box")
    ctrl.props_layout.props[0] = Prop(
        id="box_1",
        type="box",
        pos=(1.0, 0.9, 0.25),
        size=(0.2, 0.2, 0.25),
    )
    ctrl.apply_props()
    ctrl.set_task("stand_balance")
    assert ctrl.policy in ("stand", "mlp")
    ctrl.set_task("avoid_obstacles")
    assert ctrl.policy == "goto", f"expected goto after avoid, got {ctrl.policy}"
    ctrl.set_goal(2.0, 0.0)
    d0 = ctrl.dist_to_goal
    x0, y0 = _pelvis_xy(ctrl)
    ctrl.start()
    for _ in range(2500):
        if not ctrl.tick():
            break
    st = ctrl.status()
    x1, y1 = _pelvis_xy(ctrl)
    translate = math.hypot(x1 - x0, y1 - y0)
    assert st.episode_status != "fallen", f"fallen at step {st.steps_done}"
    # Eva: раньше только наклонялся — требуем реальный сдвиг корня в плоскости.
    assert translate > 0.4, (
        f"pelvis must translate in XY, not just lean: "
        f"({x0:.3f},{y0:.3f})→({x1:.3f},{y1:.3f}) |Δ|={translate:.3f}"
    )
    assert st.dist_to_goal < d0 - 0.4, (
        f"expected progress toward goal: d0={d0:.3f} d1={st.dist_to_goal:.3f} "
        f"return={st.episode_return:.3f} status={st.episode_status}"
    )
    assert x1 > x0 + 0.3, f"expected +X toward goal=2: x0={x0:.3f} x1={x1:.3f}"
    assert st.episode_return > 1.0


def test_live_mocap_place_without_reload():
    ctrl = DemoController()
    ctrl.load()
    ctrl.add_prop("cylinder")
    ctrl.apply_props()
    nbody = ctrl.model.nbody  # type: ignore[union-attr]
    prop = ctrl.props_layout.props[0]
    mid = prop_mocap_id(ctrl.model, prop.id)  # type: ignore[arg-type]
    assert mid is not None
    ctrl.place_prop_xy(0.7, -0.4)
    assert not ctrl.props_dirty
    assert ctrl.model.nbody == nbody  # type: ignore[union-attr]
    assert abs(float(ctrl.data.mocap_pos[mid, 0]) - 0.7) < 1e-6  # type: ignore[index]
    assert abs(float(ctrl.data.mocap_pos[mid, 1]) - (-0.4)) < 1e-6  # type: ignore[index]
    # sync back from mocap (как после drag в native viewer)
    ctrl.data.mocap_pos[mid] = [1.1, 0.3, prop.pos[2]]  # type: ignore[index]
    assert ctrl.sync_props_from_mocap()
    assert abs(ctrl.props_layout.props[0].pos[0] - 1.1) < 1e-6
