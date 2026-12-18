"""Локальный планировщик: waypoint offset вокруг props, не прямой goto в куб."""

from __future__ import annotations

import math

import mujoco
import pytest

from g1_demo import DemoController
from g1_demo.local_planner import (
    ObstacleDisk,
    obstacles_from_props,
    path_clear,
    plan_waypoint,
    segment_hits_disk,
)
from g1_demo.props import Prop
from g1_demo.unitree_locomotion import onnxruntime_available


def test_plan_offsets_around_box_on_direct_path():
    # Стандартный layout: куб на пути (0→2, y=0), как default_prop("box").
    props = [Prop(id="box_1", type="box", pos=(1.2, 0.0, 0.25), size=(0.25, 0.25, 0.25))]
    disks = obstacles_from_props(props)
    assert len(disks) == 1
    assert segment_hits_disk(0.0, 0.0, 2.0, 0.0, disks[0])
    wx, wy = plan_waypoint((0.0, 0.0), (2.0, 0.0), disks)
    assert abs(wy) > 0.35, f"waypoint must leave X-axis: ({wx:.2f},{wy:.2f})"
    # Путь к waypoint не должен бить диск в лоб (с небольшим допуском).
    assert path_clear(0.0, 0.0, wx, wy, disks, inflate=-0.08)


def test_plan_passthrough_when_clear():
    props = [Prop(id="box_1", type="box", pos=(1.0, 1.5, 0.25), size=(0.2, 0.2, 0.25))]
    disks = obstacles_from_props(props)
    wx, wy = plan_waypoint((0.0, 0.0), (2.0, 0.0), disks)
    assert abs(wx - 2.0) < 1e-9 and abs(wy) < 1e-9


def test_empty_obstacles_is_goal():
    assert plan_waypoint((0.0, 0.0), (3.0, 1.0), []) == (3.0, 1.0)


@pytest.mark.skipif(not onnxruntime_available(), reason="onnxruntime required")
def test_avoid_trajectory_skirts_default_box():
    """Smoke: при стандартном кубе на пути траектория не пересекает бокс; ΔXY к цели."""
    ctrl = DemoController(mode="continuous", policy="zeros")
    ctrl.load()
    ctrl.add_prop("box")
    # default_prop box: (1.2, 0, 0.25) size 0.25 — прямо на пути к (2,0)
    assert abs(ctrl.props_layout.props[0].pos[0] - 1.2) < 1e-6
    assert abs(ctrl.props_layout.props[0].pos[1]) < 1e-6
    ctrl.apply_props()
    ctrl.set_goal(2.0, 0.0)
    ctrl.set_task("avoid_obstacles")
    assert ctrl.policy == "goto"
    assert ctrl.loco is not None
    disks = ctrl._obstacle_disks()
    assert disks and segment_hits_disk(0.0, 0.0, 2.0, 0.0, disks[0])

    path: list[tuple[float, float]] = []
    ctrl.start()
    for _ in range(4500):
        if not ctrl.tick():
            break
        assert ctrl.model is not None and ctrl.data is not None
        pid = mujoco.mj_name2id(ctrl.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        path.append((float(ctrl.data.xpos[pid, 0]), float(ctrl.data.xpos[pid, 1])))

    st = ctrl.status()
    assert st.episode_status != "fallen", f"fallen at {st.steps_done}: {st.message}"
    assert path, "no trajectory samples"
    x0, y0 = path[0]
    x1, y1 = path[-1]
    translate = math.hypot(x1 - x0, y1 - y0)
    assert translate > 0.6, f"ΔXY too small: {translate:.3f}"
    assert x1 > x0 + 0.4

    # Траектория не должна проходить сквозь footprint куба (без robot radius —
    # только сам ящик + небольшой запас).
    box = ctrl.props_layout.props[0]
    box_disk = ObstacleDisk(
        x=float(box.pos[0]),
        y=float(box.pos[1]),
        radius=math.hypot(float(box.size[0]), float(box.size[1])) * 0.85,
    )
    hits = sum(1 for px, py in path if box_disk.contains(px, py))
    assert hits == 0, (
        f"trajectory intersected box footprint ({hits} samples); "
        f"end=({x1:.2f},{y1:.2f}) status={st.episode_status} d={st.dist_to_goal:.2f}"
    )
    # Должны заметно уйти по |Y| на середине пути (объезд), не ехать по y≈0 через куб.
    mid = path[len(path) // 2]
    max_abs_y = max(abs(py) for _, py in path)
    assert max_abs_y > 0.25, f"expected lateral avoid excursion, max|Y|={max_abs_y:.3f} mid={mid}"


@pytest.mark.skipif(not onnxruntime_available(), reason="onnxruntime required")
def test_jump_status_mentions_jumping_jacks_not_leap():
    ctrl = DemoController(mode="continuous", policy="zeros")
    ctrl.load()
    st = ctrl.set_policy("jump")
    assert st.policy == "jump"
    assert "JumpingJacks" in st.message or "разминка" in st.message
    assert "leap" in st.message.lower() or "вертикальн" in st.message
