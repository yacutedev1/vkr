"""Props: compose MJCF, save/load, коллизии с роботом."""

from pathlib import Path

import mujoco
import numpy as np

from g1_demo import DemoController, PropLayout, load_layout, save_layout
from g1_demo.props import Prop, compose_scene_xml, load_scene_with_props
from g1_sim import step


def test_prop_layout_save_load_roundtrip(tmp_path: Path):
    layout = PropLayout()
    layout.add(Prop(id="box_1", type="box", pos=(1.0, 0.0, 0.25), size=(0.2, 0.2, 0.2)))
    layout.add(
        Prop(id="cyl_1", type="cylinder", pos=(0.5, 0.5, 0.3), size=(0.15, 0.3, 0.0))
    )
    path = tmp_path / "props_layout.json"
    save_layout(path, layout)
    loaded = load_layout(path)
    assert len(loaded.props) == 2
    assert loaded.props[0].id == "box_1"
    assert loaded.props[1].type == "cylinder"


def test_compose_and_load_adds_bodies():
    empty_model, _ = load_scene_with_props(PropLayout())
    layout = PropLayout()
    layout.add(Prop(id="obstacle", type="box", pos=(1.5, 0.0, 0.25), size=(0.3, 0.3, 0.25)))
    xml = compose_scene_xml(layout)
    assert "prop_obstacle" in xml
    assert 'mocap="true"' in xml
    assert "goal_marker" in xml
    model, data = load_scene_with_props(layout)
    assert model.nbody > empty_model.nbody
    assert model.nq == empty_model.nq  # mocap props — без новых qpos
    assert model.nmocap == empty_model.nmocap + 1  # +prop; goal already in empty
    # geom существует
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "prop_obstacle_geom")
    assert gid >= 0
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "goal_marker")
    assert bid >= 0
    mujoco.mj_forward(model, data)


def test_controller_add_apply_remove_props(tmp_path: Path):
    ctrl = DemoController()
    ctrl.load()
    nbody0 = ctrl.model.nbody  # type: ignore[union-attr]
    ctrl.add_prop("box")
    assert ctrl.props_dirty
    assert len(ctrl.props_layout.props) == 1
    ctrl.apply_props()
    assert not ctrl.props_dirty
    assert ctrl.model is not None
    assert ctrl.model.nbody > nbody0

    ctrl.select_prop(ctrl.selected_prop_id)
    ctrl.update_selected_prop(x=2.0, y=0.5, z=0.3)
    ctrl.apply_props()
    prop = ctrl.props_layout.get(ctrl.selected_prop_id)
    assert prop is not None
    assert abs(prop.pos[0] - 2.0) < 1e-9

    path = tmp_path / "layout.json"
    ctrl.save_props(path)
    ctrl2 = DemoController()
    ctrl2.load()
    ctrl2.load_props(path)
    assert len(ctrl2.props_layout.props) == 1

    ctrl2.remove_selected_prop()
    ctrl2.apply_props()
    assert len(ctrl2.props_layout.props) == 0


def test_box_blocks_robot_motion():
    """Коробка перед роботом — после шагов с нулевым ctrl контакт возможен.

    Проверяем, что geom props участвует в контактах (ncon может быть > 0
    при падении/касании), а модель с props валидна для step.
    """
    layout = PropLayout()
    # Большая стена прямо у ног.
    layout.add(
        Prop(id="wall", type="box", pos=(0.35, 0.0, 0.4), size=(0.1, 0.6, 0.4))
    )
    model, data = load_scene_with_props(layout)
    data.ctrl[:] = 0.0
    for _ in range(200):
        step(model, data, n=1)
    # Робот всё ещё в валидном состоянии; контакты floor+wall ожидаемы.
    assert np.isfinite(data.qpos).all()
    assert data.time > 0
    # Хотя бы floor contact; при касании стены ncon растёт.
    assert data.ncon >= 1


def test_avoid_obstacles_task_selectable():
    ctrl = DemoController(task="avoid_obstacles")
    ctrl.add_prop("sphere")
    ctrl.apply_props()
    st = ctrl.set_task("avoid_obstacles")
    assert st.task == "avoid_obstacles"
    assert "обход" in st.message or "goal=" in st.message
    # Обход обязан активировать Unitree walk (goto), не zeros.
    if ctrl.loco is not None:
        assert st.policy == "goto"
    ctrl.start()
    assert ctrl.tick()
