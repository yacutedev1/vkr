"""Реальная задача обхода: waypoint, прогресс, контакт, success."""

import mujoco
import numpy as np

from g1_demo import DemoController
from g1_demo.props import Prop, PropLayout, load_scene_with_props
from g1_sim import reset_episode, step
from g1_task import AvoidObstacles


def test_success_when_near_goal():
    model, data = load_scene_with_props(PropLayout())
    task = AvoidObstacles(model, goal_xy=(0.15, 0.0), goal_tol=0.2)
    reset_episode(model, data)
    data.qpos[0] = 0.05
    data.qpos[1] = 0.0
    mujoco.mj_forward(model, data)
    task.on_reset(data)
    assert task.distance_xy(data) < 0.2
    assert task.succeeded(data)
    assert task.status(data, 0, 100) == "success"


def test_progress_reward_positive_when_closer():
    model, data = load_scene_with_props(PropLayout())
    task = AvoidObstacles(model, goal_xy=(2.0, 0.0), progress_scale=5.0)
    reset_episode(model, data)
    task.on_reset(data)
    d0 = task.distance_xy(data)
    data.qpos[0] = float(data.qpos[0]) + 0.1
    mujoco.mj_forward(model, data)
    r = task.reward(data)
    d1 = task.distance_xy(data)
    assert d1 < d0
    assert r > 0.0


def test_prop_geoms_detected_and_optional_contact():
    layout = PropLayout()
    layout.add(Prop(id="wall", type="box", pos=(0.4, 0.0, 0.4), size=(0.15, 0.5, 0.4)))
    model, data = load_scene_with_props(layout)
    task = AvoidObstacles(
        model, n_props=1, goal_xy=(2.0, 0.0), contact_penalty=0.5, progress_scale=0.0
    )
    reset_episode(model, data)
    task.on_reset(data)
    assert len(task._prop_geom_ids) >= 1
    for _ in range(400):
        data.ctrl[:] = 0.0
        step(model, data, n=1)
        task.reward(data)
        if task.in_contact_with_props(data):
            assert task._last_contact
            break


def test_controller_avoid_keeps_props_on_restart():
    ctrl = DemoController(task="avoid_obstacles", mode="steps", steps_target=50)
    ctrl.add_prop("box")
    ctrl.apply_props()
    ctrl.set_goal(1.5, 0.25)
    ctrl.set_task("avoid_obstacles")
    n_props = len(ctrl.props_layout.props)
    st = ctrl.status()
    assert st.goal_x == 1.5
    assert abs(st.goal_y - 0.25) < 1e-9
    assert "цель=" in st.avoid_summary
    ctrl.start()
    ctrl.tick()
    ctrl.restart()
    assert len(ctrl.props_layout.props) == n_props
    assert ctrl.episode_status == "idle"
    assert ctrl.goal_xy == (1.5, 0.25)


def test_controller_eval_avoid_status():
    ctrl = DemoController(mode="steps", steps_target=30, task="avoid_obstacles")
    ctrl.load()
    ctrl.set_goal(3.0, 0.0)
    ctrl.set_task("avoid_obstacles")
    st = ctrl.run_eval(max_steps=30)
    assert st.episode_status in ("fallen", "max_steps", "success")
    assert st.steps_done > 0


def test_eval_avoid_obstacles_hook():
    from g1_train import MlpPolicy, eval_avoid_obstacles
    from g1_task.contract import ACTION_DIM, OBSERVATION_DIM

    policy = MlpPolicy(obs_dim=OBSERVATION_DIM, act_dim=ACTION_DIM, hidden=32)
    total, status, steps = eval_avoid_obstacles(policy, max_steps=20, with_box=True)
    assert steps > 0
    assert status in ("fallen", "max_steps", "success")
    assert np.isfinite(total)
