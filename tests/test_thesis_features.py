"""Регрессии thesis features 1–5 + waypoint + video."""

from pathlib import Path

import mujoco
import numpy as np

from g1_demo import DemoController, run_experiment
from g1_demo.props import goal_mocap_id
from g1_task import HEIGHT_SAMPLE_DIM, OBSERVATION_DIM, TaskContract
from g1_train import TrainConfig, train_avoid_obstacles
from g1_sim import load_scene, step


def test_obs_includes_ray_samples():
    model, data = load_scene()
    step(model, data, n=1)
    c = TaskContract(model)
    assert c.observation_dim == OBSERVATION_DIM == 73
    obs = c.observe(data)
    assert obs.height_samples.shape == (HEIGHT_SAMPLE_DIM,)


def test_train_avoid_smoke_and_before_after(tmp_path: Path):
    ckpt = tmp_path / "avoid.npz"
    result = train_avoid_obstacles(
        TrainConfig(
            total_env_steps=30,
            max_episode_steps=15,
            hidden=16,
            seed=0,
            log_every=0,
        ),
        checkpoint_path=ckpt,
        goal_xy=(2.0, 0.0),
    )
    assert ckpt.is_file()
    assert result.episodes >= 1

    ctrl = DemoController(mode="steps", steps_target=25, task="avoid_obstacles")
    ctrl.load()
    ctrl.set_goal(2.0, 0.0)
    before = ctrl.capture_before_eval(max_steps=25)
    assert before.before_status != ""
    ctrl.load_checkpoint(ckpt)
    after = ctrl.run_after_policy_eval(max_steps=25)
    assert after.after_status != ""
    assert "Δreturn=" in after.policy_compare


def test_goal_marker_follows_set_goal():
    ctrl = DemoController()
    ctrl.load()
    mid = goal_mocap_id(ctrl.model)  # type: ignore[arg-type]
    assert mid is not None
    ctrl.set_goal(1.5, -0.4)
    assert abs(float(ctrl.data.mocap_pos[mid, 0]) - 1.5) < 1e-6  # type: ignore[index]
    assert abs(float(ctrl.data.mocap_pos[mid, 1]) - (-0.4)) < 1e-6  # type: ignore[index]


def test_record_episode_video(tmp_path: Path):
    ctrl = DemoController(mode="continuous")
    ctrl.load()
    ctrl.set_task("avoid_obstacles")
    ctrl.set_goal(2.0, 0.0)
    out = tmp_path / "ep.gif"
    ctrl.record_episode_video(out, max_steps=40, every=5, width=160, height=120)
    assert out.is_file() or out.with_suffix(".gif").is_file()
    saved = out if out.is_file() else out.with_suffix(".gif")
    assert saved.stat().st_size > 100
