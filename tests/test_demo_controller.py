"""Не-GUI часть g1_demo: контроллер и offscreen snapshot."""

from pathlib import Path

import numpy as np
import pytest

from g1_demo import DemoController, render_snapshot
from g1_twin import load_run, trajectories_close


def test_controller_load_status_dims():
    ctrl = DemoController()
    st = ctrl.load()
    assert st.loaded
    assert st.nq == 36
    assert st.nv == 35
    assert st.nu == 29
    assert st.time == 0.0
    assert st.policy == "zeros"
    assert st.task == "none"
    assert st.episode_status == "idle"
    assert st.episode_return == 0.0


def test_controller_start_pause_steps_and_save(tmp_path: Path):
    log = tmp_path / "demo.npz"
    ctrl = DemoController(log_path=log, mode="steps", steps_target=5)
    ctrl.load()
    ctrl.start()
    stepped = 0
    for _ in range(20):
        if ctrl.tick():
            stepped += 1
    assert stepped == 5
    assert not ctrl.running
    assert ctrl.steps_done == 5

    saved = ctrl.save_runlog()
    assert saved == log
    run = load_run(log)
    assert run.n_steps == 5
    assert run.nu == 29
    assert np.allclose(run.commands, 0.0)


def test_controller_hold_policy_and_reset():
    ctrl = DemoController(policy="zeros", mode="continuous")
    ctrl.load()
    assert ctrl.data is not None
    hold = np.zeros(ctrl.data.ctrl.shape, dtype=float)
    hold[3] = 0.2
    ctrl.data.ctrl[:] = hold
    ctrl.set_policy("hold")
    ctrl.start()
    assert ctrl.tick()
    run = ctrl.build_runlog()
    assert np.allclose(run.commands[-1], hold)
    ctrl.reset()
    assert ctrl.steps_done == 0
    assert not ctrl.running
    assert ctrl.data.time == 0.0
    assert ctrl.message == "restarted"


def test_controller_restart_clears_episode_after_fall():
    ctrl = DemoController(mode="steps", steps_target=5000, task="stand_balance")
    ctrl.load()
    ctrl.start()
    while ctrl.running:
        ctrl.tick()
    assert ctrl.episode_status == "fallen"
    assert ctrl.steps_done > 0

    st = ctrl.restart()
    assert st.episode_status == "idle"
    assert st.steps_done == 0
    assert st.episode_return == 0.0
    assert st.last_reward == 0.0
    assert st.time == 0.0
    assert not st.running
    assert st.message == "restarted"
    # После перезапуска Start снова доступен.
    started = ctrl.start()
    assert started.running
    assert started.episode_status == "running"


def test_sim_speed_camera_and_manual_joints():
    ctrl = DemoController()
    ctrl.load()
    assert ctrl.set_sim_speed(0.25).sim_speed == 0.25
    assert ctrl.set_sim_speed(2.0).sim_speed == 2.0
    assert ctrl.set_camera_preset("top").camera_preset == "top"
    ctrl.set_joint_group("waist")
    ctrl.set_joint_target(12, 0.15)
    st = ctrl.apply_manual_targets()
    assert st.policy == "manual"
    assert st.running
    assert ctrl.data is not None
    # Цели — qpos; ctrl = torque PD, не сырое 0.15.
    assert abs(float(ctrl.joint_targets[12]) - 0.15) < 1e-9
    assert abs(float(ctrl.data.ctrl[12]) - 0.15) > 1e-3 or abs(
        float(ctrl.stand_assist.q_des[12]) - 0.15  # type: ignore[union-attr]
    ) < 1e-9


def test_controller_replay_from_saved(tmp_path: Path):
    log = tmp_path / "ep.npz"
    ctrl = DemoController(log_path=log, mode="steps", steps_target=4)
    ctrl.load()
    ctrl.start()
    while ctrl.running:
        ctrl.tick()
    recorded = ctrl.build_runlog()
    ctrl.save_runlog()

    ctrl2 = DemoController(log_path=log)
    ctrl2.load()
    ctrl2.replay_file(log, apply_now=True)
    assert ctrl2.steps_done == 4
    assert trajectories_close(recorded, ctrl2.build_runlog())

    ctrl3 = DemoController(log_path=log)
    ctrl3.load()
    ctrl3.replay_file(log, apply_now=False)
    ctrl3.start()
    while ctrl3.running:
        ctrl3.tick()
    assert ctrl3.steps_done == 4
    assert trajectories_close(recorded, ctrl3.build_runlog())


@pytest.mark.render
def test_render_snapshot_writes_png(tmp_path: Path):
    out = tmp_path / "g1.png"
    path = render_snapshot(out, width=320, height=240, steps=2)
    assert path == out
    data = out.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    assert out.stat().st_size > 1000


def test_controller_stand_balance_metrics_and_fall():
    ctrl = DemoController(mode="steps", steps_target=5000, task="stand_balance")
    st = ctrl.load()
    assert st.task == "stand_balance"
    assert st.upright > 0.9
    assert st.height > 0.7

    ctrl.start()
    while ctrl.running:
        ctrl.tick()

    st = ctrl.status()
    assert st.episode_status == "fallen"
    assert st.steps_done > 0
    assert st.steps_done < 5000
    assert st.episode_return != 0.0
    assert not st.running

    # После падения Start требует Restart.
    blocked = ctrl.start()
    assert "fallen" in blocked.message
    ctrl.restart()
    assert ctrl.episode_status == "idle"
    assert ctrl.episode_return == 0.0
