"""Цикл эпизода и round-trip RunLog на диск."""

from pathlib import Path

import numpy as np

from g1_sim import episode_done, load_scene, run_episode
from g1_task import TaskContract
from g1_twin import load_run, replay_run, save_run, trajectories_close


def test_episode_done_by_max_steps():
    assert not episode_done(0, 3)
    assert not episode_done(2, 3)
    assert episode_done(3, 3)
    assert episode_done(0, 0)


def test_run_episode_zeros_records_log():
    model, data = load_scene()
    contract = TaskContract(model)
    max_steps = 7

    result = run_episode(model, data, contract, max_steps=max_steps, policy="zeros")
    run = result.run

    assert result.status == "max_steps"
    assert result.task == "none"
    assert run.n_steps == max_steps
    assert run.nu == 29
    assert run.commands.shape == (max_steps, 29)
    assert np.allclose(run.commands, 0.0)
    assert run.qpos.shape == (max_steps, model.nq)
    assert run.qvel.shape == (max_steps, model.nv)
    assert run.times[-1] == model.opt.timestep * max_steps
    # После эпизода data на последнем состоянии журнала.
    assert np.allclose(data.qpos, run.qpos[-1])
    assert np.allclose(data.qvel, run.qvel[-1])


def test_run_episode_hold_keeps_ctrl():
    model, data = load_scene()
    contract = TaskContract(model)
    hold = np.zeros(model.nu, dtype=float)
    hold[0] = 0.15
    hold[12] = -0.05
    data.ctrl[:] = hold

    result = run_episode(
        model,
        data,
        contract,
        max_steps=4,
        policy="hold",
        reset=False,
    )
    run = result.run

    assert run.n_steps == 4
    assert np.allclose(run.commands, hold)


def test_runlog_npz_roundtrip_and_file_replay(tmp_path: Path):
    model, data = load_scene()
    contract = TaskContract(model)
    recorded = run_episode(model, data, contract, max_steps=5, policy="zeros").run

    path = tmp_path / "episode.npz"
    save_run(path, recorded)
    loaded = load_run(path)

    assert trajectories_close(recorded, loaded)
    replayed = replay_run(model, loaded)
    assert trajectories_close(loaded, replayed)


def test_episode_uses_model_actuator_order():
    model, data = load_scene()
    contract = TaskContract(model)
    assert contract.action_dim == 29
    assert contract.actuator_names[0] == "left_hip_pitch"
    assert contract.actuator_names[28] == "right_wrist_yaw"

    seen = []

    def capture(obs, t):
        seen.append((t, obs.joint_qpos.copy()))
        return contract.make_action(np.zeros(29))

    result = run_episode(
        model,
        data,
        contract,
        max_steps=3,
        action_fn=capture,
    )
    assert result.run.n_steps == 3
    assert [t for t, _ in seen] == [0, 1, 2]
    assert seen[0][1].shape == (29,)
