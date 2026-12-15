"""Сохранение прогона и CPU-replay в том же процессе."""

import numpy as np

from g1_sim import load_scene
from g1_twin import record_run, replay_run, trajectories_close


def test_record_and_replay_match():
    model, data = load_scene()
    n_steps = 5
    commands = np.zeros((n_steps, model.nu), dtype=float)
    commands[:, 0] = 0.1
    commands[:, 3] = -0.05

    recorded = record_run(model, data, commands)
    assert recorded.n_steps == n_steps
    assert recorded.commands.shape == (n_steps, 29)
    assert recorded.qpos.shape == (n_steps, model.nq)
    assert recorded.qvel.shape == (n_steps, model.nv)
    assert recorded.times.shape == (n_steps,)
    assert recorded.times[-1] == model.opt.timestep * n_steps

    replayed = replay_run(model, recorded)
    assert trajectories_close(recorded, replayed)


def test_replay_independent_of_live_data():
    model, data = load_scene()
    commands = np.zeros((3, model.nu), dtype=float)
    commands[:, 12] = 0.02
    recorded = record_run(model, data, commands)

    # Испортить live-data после записи: replay должен идти от RunLog.
    data.qpos[:] = 0.0
    data.qvel[:] = 1.0
    data.ctrl[:] = 1.0

    replayed = replay_run(model, recorded)
    assert trajectories_close(recorded, replayed)
