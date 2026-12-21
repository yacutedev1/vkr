"""Запись Ant эпизода в общий RunLog."""

from __future__ import annotations

import numpy as np

from ant_env import AntWalkEnv
from g1_twin.log import RunLog
from g1_twin.meta import RunMeta
from g1_twin.io import save_run


def record_episode(
    env: AntWalkEnv,
    actions: np.ndarray,
    *,
    initial_qpos: np.ndarray,
    initial_qvel: np.ndarray,
) -> RunLog:
    """Прогнать ``actions`` с фиксированного начального состояния."""
    import mujoco

    model, data = env.model, env.data
    data.qpos[:] = initial_qpos
    data.qvel[:] = initial_qvel
    mujoco.mj_forward(model, data)

    commands: list[np.ndarray] = []
    times: list[float] = []
    qpos_rows: list[np.ndarray] = []
    qvel_rows: list[np.ndarray] = []

    for act in actions:
        data.ctrl[:] = np.clip(act, -1.0, 1.0)
        mujoco.mj_step(model, data)
        commands.append(np.array(data.ctrl, dtype=float, copy=True))
        times.append(float(data.time))
        qpos_rows.append(np.array(data.qpos, dtype=float, copy=True))
        qvel_rows.append(np.array(data.qvel, dtype=float, copy=True))

    if not commands:
        cmds = np.zeros((0, model.nu), dtype=float)
        t_arr = np.zeros((0,), dtype=float)
        qpos = np.zeros((0, model.nq), dtype=float)
        qvel = np.zeros((0, model.nv), dtype=float)
    else:
        T = len(commands)
        cmds = np.stack(commands)
        t_arr = np.asarray(times, dtype=float)
        qpos = np.stack(qpos_rows)
        qvel = np.stack(qvel_rows)

    return RunLog(
        nq=int(model.nq),
        nv=int(model.nv),
        nu=int(model.nu),
        timestep=float(model.opt.timestep),
        initial_qpos=initial_qpos,
        initial_qvel=initial_qvel,
        commands=cmds,
        times=t_arr,
        qpos=qpos,
        qvel=qvel,
    )


def record_zeros_episode(env: AntWalkEnv, steps: int, *, seed: int = 0) -> RunLog:
    env.reset(seed=seed)
    q0 = np.array(env.data.qpos, dtype=float, copy=True)
    v0 = np.array(env.data.qvel, dtype=float, copy=True)
    acts = np.zeros((steps, env.action_dim), dtype=float)
    return record_episode(env, acts, initial_qpos=q0, initial_qvel=v0)


def save_ant_run(path, run: RunLog, *, seed: int = 0) -> None:
    meta = RunMeta(task="ant_locomotion", scenario_seed=seed, notes="ant_twin")
    save_run(path, run, meta=meta)