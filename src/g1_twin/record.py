"""Запись короткого прогона: команды + траектория."""

from __future__ import annotations

from collections.abc import Sequence

import mujoco
import numpy as np

from g1_sim.sim import step

from .log import RunLog


def record_run(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    commands: Sequence[Sequence[float]] | np.ndarray,
) -> RunLog:
    """Сохранить прогон из текущего состояния ``data``.

    Для каждого вектора команды: записать ``ctrl``, сделать ``mj_step``,
    добавить время и ``qpos``/``qvel`` в траекторию.
    """
    cmds = np.asarray(commands, dtype=float)
    if cmds.ndim == 1:
        cmds = cmds.reshape(1, -1)
    if cmds.ndim != 2:
        raise ValueError(f"commands must be 2-D (T, nu), got shape {cmds.shape}")
    if cmds.shape[1] != model.nu:
        raise ValueError(f"commands width {cmds.shape[1]} != model.nu {model.nu}")

    initial_qpos = np.array(data.qpos, dtype=float, copy=True)
    initial_qvel = np.array(data.qvel, dtype=float, copy=True)

    times: list[float] = []
    qpos_rows: list[np.ndarray] = []
    qvel_rows: list[np.ndarray] = []

    for ctrl in cmds:
        data.ctrl[:] = ctrl
        step(model, data, n=1)
        times.append(float(data.time))
        qpos_rows.append(np.array(data.qpos, dtype=float, copy=True))
        qvel_rows.append(np.array(data.qvel, dtype=float, copy=True))

    if not times:
        traj_qpos = np.zeros((0, model.nq), dtype=float)
        traj_qvel = np.zeros((0, model.nv), dtype=float)
        traj_times = np.zeros((0,), dtype=float)
    else:
        traj_qpos = np.stack(qpos_rows, axis=0)
        traj_qvel = np.stack(qvel_rows, axis=0)
        traj_times = np.asarray(times, dtype=float)

    return RunLog(
        nq=int(model.nq),
        nv=int(model.nv),
        nu=int(model.nu),
        timestep=float(model.opt.timestep),
        initial_qpos=initial_qpos,
        initial_qvel=initial_qvel,
        commands=cmds,
        times=traj_times,
        qpos=traj_qpos,
        qvel=traj_qvel,
    )
