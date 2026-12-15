"""CPU-replay сохранённого прогона в том же процессе."""

from __future__ import annotations

import mujoco
import numpy as np

from .log import RunLog
from .record import record_run


def replay_run(model: mujoco.MjModel, run: RunLog) -> RunLog:
    """Повторить ``run`` на свежем ``MjData`` с тем же начальным состоянием.

    Не пишет на диск: replay остаётся в памяти текущего процесса.
    """
    if run.nq != model.nq or run.nv != model.nv or run.nu != model.nu:
        raise ValueError(
            f"run dims nq={run.nq} nv={run.nv} nu={run.nu} "
            f"!= model nq={model.nq} nv={model.nv} nu={model.nu}"
        )

    data = mujoco.MjData(model)
    data.qpos[:] = run.initial_qpos
    data.qvel[:] = run.initial_qvel
    mujoco.mj_forward(model, data)
    return record_run(model, data, run.commands)


def trajectories_close(
    a: RunLog,
    b: RunLog,
    *,
    rtol: float = 1e-9,
    atol: float = 1e-9,
) -> bool:
    """Сравнить команды и траектории двух прогонов."""
    if a.n_steps != b.n_steps:
        return False
    checks = (
        np.allclose(a.initial_qpos, b.initial_qpos, rtol=rtol, atol=atol),
        np.allclose(a.initial_qvel, b.initial_qvel, rtol=rtol, atol=atol),
        np.allclose(a.commands, b.commands, rtol=rtol, atol=atol),
        np.allclose(a.times, b.times, rtol=rtol, atol=atol),
        np.allclose(a.qpos, b.qpos, rtol=rtol, atol=atol),
        np.allclose(a.qvel, b.qvel, rtol=rtol, atol=atol),
    )
    return all(checks)
