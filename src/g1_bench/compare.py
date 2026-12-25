"""Сверка CPU MuJoCo и MuJoCo Warp на одинаковом управлении."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp

from g1_bench.defaults import DEFAULT_WARP_NCONMAX, DEFAULT_WARP_NJMAX
from g1_sim import load_scene


def compare_trajectories(
    *,
    steps: int = 80,
    seed: int = 0,
    njmax: int = DEFAULT_WARP_NJMAX,
    nconmax: int = DEFAULT_WARP_NCONMAX,
) -> dict[str, Any]:
    if steps < 1:
        raise ValueError("steps must be >= 1")

    rng = np.random.default_rng(seed)
    mjm, mjd_cpu = load_scene()
    mujoco.mj_resetData(mjm, mjd_cpu)
    mjd_warp = mujoco.MjData(mjm)
    ctrls = rng.uniform(-2.0, 2.0, size=(steps, mjm.nu))

    qpos_cpu: list[np.ndarray] = []
    for t in range(steps):
        mjd_cpu.ctrl[:] = ctrls[t]
        mujoco.mj_step(mjm, mjd_cpu)
        qpos_cpu.append(mjd_cpu.qpos.copy())
    qpos_cpu_arr = np.stack(qpos_cpu, axis=0)

    mujoco.mj_resetData(mjm, mjd_warp)
    device = wp.get_device("cuda:0") if wp.is_cuda_available() else wp.get_device("cpu")

    with wp.ScopedDevice(device):
        m = mjw.put_model(mjm)
        d = mjw.put_data(mjm, mjd_warp, nworld=1, njmax=njmax, nconmax=nconmax)
        qpos_warp: list[np.ndarray] = []
        for t in range(steps):
            mjd_warp.ctrl[:] = ctrls[t]
            d.ctrl.assign(mjd_warp.ctrl.reshape(1, -1))
            mjw.step(m, d)
            mjw.get_data_into(mjd_warp, mjm, d, world_id=0)
            qpos_warp.append(mjd_warp.qpos.copy())
    qpos_warp_arr = np.stack(qpos_warp, axis=0)

    diff = qpos_cpu_arr - qpos_warp_arr
    return {
        "kind": "g1_warp_cpu_compare",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config": {"steps": steps, "seed": seed, "njmax": njmax, "nconmax": nconmax},
        "device": str(device),
        "metrics": {
            "qpos_rmse": float(np.sqrt(np.mean(diff**2))),
            "qpos_max_abs": float(np.max(np.abs(diff))),
            "qpos_final_rmse": float(np.sqrt(np.mean((diff[-1] ** 2)))),
        },
    }


def write_compare(path: Path, **kwargs: Any) -> dict[str, Any]:
    doc = compare_trajectories(**kwargs)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return doc