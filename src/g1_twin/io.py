"""Сохранение и загрузка ``RunLog`` на диск (NPZ)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .log import RunLog

_REQUIRED_KEYS = (
    "nq",
    "nv",
    "nu",
    "timestep",
    "initial_qpos",
    "initial_qvel",
    "commands",
    "times",
    "qpos",
    "qvel",
)


def save_run(path: Path | str, run: RunLog) -> Path:
    """Записать журнал в ``.npz`` (сжатый)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        nq=np.asarray(run.nq, dtype=np.int64),
        nv=np.asarray(run.nv, dtype=np.int64),
        nu=np.asarray(run.nu, dtype=np.int64),
        timestep=np.asarray(run.timestep, dtype=float),
        initial_qpos=run.initial_qpos,
        initial_qvel=run.initial_qvel,
        commands=run.commands,
        times=run.times,
        qpos=run.qpos,
        qvel=run.qvel,
    )
    return out


def load_run(path: Path | str) -> RunLog:
    """Прочитать журнал из ``.npz``."""
    data = np.load(Path(path))
    missing = [k for k in _REQUIRED_KEYS if k not in data.files]
    if missing:
        raise ValueError(f"RunLog NPZ missing keys: {missing}")
    return RunLog(
        nq=int(np.asarray(data["nq"]).item()),
        nv=int(np.asarray(data["nv"]).item()),
        nu=int(np.asarray(data["nu"]).item()),
        timestep=float(np.asarray(data["timestep"]).item()),
        initial_qpos=np.asarray(data["initial_qpos"], dtype=float),
        initial_qvel=np.asarray(data["initial_qvel"], dtype=float),
        commands=np.asarray(data["commands"], dtype=float),
        times=np.asarray(data["times"], dtype=float),
        qpos=np.asarray(data["qpos"], dtype=float),
        qvel=np.asarray(data["qvel"], dtype=float),
    )
