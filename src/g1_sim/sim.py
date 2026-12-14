"""Загрузка scene_29dof.xml и шаг физики."""

from __future__ import annotations

from pathlib import Path

import mujoco

from g1_assets import SCENE_XML


def load_scene(xml_path: Path | str | None = None) -> tuple[mujoco.MjModel, mujoco.MjData]:
    path = Path(xml_path) if xml_path is not None else SCENE_XML
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    return model, data


def step(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    n: int = 1,
) -> None:
    if n < 0:
        raise ValueError("n must be >= 0")
    for _ in range(n):
        mujoco.mj_step(model, data)
