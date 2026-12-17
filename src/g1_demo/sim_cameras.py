"""Симуляционные камеры сцены (не USB) + рендер превью для twin/демо."""

from __future__ import annotations

from typing import Literal

import mujoco
import numpy as np

# Имена MJCF-камер, вставляемых в compose (worldbody; robot — через include).
ONBOARD_FRONT = "onboard_front"
ONBOARD_DOWN = "onboard_down"
SCENE_OVERVIEW = "scene_overview"

SimCameraName = Literal["onboard_front", "onboard_down", "scene_overview", "free"]

# track/target=pelvis: камера едет с роботом (бортовой вид без правки g1_29dof.xml).
SIM_CAMERAS_MJCF = (
    f'    <!-- g1_demo sim cameras (не USB; twin) -->\n'
    f'    <camera name="{ONBOARD_FRONT}" mode="track" target="pelvis" '
    f'pos="0.22 0 0.08" xyaxes="0 -1 0 0.2 0 1" fovy="65"/>\n'
    f'    <camera name="{ONBOARD_DOWN}" mode="track" target="pelvis" '
    f'pos="0.12 0 0.02" xyaxes="0 -1 0 0.95 0 0.25" fovy="70"/>\n'
    f'    <camera name="{SCENE_OVERVIEW}" pos="3.2 -2.4 2.0" '
    f'xyaxes="0.65 0.76 0 -0.35 0.3 0.89" fovy="55"/>\n'
)

CAMERA_LABELS_RU: dict[str, str] = {
    ONBOARD_FRONT: "бортовая вперёд (sim)",
    ONBOARD_DOWN: "бортовая вниз (sim)",
    SCENE_OVERVIEW: "обзор сцены (sim)",
    "free": "свободная (пресет UI)",
}


def inject_sim_cameras(xml: str) -> str:
    """Вставить sim-камеры в ``</worldbody>`` сцены (robot через include)."""
    if ONBOARD_FRONT in xml:
        return xml
    marker = "</worldbody>"
    if marker not in xml:
        raise ValueError("no </worldbody> — cannot inject cameras")
    return xml.replace(marker, SIM_CAMERAS_MJCF + "  " + marker, 1)


def list_model_cameras(model: mujoco.MjModel) -> list[str]:
    names: list[str] = []
    for i in range(model.ncam):
        n = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, i)
        if n:
            names.append(n)
    return names


def render_sim_camera(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    camera: str,
    *,
    width: int = 320,
    height: int = 240,
    free_cam: mujoco.MjvCamera | None = None,
    renderer: mujoco.Renderer | None = None,
) -> tuple[np.ndarray, mujoco.Renderer]:
    """Рендер RGB uint8 с именованной MJCF-камеры или free MjvCamera."""
    off_h = int(getattr(model.vis.global_, "offheight", 480) or 480)
    off_w = int(getattr(model.vis.global_, "offwidth", 640) or 640)
    height = min(int(height), off_h)
    width = min(int(width), off_w)
    if renderer is None or getattr(renderer, "height", None) != height or getattr(
        renderer, "width", None
    ) != width:
        renderer = mujoco.Renderer(model, height=height, width=width)
    if camera == "free":
        if free_cam is None:
            free_cam = mujoco.MjvCamera()
            mujoco.mjv_defaultCamera(free_cam)
        renderer.update_scene(data, camera=free_cam)
    else:
        cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
        if cid < 0:
            raise ValueError(f"camera {camera!r} not in model")
        renderer.update_scene(data, camera=camera)
    return np.asarray(renderer.render(), dtype=np.uint8), renderer
