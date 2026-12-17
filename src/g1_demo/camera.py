"""Пресеты камеры для MuJoCo viewer / embedded."""

from __future__ import annotations

from typing import Literal

CameraPreset = Literal["default", "front", "side", "top"]

# lookat / distance / azimuth / elevation — как в mujoco.MjvCamera
CAMERA_PRESETS: dict[CameraPreset, dict[str, float | tuple[float, float, float]]] = {
    "default": {
        "lookat": (0.0, 0.0, 0.8),
        "distance": 3.5,
        "azimuth": 135.0,
        "elevation": -20.0,
    },
    "front": {
        "lookat": (0.0, 0.0, 0.8),
        "distance": 3.5,
        "azimuth": 90.0,
        "elevation": -15.0,
    },
    "side": {
        "lookat": (0.0, 0.0, 0.8),
        "distance": 3.5,
        "azimuth": 0.0,
        "elevation": -10.0,
    },
    "top": {
        "lookat": (0.0, 0.0, 0.5),
        "distance": 4.0,
        "azimuth": 90.0,
        "elevation": -89.0,
    },
}


def apply_camera_preset(cam: object, preset: CameraPreset) -> None:
    """Применить пресет к ``MjvCamera`` (viewer handle.cam или локальная камера)."""
    cfg = CAMERA_PRESETS[preset]
    lookat = cfg["lookat"]
    assert isinstance(lookat, tuple)
    cam.lookat[:] = lookat  # type: ignore[attr-defined]
    cam.distance = float(cfg["distance"])  # type: ignore[attr-defined]
    cam.azimuth = float(cfg["azimuth"])  # type: ignore[attr-defined]
    cam.elevation = float(cfg["elevation"])  # type: ignore[attr-defined]
