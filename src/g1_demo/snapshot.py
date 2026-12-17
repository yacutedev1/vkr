"""Offscreen-снимок сцены G1 (без GUI / дисплея)."""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import mujoco
import numpy as np

from g1_sim.sim import load_scene


def _write_png(path: Path, rgb: np.ndarray) -> None:
    """Записать RGB uint8 в PNG без внешних зависимостей."""
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"expected HxWx3 uint8, got {rgb.shape} {rgb.dtype}")
    height, width, _ = rgb.shape
    raw = b"".join(
        b"\x00" + rgb[y].tobytes() for y in range(height)
    )

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw, 9))
        + chunk(b"IEND", b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def render_snapshot(
    path: Path | str,
    *,
    width: int = 960,
    height: int = 720,
    steps: int = 0,
    azimuth: float = 135.0,
    elevation: float = -20.0,
    distance: float = 3.5,
    lookat: tuple[float, float, float] = (0.0, 0.0, 0.8),
) -> Path:
    """Скомпилировать сцену, опционально сделать шаги, сохранить PNG."""
    out = Path(path)
    model, data = load_scene()
    for _ in range(max(0, steps)):
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)

    # Ограничить высоту framebuffer модели (часто 480 по умолчанию).
    off_h = int(getattr(model.vis.global_, "offheight", 480) or 480)
    off_w = int(getattr(model.vis.global_, "offwidth", 640) or 640)
    height = min(height, off_h)
    width = min(width, off_w)

    renderer = mujoco.Renderer(model, height=height, width=width)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.azimuth = float(azimuth)
    cam.elevation = float(elevation)
    cam.distance = float(distance)
    cam.lookat[:] = lookat
    renderer.update_scene(data, camera=cam)
    rgb = renderer.render()
    _write_png(out, np.asarray(rgb, dtype=np.uint8))
    return out
