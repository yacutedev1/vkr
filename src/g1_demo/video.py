"""Запись короткого эпизода: PNG-кадры → mp4 (ffmpeg) или GIF fallback."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import mujoco
import numpy as np

from g1_demo.snapshot import _write_png


def render_frame(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    width: int = 320,
    height: int = 240,
    azimuth: float = 135.0,
    elevation: float = -20.0,
    distance: float = 3.5,
    lookat: tuple[float, float, float] | None = None,
    renderer: mujoco.Renderer | None = None,
) -> tuple[np.ndarray, mujoco.Renderer]:
    off_h = int(getattr(model.vis.global_, "offheight", 480) or 480)
    off_w = int(getattr(model.vis.global_, "offwidth", 640) or 640)
    height = min(height, off_h)
    width = min(width, off_w)
    if renderer is None:
        renderer = mujoco.Renderer(model, height=height, width=width)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.azimuth = float(azimuth)
    cam.elevation = float(elevation)
    cam.distance = float(distance)
    if lookat is None:
        lookat = (0.6, 0.0, 0.7)
    cam.lookat[:] = lookat
    renderer.update_scene(data, camera=cam)
    return np.asarray(renderer.render(), dtype=np.uint8), renderer


def _write_gif_simple(path: Path, frames: list[np.ndarray], *, fps: float = 8.0) -> Path:
    """Минимальный animated GIF (палитра 6³, LZW clear per frame)."""
    import struct

    if not frames:
        raise ValueError("no frames")
    h, w, _ = frames[0].shape
    delay = max(2, int(round(100.0 / max(fps, 1e-3))))
    levels = 6
    step = 256 // levels

    def to_indexed(rgb: np.ndarray) -> tuple[bytes, bytes]:
        q = np.clip(rgb.astype(np.int32) // step, 0, levels - 1)
        idx = (q[:, :, 0] * levels * levels + q[:, :, 1] * levels + q[:, :, 2]).astype(
            np.uint8
        )
        # palette 216 colors
        pal = bytearray()
        for r in range(levels):
            for g in range(levels):
                for b in range(levels):
                    pal.extend(
                        (
                            min(255, r * step + step // 2),
                            min(255, g * step + step // 2),
                            min(255, b * step + step // 2),
                        )
                    )
        while len(pal) < 256 * 3:
            pal.extend((0, 0, 0))
        return idx.tobytes(), bytes(pal[: 256 * 3])

    def lzw(indices: bytes, min_code_size: int = 8) -> bytes:
        clear = 1 << min_code_size
        eoi = clear + 1
        code_size = min_code_size + 1
        next_code = eoi + 1
        max_code = 1 << code_size
        table: dict[bytes, int] = {bytes([i]): i for i in range(clear)}
        out: list[int] = []
        bitbuf = 0
        nbits = 0

        def emit(code: int) -> None:
            nonlocal bitbuf, nbits, code_size
            bitbuf |= code << nbits
            nbits += code_size
            while nbits >= 8:
                out.append(bitbuf & 0xFF)
                bitbuf >>= 8
                nbits -= 8

        emit(clear)
        w = indices[:1]
        for i in range(1, len(indices)):
            k = indices[i : i + 1]
            wk = w + k
            if wk in table:
                w = wk
                continue
            emit(table[w])
            if next_code < 4096:
                table[wk] = next_code
                next_code += 1
                if next_code >= max_code and code_size < 12:
                    code_size += 1
                    max_code <<= 1
            else:
                emit(clear)
                table = {bytes([j]): j for j in range(clear)}
                next_code = eoi + 1
                code_size = min_code_size + 1
                max_code = 1 << code_size
            w = k
        emit(table[w])
        emit(eoi)
        if nbits:
            out.append(bitbuf & 0xFF)
        raw = bytes(out)
        blocks = [bytes([min_code_size])]
        i = 0
        while i < len(raw):
            chunk = raw[i : i + 255]
            blocks.append(bytes([len(chunk)]) + chunk)
            i += 255
        blocks.append(b"\x00")
        return b"".join(blocks)

    parts = [
        b"GIF89a",
        struct.pack("<HHBBB", w, h, 0xF7, 0, 0),
    ]
    # global color table placeholder black
    parts.append(bytes(256 * 3))
    parts.append(b"!\xff\x0bNETSCAPE2.0\x03\x01\x00\x00\x00")

    for frame in frames:
        idx, pal = to_indexed(frame)
        parts.append(b"!\xf9\x04\x04" + struct.pack("<H", delay) + b"\x00\x00")
        parts.append(b"," + struct.pack("<HHHHB", 0, 0, w, h, 0x87))
        parts.append(pal)
        parts.append(lzw(idx))
    parts.append(b";")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"".join(parts))
    return path


def write_episode_video(
    path: Path | str,
    frames: list[np.ndarray],
    *,
    fps: float = 10.0,
) -> Path:
    """Сохранить mp4 через ffmpeg, иначе GIF."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not frames:
        raise ValueError("no frames to write")

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is not None and out.suffix.lower() in (".mp4", ".gif", ""):
        target = out if out.suffix else out.with_suffix(".mp4")
        with tempfile.TemporaryDirectory(prefix="g1_vid_") as tmp:
            tdir = Path(tmp)
            for i, fr in enumerate(frames):
                _write_png(tdir / f"f_{i:04d}.png", fr)
            cmd = [
                ffmpeg,
                "-y",
                "-framerate",
                str(fps),
                "-i",
                str(tdir / "f_%04d.png"),
                "-pix_fmt",
                "yuv420p",
                str(target) if target.suffix == ".mp4" else str(target.with_suffix(".mp4")),
            ]
            if target.suffix.lower() == ".gif":
                cmd = [
                    ffmpeg,
                    "-y",
                    "-framerate",
                    str(fps),
                    "-i",
                    str(tdir / "f_%04d.png"),
                    str(target),
                ]
            try:
                subprocess.run(
                    cmd, check=True, capture_output=True, timeout=120
                )
                return target if target.exists() else _write_gif_simple(
                    out.with_suffix(".gif"), frames, fps=fps
                )
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
                pass

    gif_path = out if out.suffix.lower() == ".gif" else out.with_suffix(".gif")
    return _write_gif_simple(gif_path, frames, fps=fps)
