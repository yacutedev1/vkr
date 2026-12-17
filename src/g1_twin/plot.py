"""Траектория freejoint XY vs цель (SVG, без matplotlib)."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from .log import RunLog


def trajectory_xy_from_run(run: RunLog) -> np.ndarray:
    """``(T, 2)`` из freejoint root qpos[0:2]."""
    if run.n_steps == 0:
        return np.zeros((0, 2), dtype=float)
    return np.asarray(run.qpos[:, 0:2], dtype=float)


def write_trajectory_goal_svg(
    path: Path | str,
    xy: np.ndarray,
    *,
    goal_xy: tuple[float, float] = (2.0, 0.0),
    title: str = "Траектория vs цель",
    width: int = 640,
    height: int = 480,
    margin: int = 40,
) -> Path:
    """Сохранить SVG: путь pelvis/root XY и крест цели."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    gx, gy = float(goal_xy[0]), float(goal_xy[1])

    pts = list(xy)
    pts.append([gx, gy])
    if not pts:
        pts = [[0.0, 0.0], [gx, gy]]
    arr = np.asarray(pts, dtype=float)
    xmin, ymin = float(arr[:, 0].min()), float(arr[:, 1].min())
    xmax, ymax = float(arr[:, 0].max()), float(arr[:, 1].max())
    pad = 0.3
    xmin -= pad
    ymin -= pad
    xmax += pad
    ymax += pad
    if abs(xmax - xmin) < 1e-6:
        xmax = xmin + 1.0
    if abs(ymax - ymin) < 1e-6:
        ymax = ymin + 1.0

    plot_w = width - 2 * margin
    plot_h = height - 2 * margin

    def sx(x: float) -> float:
        return margin + (x - xmin) / (xmax - xmin) * plot_w

    def sy(y: float) -> float:
        return margin + (ymax - y) / (ymax - ymin) * plot_h

    path_d = ""
    if len(xy):
        path_d = "M " + " L ".join(f"{sx(x):.2f},{sy(y):.2f}" for x, y in xy)

    start_c = ""
    if len(xy):
        start_c = (
            f'<circle cx="{sx(float(xy[0, 0])):.2f}" cy="{sy(float(xy[0, 1])):.2f}" '
            f'r="5" fill="#1f77b4"/>'
        )
    goal_mark = (
        f'<line x1="{sx(gx) - 8:.2f}" y1="{sy(gy):.2f}" '
        f'x2="{sx(gx) + 8:.2f}" y2="{sy(gy):.2f}" stroke="#2ca02c" stroke-width="3"/>'
        f'<line x1="{sx(gx):.2f}" y1="{sy(gy) - 8:.2f}" '
        f'x2="{sx(gx):.2f}" y2="{sy(gy) + 8:.2f}" stroke="#2ca02c" stroke-width="3"/>'
        f'<circle cx="{sx(gx):.2f}" cy="{sy(gy):.2f}" r="10" '
        f'fill="none" stroke="#2ca02c" stroke-width="2"/>'
    )

    svg = f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"
     viewBox="0 0 {width} {height}">
  <rect width="100%" height="100%" fill="#fafafa"/>
  <text x="{margin}" y="24" font-family="DejaVu Sans, sans-serif" font-size="16">
    {title}
  </text>
  <rect x="{margin}" y="{margin}" width="{plot_w}" height="{plot_h}"
        fill="#ffffff" stroke="#cccccc"/>
  <path d="{path_d}" fill="none" stroke="#1f77b4" stroke-width="2"/>
  {start_c}
  {goal_mark}
  <text x="{margin}" y="{height - 12}" font-family="DejaVu Sans, sans-serif" font-size="12"
        fill="#444">start ●  цель ✚  goal=({gx:.2f},{gy:.2f})  steps={len(xy)}</text>
</svg>
"""
    out.write_text(svg, encoding="utf-8")
    return out


def write_trajectory_goal_plot(
    path: Path | str,
    run: RunLog,
    *,
    goal_xy: tuple[float, float] = (2.0, 0.0),
    title: str = "Траектория vs цель",
) -> Path:
    xy = trajectory_xy_from_run(run)
    return write_trajectory_goal_svg(path, xy, goal_xy=goal_xy, title=title)
