"""SVG кривая обучения (episode return)."""

from __future__ import annotations

from pathlib import Path


def write_return_curve_svg(
    path: Path | str,
    episodes: list[int],
    returns: list[float],
    *,
    title: str = "Ant PPO: episode return",
    width: int = 720,
    height: int = 400,
    margin: int = 48,
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not episodes:
        out.write_text("<svg xmlns='http://www.w3.org/2000/svg'/>", encoding="utf-8")
        return out

    xmin, xmax = min(episodes), max(episodes)
    ymin, ymax = min(returns), max(returns)
    if xmax == xmin:
        xmax = xmin + 1
    if abs(ymax - ymin) < 1e-6:
        ymax = ymin + 1.0
    pad = 0.05 * (ymax - ymin)
    ymin -= pad
    ymax += pad

    w = width - 2 * margin
    h = height - 2 * margin

    def sx(ep: int) -> float:
        return margin + (ep - xmin) / (xmax - xmin) * w

    def sy(ret: float) -> float:
        return margin + (ymax - ret) / (ymax - ymin) * h

    pts = " ".join(f"{sx(e):.1f},{sy(r):.1f}" for e, r in zip(episodes, returns))
    svg = f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">
  <rect width="100%" height="100%" fill="#fafafa"/>
  <text x="{width/2:.0f}" y="28" text-anchor="middle" font-size="16"
        font-family="Segoe UI,sans-serif" font-weight="600">{title}</text>
  <polyline fill="none" stroke="#1f77b4" stroke-width="2" points="{pts}"/>
  <line x1="{margin}" y1="{margin}" x2="{margin}" y2="{margin+h}" stroke="#333"/>
  <line x1="{margin}" y1="{margin+h}" x2="{margin+w}" y2="{margin+h}" stroke="#333"/>
</svg>
"""
    out.write_text(svg, encoding="utf-8")
    return out