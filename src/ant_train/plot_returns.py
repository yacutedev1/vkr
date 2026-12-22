"""SVG кривая обучения (episode return)."""

from __future__ import annotations

from pathlib import Path


def _moving_average(values: list[float], window: int) -> list[float]:
    if window <= 1 or len(values) < 2:
        return list(values)
    w = min(window, len(values))
    out: list[float] = []
    s = 0.0
    for i, v in enumerate(values):
        s += v
        if i >= w:
            s -= values[i - w]
            out.append(s / w)
        else:
            out.append(s / (i + 1))
    return out


def write_return_curve_svg(
    path: Path | str,
    episodes: list[int],
    returns: list[float],
    *,
    title: str = "Ant PPO: episode return",
    width: int = 720,
    height: int = 400,
    margin: int = 56,
    smooth: int = 25,
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not episodes:
        out.write_text(
            "<svg xmlns='http://www.w3.org/2000/svg' width='720' height='80'>"
            "<text x='20' y='40' font-family='Segoe UI,sans-serif'>нет эпизодов</text>"
            "</svg>",
            encoding="utf-8",
        )
        return out

    # Если эпизодов очень много — прореживаем для SVG.
    max_pts = 800
    if len(episodes) > max_pts:
        step = len(episodes) // max_pts
        episodes = episodes[::step]
        returns = returns[::step]

    smooth_ret = _moving_average(returns, smooth)
    xmin, xmax = float(min(episodes)), float(max(episodes))
    ymin, ymax = float(min(smooth_ret + returns)), float(max(smooth_ret + returns))
    if xmax <= xmin:
        xmax = xmin + 1.0
    if abs(ymax - ymin) < 1e-6:
        ymax = ymin + 1.0
    pad = 0.08 * (ymax - ymin)
    ymin -= pad
    ymax += pad

    w = width - 2 * margin
    h = height - 2 * margin

    def sx(ep: float) -> float:
        return margin + (ep - xmin) / (xmax - xmin) * w

    def sy(ret: float) -> float:
        return margin + (ymax - ret) / (ymax - ymin) * h

    raw_pts = " ".join(f"{sx(float(e)):.1f},{sy(r):.1f}" for e, r in zip(episodes, returns))
    sm_pts = " ".join(
        f"{sx(float(e)):.1f},{sy(r):.1f}" for e, r in zip(episodes, smooth_ret)
    )

    y_ticks = [ymin, (ymin + ymax) / 2, ymax]
    x_ticks = [xmin, (xmin + xmax) / 2, xmax]
    tick_svg = []
    for yt in y_ticks:
        yy = sy(yt)
        tick_svg.append(
            f'<line x1="{margin-4}" y1="{yy:.1f}" x2="{margin}" y2="{yy:.1f}" stroke="#333"/>'
            f'<text x="{margin-8}" y="{yy+4:.1f}" text-anchor="end" font-size="11" '
            f'font-family="Segoe UI,sans-serif">{yt:.1f}</text>'
        )
    for xt in x_ticks:
        xx = sx(xt)
        tick_svg.append(
            f'<line x1="{xx:.1f}" y1="{margin+h}" x2="{xx:.1f}" y2="{margin+h+4}" stroke="#333"/>'
            f'<text x="{xx:.1f}" y="{margin+h+18}" text-anchor="middle" font-size="11" '
            f'font-family="Segoe UI,sans-serif">{xt:.0f}</text>'
        )

    svg = f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">
  <rect width="100%" height="100%" fill="#fafafa"/>
  <text x="{width/2:.0f}" y="28" text-anchor="middle" font-size="16"
        font-family="Segoe UI,sans-serif" font-weight="600">{title}</text>
  <text x="{width/2:.0f}" y="{height-8}" text-anchor="middle" font-size="12"
        font-family="Segoe UI,sans-serif" fill="#444">episode</text>
  <text x="16" y="{height/2:.0f}" text-anchor="middle" font-size="12"
        font-family="Segoe UI,sans-serif" fill="#444"
        transform="rotate(-90 16 {height/2:.0f})">return</text>
  <polyline fill="none" stroke="#9ecae1" stroke-width="1" points="{raw_pts}"/>
  <polyline fill="none" stroke="#1f77b4" stroke-width="2.5" points="{sm_pts}"/>
  <line x1="{margin}" y1="{margin}" x2="{margin}" y2="{margin+h}" stroke="#333"/>
  <line x1="{margin}" y1="{margin+h}" x2="{margin+w}" y2="{margin+h}" stroke="#333"/>
  {''.join(tick_svg)}
  <text x="{margin+w-4}" y="{margin+14}" text-anchor="end" font-size="11"
        font-family="Segoe UI,sans-serif" fill="#1f77b4">сглажено (окно {smooth})</text>
</svg>
"""
    out.write_text(svg, encoding="utf-8")
    return out
