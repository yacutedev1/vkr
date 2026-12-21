"""SVG-график throughput бенчмарка (без matplotlib)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .benchmark import BenchmarkResult


def write_benchmark_svg(
    path: Path | str,
    results: list[BenchmarkResult],
    *,
    title: str = "MuJoCo throughput (steps/s)",
    width: int = 720,
    height: int = 420,
    margin: int = 56,
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not results:
        raise ValueError("results must be non-empty")

    labels = []
    values = []
    for r in results:
        if r.mode == "sync":
            labels.append("sync (1 env)")
        else:
            labels.append(f"vector ×{r.n_envs}")
        values.append(float(r.steps_per_second))

    vmax = max(values) * 1.12 if max(values) > 0 else 1.0
    bar_area_w = width - 2 * margin
    bar_area_h = height - 2 * margin - 24
    n = len(results)
    gap = bar_area_w * 0.08 / max(n, 1)
    bar_w = (bar_area_w - gap * (n + 1)) / max(n, 1)

    bars: list[str] = []
    for i, (lab, val) in enumerate(zip(labels, values)):
        x = margin + gap + i * (bar_w + gap)
        h = (val / vmax) * bar_area_h if vmax > 0 else 0
        y = margin + bar_area_h - h
        bars.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{h:.1f}" '
            f'fill="#1f77b4" rx="4"/>'
        )
        bars.append(
            f'<text x="{x + bar_w / 2:.1f}" y="{margin + bar_area_h + 18:.1f}" '
            f'text-anchor="middle" font-size="12" font-family="Segoe UI,sans-serif">{lab}</text>'
        )
        bars.append(
            f'<text x="{x + bar_w / 2:.1f}" y="{y - 6:.1f}" text-anchor="middle" '
            f'font-size="11" font-family="Segoe UI,sans-serif">{val:.0f}</text>'
        )

    y_axis = (
        f'<line x1="{margin}" y1="{margin}" x2="{margin}" y2="{margin + bar_area_h}" '
        f'stroke="#333" stroke-width="1"/>'
        f'<text x="{margin - 8}" y="{margin + 4:.1f}" text-anchor="end" font-size="10" '
        f'font-family="Segoe UI,sans-serif">{vmax:.0f}</text>'
        f'<text x="{margin - 8}" y="{margin + bar_area_h:.1f}" text-anchor="end" '
        f'font-size="10" font-family="Segoe UI,sans-serif">0</text>'
    )

    svg = f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">
  <rect width="100%" height="100%" fill="#fafafa"/>
  <text x="{width / 2:.1f}" y="28" text-anchor="middle" font-size="16"
        font-family="Segoe UI,sans-serif" font-weight="600">{title}</text>
  {y_axis}
  {"".join(bars)}
</svg>
"""
    out.write_text(svg, encoding="utf-8")
    return out


def load_benchmark_json(path: Path | str) -> list[BenchmarkResult]:
    raw: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
    return [
        BenchmarkResult(
            mode=str(item["mode"]),
            n_envs=int(item["n_envs"]),
            total_steps=int(item["total_steps"]),
            wall_seconds=float(item["wall_seconds"]),
            steps_per_second=float(item["steps_per_second"]),
        )
        for item in raw.get("results", [])
    ]


def write_combined_svg(
    path: Path | str,
    series: list[tuple[str, list[BenchmarkResult]]],
    *,
    title: str = "Throughput: stand_balance vs avoid_obstacles",
    width: int = 800,
    height: int = 440,
) -> Path:
    """Grouped bars: для каждого n_envs две задачи рядом."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not series:
        raise ValueError("series empty")

    env_counts = sorted({r.n_envs for _, rs in series for r in rs})
    vmax = max(r.steps_per_second for _, rs in series for r in rs) * 1.15 or 1.0
    margin = 56
    bar_area_w = width - 2 * margin
    bar_area_h = height - 2 * margin - 28
    groups = len(env_counts)
    n_series = len(series)
    group_gap = bar_area_w * 0.06 / max(groups, 1)
    group_w = (bar_area_w - group_gap * (groups + 1)) / max(groups, 1)
    bar_w = group_w / (n_series + 0.5)
    colors = ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728")

    parts: list[str] = []
    for gi, n_env in enumerate(env_counts):
        gx = margin + group_gap + gi * (group_w + group_gap)
        parts.append(
            f'<text x="{gx + group_w / 2:.1f}" y="{margin + bar_area_h + 22:.1f}" '
            f'text-anchor="middle" font-size="11" font-family="Segoe UI,sans-serif">'
            f'{n_env} env(s)</text>'
        )
        for si, (name, rs) in enumerate(series):
            match = next((r for r in rs if r.n_envs == n_env), None)
            val = match.steps_per_second if match else 0.0
            x = gx + si * bar_w
            h = (val / vmax) * bar_area_h if vmax > 0 else 0
            y = margin + bar_area_h - h
            col = colors[si % len(colors)]
            parts.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w * 0.9:.1f}" height="{h:.1f}" '
                f'fill="{col}" rx="3"/>'
            )

    legend_y = 40
    for si, (name, _) in enumerate(series):
        col = colors[si % len(colors)]
        lx = margin + si * 180
        parts.append(
            f'<rect x="{lx}" y="{legend_y}" width="14" height="14" fill="{col}"/>'
            f'<text x="{lx + 20}" y="{legend_y + 12}" font-size="12" '
            f'font-family="Segoe UI,sans-serif">{name}</text>'
        )

    svg = f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">
  <rect width="100%" height="100%" fill="#fafafa"/>
  <text x="{width / 2:.1f}" y="24" text-anchor="middle" font-size="16"
        font-family="Segoe UI,sans-serif" font-weight="600">{title}</text>
  <line x1="{margin}" y1="{margin}" x2="{margin}" y2="{margin + bar_area_h}"
        stroke="#333" stroke-width="1"/>
  {"".join(parts)}
</svg>
"""
    out.write_text(svg, encoding="utf-8")
    return out