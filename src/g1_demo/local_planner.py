"""Локальный планировщик: waypoint offset вокруг props для Unitree cmd velocity.

Реактивный 2D-планировщик: если отрезок robot→goal пересекает диск препятствия
(footprint props + радиус робота), цель команды смещается на ближайшую
свободную касательную точку — робот объезжает куб, а не идёт в него.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from g1_demo.props import Prop

# Полуширина корпуса G1 + запас на раскачку рук при ходьбе.
DEFAULT_ROBOT_RADIUS = 0.32
DEFAULT_CLEARANCE = 0.12


@dataclass(frozen=True)
class ObstacleDisk:
    """Круг в плоскости XY (центр + радиус с учётом clearance)."""

    x: float
    y: float
    radius: float

    def contains(self, px: float, py: float, *, inflate: float = 0.0) -> bool:
        return math.hypot(px - self.x, py - self.y) <= self.radius + inflate


def prop_footprint_radius(prop: Prop) -> float:
    """Радиус диска, покрывающего footprint props в XY."""
    if prop.type == "box":
        # Ориентированный ящик → описанная окружность half-extents.
        return math.hypot(float(prop.size[0]), float(prop.size[1]))
    if prop.type == "cylinder":
        return float(prop.size[0])
    # sphere
    return float(prop.size[0])


def obstacles_from_props(
    props: Sequence[Prop],
    *,
    positions_xy: Sequence[tuple[float, float]] | None = None,
    robot_radius: float = DEFAULT_ROBOT_RADIUS,
    clearance: float = DEFAULT_CLEARANCE,
) -> list[ObstacleDisk]:
    """Собрать диски препятствий из layout (опционально с live mocap XY)."""
    out: list[ObstacleDisk] = []
    for i, prop in enumerate(props):
        if positions_xy is not None and i < len(positions_xy):
            x, y = float(positions_xy[i][0]), float(positions_xy[i][1])
        else:
            x, y = float(prop.pos[0]), float(prop.pos[1])
        r = prop_footprint_radius(prop) + float(robot_radius) + float(clearance)
        out.append(ObstacleDisk(x=x, y=y, radius=max(r, 1e-3)))
    return out


def _closest_point_on_segment(
    ax: float, ay: float, bx: float, by: float, px: float, py: float
) -> tuple[float, float, float]:
    """Ближайшая точка на отрезке AB к P; возвращает (qx, qy, t∈[0,1])."""
    abx, aby = bx - ax, by - ay
    apx, apy = px - ax, py - ay
    ab2 = abx * abx + aby * aby
    if ab2 < 1e-18:
        return ax, ay, 0.0
    t = max(0.0, min(1.0, (apx * abx + apy * aby) / ab2))
    return ax + t * abx, ay + t * aby, t


def segment_hits_disk(
    ax: float,
    ay: float,
    bx: float,
    by: float,
    disk: ObstacleDisk,
    *,
    inflate: float = 0.0,
) -> bool:
    """True, если отрезок AB проходит сквозь диск (с доп. inflate)."""
    r = disk.radius + inflate
    qx, qy, _ = _closest_point_on_segment(ax, ay, bx, by, disk.x, disk.y)
    return math.hypot(qx - disk.x, qy - disk.y) <= r


def path_clear(
    ax: float,
    ay: float,
    bx: float,
    by: float,
    obstacles: Sequence[ObstacleDisk],
    *,
    inflate: float = 0.0,
) -> bool:
    return not any(
        segment_hits_disk(ax, ay, bx, by, o, inflate=inflate) for o in obstacles
    )


def _tangent_points(
    px: float, py: float, disk: ObstacleDisk, *, pad: float = 0.05
) -> list[tuple[float, float]]:
    """Две точки касания с окружностью (радиус + pad), извне точки P."""
    cx, cy, r = disk.x, disk.y, disk.radius + pad
    dx, dy = px - cx, py - cy
    d = math.hypot(dx, dy)
    if d < 1e-9:
        return [(cx + r, cy), (cx - r, cy), (cx, cy + r), (cx, cy - r)]
    if d <= r:
        # Внутри/на диске — выталкиваем по радиали + перпендикуляр.
        ux, uy = dx / (d + 1e-9), dy / (d + 1e-9)
        ox, oy = -uy, ux
        edge = r + 0.02
        return [
            (cx + ux * edge, cy + uy * edge),
            (cx + ox * edge, cy + oy * edge),
            (cx - ox * edge, cy - oy * edge),
        ]
    # Точки касания: угол центра → P ± acos(r/d).
    ang = math.atan2(dy, dx)
    beta = math.acos(min(1.0, max(-1.0, r / d)))
    return [
        (cx + r * math.cos(ang + beta), cy + r * math.sin(ang + beta)),
        (cx + r * math.cos(ang - beta), cy + r * math.sin(ang - beta)),
    ]


def _path_length(points: Sequence[tuple[float, float]]) -> float:
    total = 0.0
    for i in range(len(points) - 1):
        total += math.hypot(points[i + 1][0] - points[i][0], points[i + 1][1] - points[i][1])
    return total


def plan_waypoint(
    start_xy: tuple[float, float],
    goal_xy: tuple[float, float],
    obstacles: Sequence[ObstacleDisk],
    *,
    prefer_side: float | None = None,
) -> tuple[float, float]:
    """Следующая точка команды: goal, если путь свободен, иначе offset вокруг props.

    ``prefer_side``: знак (цель.y − старт) или явный ±1, чтобы стабилизировать сторону объезда.
    """
    sx, sy = float(start_xy[0]), float(start_xy[1])
    gx, gy = float(goal_xy[0]), float(goal_xy[1])
    if not obstacles:
        return gx, gy
    if path_clear(sx, sy, gx, gy, obstacles):
        return gx, gy

    # Ближайшее блокирующее препятствие по t на отрезке.
    blockers: list[tuple[float, ObstacleDisk]] = []
    for obs in obstacles:
        if segment_hits_disk(sx, sy, gx, gy, obs):
            _, _, t = _closest_point_on_segment(sx, sy, gx, gy, obs.x, obs.y)
            blockers.append((t, obs))
    if not blockers:
        return gx, gy
    blockers.sort(key=lambda item: item[0])
    primary = blockers[0][1]

    candidates = _tangent_points(sx, sy, primary)
    # Также точки «сбоку» от препятствия вдоль перпендикуляра к goal.
    gdx, gdy = gx - sx, gy - sy
    glen = math.hypot(gdx, gdy) + 1e-9
    nx, ny = -gdy / glen, gdx / glen
    side = prefer_side
    if side is None:
        # Предпочитаем сторону, где цель уже смещена, иначе +Y.
        side = 1.0 if (gy - primary.y) >= 0.0 else -1.0
    side = 1.0 if side >= 0.0 else -1.0
    for mul in (1.05, 1.25):
        candidates.append(
            (
                primary.x + side * nx * primary.radius * mul,
                primary.y + side * ny * primary.radius * mul,
            )
        )
        candidates.append(
            (
                primary.x - side * nx * primary.radius * mul,
                primary.y - side * ny * primary.radius * mul,
            )
        )

    best: tuple[float, float] | None = None
    best_cost = float("inf")
    for cx, cy in candidates:
        # Не выбираем точку внутри других дисков.
        if any(o.contains(cx, cy, inflate=-0.02) for o in obstacles):
            continue
        # Путь до waypoint должен быть свободнее прямого.
        if not path_clear(sx, sy, cx, cy, obstacles, inflate=-0.02):
            # чуть мягче: разрешаем если не бьёт primary сильно иначе
            if segment_hits_disk(sx, sy, cx, cy, primary, inflate=-0.05):
                continue
        cost = _path_length([(sx, sy), (cx, cy), (gx, gy)])
        # Штраф, если от waypoint к цели всё ещё через primary — ок, следующий тик поправит.
        if segment_hits_disk(cx, cy, gx, gy, primary):
            cost += 0.35
        # Предпочтение выбранной стороны.
        side_dot = (cx - primary.x) * (side * nx) + (cy - primary.y) * (side * ny)
        if side_dot < 0:
            cost += 0.4
        if cost < best_cost:
            best_cost = cost
            best = (cx, cy)

    if best is None:
        # Fallback: жёсткий боковой offset.
        return (
            primary.x + side * nx * (primary.radius + 0.15),
            primary.y + side * ny * (primary.radius + 0.15),
        )
    return best
