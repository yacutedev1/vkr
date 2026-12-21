"""Конфигурация сценария: задача, seed, goal, props (domain randomization)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from g1_demo.props import Prop, PropLayout

TaskName = Literal["stand_balance", "avoid_obstacles"]


@dataclass(frozen=True)
class ScenarioConfig:
    """Один воспроизводимый сценарий для env / worker."""

    task: TaskName = "stand_balance"
    seed: int = 0
    goal_xy: tuple[float, float] = (2.0, 0.0)
    with_box: bool = True
    max_episode_steps: int = 100

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["goal_xy"] = [float(self.goal_xy[0]), float(self.goal_xy[1])]
        return d

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ScenarioConfig:
        goal = raw.get("goal_xy", (2.0, 0.0))
        if isinstance(goal, (list, tuple)) and len(goal) == 2:
            goal_xy = (float(goal[0]), float(goal[1]))
        else:
            goal_xy = (2.0, 0.0)
        return cls(
            task=raw.get("task", "stand_balance"),  # type: ignore[arg-type]
            seed=int(raw.get("seed", 0)),
            goal_xy=goal_xy,
            with_box=bool(raw.get("with_box", True)),
            max_episode_steps=int(raw.get("max_episode_steps", 100)),
        )


def layout_for_scenario(scenario: ScenarioConfig) -> PropLayout | None:
    """Props для avoid_obstacles; для stand_balance — базовая сцена без props."""
    if scenario.task != "avoid_obstacles":
        return None
    layout = PropLayout()
    if not scenario.with_box:
        return layout
    rng = np.random.default_rng(int(scenario.seed))
    # Небольшая domain randomization: позиция коробки от seed.
    x = 0.8 + float(rng.uniform(0.0, 1.2))
    y = float(rng.uniform(-0.6, 0.6))
    layout.add(
        Prop(
            id="box_1",
            type="box",
            pos=(x, y, 0.25),
            size=(0.2, 0.2, 0.25),
        )
    )
    return layout


def save_scenario(path: Path | str, scenario: ScenarioConfig) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scenario.to_dict(), indent=2), encoding="utf-8")
    return out


def load_scenario(path: Path | str) -> ScenarioConfig:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return ScenarioConfig.from_dict(raw)