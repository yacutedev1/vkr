"""Gymnasium-подобная среда G1 на CPU MuJoCo (headless)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from g1_demo.props import load_scene_with_props
from g1_sim import load_scene, reset_episode, step
from g1_task import AvoidObstacles, StandBalance, TaskContract

from .scenario import ScenarioConfig, layout_for_scenario


@dataclass(frozen=True)
class StepResult:
    obs: np.ndarray
    reward: float
    terminated: bool
    truncated: bool
    info: dict[str, Any]


class G1Env:
    """Одна среда: reset/step без GUI."""

    def __init__(self, scenario: ScenarioConfig | None = None) -> None:
        self.scenario = scenario or ScenarioConfig()
        self.model: mujoco.MjModel
        self.data: mujoco.MjData
        self.contract: TaskContract
        self._task: StandBalance | AvoidObstacles | None = None
        self._step_index = 0
        self._load_world()

    def _load_world(self) -> None:
        sc = self.scenario
        layout = layout_for_scenario(sc)
        if layout is None:
            self.model, self.data = load_scene()
            self._task = StandBalance(self.model)
        else:
            self.model, self.data = load_scene_with_props(layout)
            self._task = AvoidObstacles(
                self.model,
                n_props=len(layout.props),
                goal_xy=sc.goal_xy,
            )
        self.contract = TaskContract(self.model)

    @property
    def observation_dim(self) -> int:
        return self.contract.observation_dim

    @property
    def action_dim(self) -> int:
        return self.contract.action_dim

    def reset(self, *, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.scenario = ScenarioConfig(
                task=self.scenario.task,
                seed=int(seed),
                goal_xy=self.scenario.goal_xy,
                with_box=self.scenario.with_box,
                max_episode_steps=self.scenario.max_episode_steps,
            )
            self._load_world()
        reset_episode(self.model, self.data)
        self._step_index = 0
        if isinstance(self._task, AvoidObstacles):
            self._task.on_reset(self.data)
        return self.contract.observe(self.data).as_vector()

    def step(self, action: np.ndarray) -> StepResult:
        if self._task is None:
            raise RuntimeError("env task not initialized")
        ctrl = np.asarray(action, dtype=float).reshape(-1)
        if ctrl.shape != (self.action_dim,):
            raise ValueError(f"action shape {ctrl.shape} != ({self.action_dim},)")
        self.data.ctrl[:] = ctrl
        step(self.model, self.data, n=1)
        self._step_index += 1
        reward = float(self._task.reward(self.data))
        terminated = False
        truncated = False
        status = "running"
        if isinstance(self._task, AvoidObstacles):
            if self._task.succeeded(self.data):
                terminated = True
                status = "success"
            elif self._task.fallen(self.data):
                terminated = True
                status = "fallen"
        elif self._task.fallen(self.data):
            terminated = True
            status = "fallen"
        if not terminated and self._step_index >= self.scenario.max_episode_steps:
            truncated = True
            status = "max_steps"
        obs = self.contract.observe(self.data).as_vector()
        return StepResult(
            obs=obs,
            reward=reward,
            terminated=terminated,
            truncated=truncated,
            info={"status": status, "step": self._step_index},
        )