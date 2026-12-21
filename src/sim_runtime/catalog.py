"""Каталог роботов и режимов runtime."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

RobotId = Literal["ant", "g1"]


@dataclass(frozen=True)
class RobotSpec:
    id: RobotId
    title: str
    observation_dim: int
    action_dim: int
    contract_version: str


def get_robot(robot_id: str) -> RobotSpec:
    rid = robot_id.strip().lower()
    if rid == "ant":
        from ant_env import ACTION_DIM, CONTRACT_VERSION, OBSERVATION_DIM

        return RobotSpec(
            id="ant",
            title="MuJoCo Ant (locomotion lab)",
            observation_dim=OBSERVATION_DIM,
            action_dim=ACTION_DIM,
            contract_version=CONTRACT_VERSION,
        )
    if rid == "g1":
        from g1_task import ACTION_DIM, CONTRACT_VERSION, OBSERVATION_DIM

        return RobotSpec(
            id="g1",
            title="Unitree G1 29 DOF",
            observation_dim=OBSERVATION_DIM,
            action_dim=ACTION_DIM,
            contract_version=CONTRACT_VERSION,
        )
    raise ValueError(f"unknown robot {robot_id!r}; expected ant|g1")