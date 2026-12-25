"""Черновик слоя деплоя G1: тот же task contract, без обязательного ROS 2."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .interface import DeployContract, DeployRate, DeployStub, RobotTransport
from .sim_transport import SimCpuTransport

if TYPE_CHECKING:
    from .runner import DeployRunResult

__all__ = [
    "DeployContract",
    "DeployRate",
    "DeployRunResult",
    "DeployStub",
    "RobotTransport",
    "SimCpuTransport",
    "run_policy_in_sim",
]


def __getattr__(name: str):
    if name == "DeployRunResult":
        from .runner import DeployRunResult

        return DeployRunResult
    if name == "run_policy_in_sim":
        from .runner import run_policy_in_sim

        return run_policy_in_sim
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")