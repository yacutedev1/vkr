"""Черновик слоя деплоя G1: тот же task contract, без обязательного ROS 2."""

from .interface import DeployContract, DeployRate, DeployStub, RobotTransport
from .runner import DeployRunResult, run_policy_in_sim
from .sim_transport import SimCpuTransport

__all__ = [
    "DeployContract",
    "DeployRate",
    "DeployRunResult",
    "DeployStub",
    "RobotTransport",
    "SimCpuTransport",
    "run_policy_in_sim",
]
