"""Заглушка будущего ROS 2 / unitree_hg транспорта.

Импорт этого модуля безопасен без установленного ROS. Реальные вызовы
поднимают ``NotImplementedError`` с подсказкой, куда подключать драйвер.
"""

from __future__ import annotations

from g1_deploy.interface import DeployContract, DeployRate
from g1_task.contract import Action, Observation


class Ros2UnitreeHgTransport:
    """Черновик: DDS/ROS 2 мост к Unitree G1 (unitree_hg).

    Не импортирует ``rclpy`` / SDK — ежедневное демо от этого не зависит.
    """

    def __init__(
        self,
        *,
        contract: DeployContract | None = None,
        topic_lowstate: str = "/lowstate",
        topic_lowcmd: str = "/lowcmd",
    ) -> None:
        self.contract = contract or DeployContract(
            transport="ros2_unitree_hg",
            rate=DeployRate(control_hz=500.0, timestep_s=0.002),
        )
        self.topic_lowstate = topic_lowstate
        self.topic_lowcmd = topic_lowcmd

    def connect(self) -> None:
        raise NotImplementedError(
            "ROS 2 / unitree_hg ещё не подключён. "
            "Сохраните DeployContract (obs/action/rate) и подставьте SDK позже. "
            f"topics: state={self.topic_lowstate} cmd={self.topic_lowcmd}"
        )

    def read_observation(self) -> Observation:
        raise NotImplementedError("Ros2UnitreeHgTransport.read_observation: нужен ROS 2")

    def write_action(self, action: Action) -> None:
        raise NotImplementedError("Ros2UnitreeHgTransport.write_action: нужен ROS 2")

    def close(self) -> None:
        return None
