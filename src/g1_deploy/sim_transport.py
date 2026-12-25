"""CPU MuJoCo как транспорт деплоя (тот же контракт, что на роботе)."""

from __future__ import annotations

import mujoco

from g1_sim.sim import load_scene, step
from g1_task import StandBalance, TaskContract
from g1_task.contract import Action, Observation

from .interface import DeployContract, DeployRate, RobotTransport


class SimCpuTransport:
    """Читает obs из ``MjData``, пишет ``ctrl``, шагает симуляцию."""

    def __init__(self, contract: DeployContract | None = None) -> None:
        model, data = load_scene()
        self.model = model
        self.data = data
        rate = DeployRate.from_timestep(float(model.opt.timestep))
        self.contract = contract or DeployContract(
            rate=rate,
            transport="sim_cpu",
        )
        self.task_contract = TaskContract(model)
        self.task = StandBalance(model, contract=self.task_contract)
        mujoco.mj_resetData(model, data)
        mujoco.mj_forward(model, data)
        self._closed = False

    def read_observation(self) -> Observation:
        if self._closed:
            raise RuntimeError("SimCpuTransport closed")
        return self.task_contract.observe(self.data)

    def write_action(self, action: Action) -> None:
        if self._closed:
            raise RuntimeError("SimCpuTransport closed")
        self.data.ctrl[:] = action.ctrl

    def physics_step(self, n: int = 1) -> None:
        step(self.model, self.data, n=n)

    def fallen(self) -> bool:
        return self.task.fallen(self.data)

    @property
    def sim_time_s(self) -> float:
        return float(self.data.time)

    def close(self) -> None:
        self._closed = True


# structurally implements RobotTransport
_: RobotTransport = SimCpuTransport  # type: ignore[misc]