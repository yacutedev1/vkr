"""Цикл эпизода: g1_sim + g1_task + g1_twin; done = max_steps или падение."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import mujoco
import numpy as np

from g1_sim.sim import step
from g1_task import Action, Observation, StandBalance, TaskContract
from g1_twin.log import RunLog

PolicyName = Literal["zeros", "hold"]
ActionFn = Callable[[Observation, int], Action]
TaskName = Literal["none", "stand_balance"]


@dataclass(frozen=True)
class EpisodeResult:
    """Журнал прогона и метрики MVP-задачи (если включена)."""

    run: RunLog
    task: TaskName
    rewards: np.ndarray
    episode_return: float
    status: str
    steps: int


__all__ = [
    "ActionFn",
    "EpisodeResult",
    "PolicyName",
    "TaskName",
    "episode_done",
    "reset_episode",
    "run_episode",
]


def reset_episode(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Сбросить ``MjData`` к ключу модели и прогнать ``mj_forward``."""
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)


def episode_done(
    step_index: int,
    max_steps: int,
    *,
    task: StandBalance | None = None,
    data: mujoco.MjData | None = None,
) -> bool:
    """Конец: ``max_steps`` и, при MVP-задаче, падение."""
    if max_steps < 0:
        raise ValueError("max_steps must be >= 0")
    if task is not None:
        if data is None:
            raise ValueError("data is required when task is set")
        return task.done(data, step_index, max_steps)
    return step_index >= max_steps


def _policy_fn(
    contract: TaskContract,
    name: PolicyName,
    hold_ctrl: np.ndarray,
) -> ActionFn:
    zeros = np.zeros(contract.action_dim, dtype=float)

    def zeros_fn(_obs: Observation, _t: int) -> Action:
        return contract.make_action(zeros)

    def hold_fn(_obs: Observation, _t: int) -> Action:
        return contract.make_action(hold_ctrl)

    if name == "zeros":
        return zeros_fn
    if name == "hold":
        return hold_fn
    raise ValueError(f"unknown policy {name!r}; expected 'zeros' or 'hold'")


def run_episode(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    contract: TaskContract | None = None,
    *,
    max_steps: int,
    policy: PolicyName = "zeros",
    action_fn: ActionFn | None = None,
    reset: bool = True,
    task: StandBalance | None = None,
    task_name: TaskName = "none",
) -> EpisodeResult:
    """Эпизод: reset → observe → action → step → журнал.

    Без задачи конец только по ``max_steps``, награды нули, ``status='max_steps'``
    (или ``ok`` при ``max_steps=0``). С ``StandBalance`` — награда за устойчивость
    и досрочное завершение при падении.
    """
    if max_steps < 0:
        raise ValueError("max_steps must be >= 0")
    if task is not None and task_name == "none":
        task_name = "stand_balance"
    if task_name == "stand_balance" and task is None:
        task = StandBalance(model, contract=contract)
    if task is not None and contract is None:
        contract = task.contract
    if contract is None:
        contract = TaskContract(model)

    if reset:
        reset_episode(model, data)

    if action_fn is None:
        hold_ctrl = np.array(data.ctrl, dtype=float, copy=True)
        action_fn = _policy_fn(contract, policy, hold_ctrl)

    initial_qpos = np.array(data.qpos, dtype=float, copy=True)
    initial_qvel = np.array(data.qvel, dtype=float, copy=True)

    commands: list[np.ndarray] = []
    times: list[float] = []
    qpos_rows: list[np.ndarray] = []
    qvel_rows: list[np.ndarray] = []
    rewards: list[float] = []

    step_index = 0
    status = "ok"
    while not episode_done(step_index, max_steps, task=task, data=data):
        obs = contract.observe(data)
        action = action_fn(obs, step_index)
        data.ctrl[:] = action.ctrl
        step(model, data, n=1)
        commands.append(np.array(action.ctrl, dtype=float, copy=True))
        times.append(float(data.time))
        qpos_rows.append(np.array(data.qpos, dtype=float, copy=True))
        qvel_rows.append(np.array(data.qvel, dtype=float, copy=True))
        if task is not None:
            rewards.append(float(task.reward(data, ctrl=action.ctrl)))
        else:
            rewards.append(0.0)
        step_index += 1
        if task is not None and task.fallen(data):
            status = "fallen"
            break

    if status != "fallen":
        if step_index >= max_steps:
            status = "max_steps"
        else:
            status = "ok"

    if not commands:
        cmds = np.zeros((0, model.nu), dtype=float)
        traj_times = np.zeros((0,), dtype=float)
        traj_qpos = np.zeros((0, model.nq), dtype=float)
        traj_qvel = np.zeros((0, model.nv), dtype=float)
        reward_arr = np.zeros((0,), dtype=float)
    else:
        cmds = np.stack(commands, axis=0)
        traj_times = np.asarray(times, dtype=float)
        traj_qpos = np.stack(qpos_rows, axis=0)
        traj_qvel = np.stack(qvel_rows, axis=0)
        reward_arr = np.asarray(rewards, dtype=float)

    run = RunLog(
        nq=int(model.nq),
        nv=int(model.nv),
        nu=int(model.nu),
        timestep=float(model.opt.timestep),
        initial_qpos=initial_qpos,
        initial_qvel=initial_qvel,
        commands=cmds,
        times=traj_times,
        qpos=traj_qpos,
        qvel=traj_qvel,
    )
    return EpisodeResult(
        run=run,
        task=task_name if task is not None else "none",
        rewards=reward_arr,
        episode_return=float(reward_arr.sum()) if reward_arr.size else 0.0,
        status=status,
        steps=int(run.n_steps),
    )
