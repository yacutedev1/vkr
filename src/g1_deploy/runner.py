"""Исполнение PyTorch-политики через слой деплоя + журнал для двойника."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch

from g1_rl.checkpoint import load_policy
from g1_task.contract import Action
from g1_twin.io import save_run
from g1_twin.log import RunLog

from .safety import Watchdog, clip_ctrl_to_model, safe_stop_ctrl
from .sim_transport import SimCpuTransport

StopReason = Literal["max_steps", "fallen", "watchdog", "ok"]


@dataclass(frozen=True)
class DeployRunResult:
    log_path: Path
    steps: int
    stop_reason: StopReason
    episode_return: float


def run_policy_in_sim(
    checkpoint: str | Path,
    out_npz: str | Path,
    *,
    max_steps: int = 400,
    deterministic: bool = True,
    max_wall_time_s: float | None = 120.0,
) -> DeployRunResult:
    if max_steps < 1:
        raise ValueError("max_steps must be >= 1")

    policy, _meta = load_policy(checkpoint, map_location="cpu")
    policy.eval()
    transport = SimCpuTransport()
    watchdog = Watchdog(max_wall_time_s=max_wall_time_s)
    task = transport.task

    initial_qpos = np.array(transport.data.qpos, copy=True)
    initial_qvel = np.array(transport.data.qvel, copy=True)
    commands: list[np.ndarray] = []
    times: list[float] = []
    qpos_rows: list[np.ndarray] = []
    qvel_rows: list[np.ndarray] = []
    ep_return = 0.0
    stop: StopReason = "ok"
    steps_done = 0

    try:
        for _t in range(max_steps):
            if watchdog.tripped(sim_time_s=transport.sim_time_s):
                stop = "watchdog"
                transport.data.ctrl[:] = safe_stop_ctrl(transport.model)
                break
            if transport.fallen():
                stop = "fallen"
                transport.data.ctrl[:] = safe_stop_ctrl(transport.model)
                break

            obs = transport.read_observation()
            obs_t = torch.as_tensor(obs.as_vector(), dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                action_t, _, _ = policy.act(obs_t, deterministic=deterministic)
            raw = action_t.squeeze(0).cpu().numpy()
            clipped = clip_ctrl_to_model(transport.model, raw)
            transport.write_action(Action(ctrl=clipped))
            transport.physics_step(1)

            commands.append(clipped.copy())
            times.append(float(transport.data.time))
            qpos_rows.append(np.array(transport.data.qpos, copy=True))
            qvel_rows.append(np.array(transport.data.qvel, copy=True))
            ep_return += float(task.reward(transport.data, ctrl=clipped))
            steps_done += 1
        else:
            stop = "max_steps"

        cmds = np.stack(commands, axis=0) if commands else np.zeros((0, transport.model.nu))
        run = RunLog(
            nq=int(transport.model.nq),
            nv=int(transport.model.nv),
            nu=int(transport.model.nu),
            timestep=float(transport.model.opt.timestep),
            initial_qpos=initial_qpos,
            initial_qvel=initial_qvel,
            commands=cmds,
            times=np.asarray(times, dtype=float),
            qpos=np.stack(qpos_rows, axis=0) if qpos_rows else np.zeros((0, transport.model.nq)),
            qvel=np.stack(qvel_rows, axis=0) if qvel_rows else np.zeros((0, transport.model.nv)),
        )
        path = save_run(out_npz, run)
        return DeployRunResult(
            log_path=path,
            steps=steps_done,
            stop_reason=stop,
            episode_return=ep_return,
        )
    finally:
        transport.close()