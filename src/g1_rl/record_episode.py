"""Запись CPU-эпизода политики в ``RunLog`` для replay/sysid."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from g1_sim import load_scene, reset_episode, step
from g1_sim.episode import run_episode
from g1_rl.checkpoint import load_policy
from g1_task import StandBalance, TaskContract
from g1_twin.io import save_run


def record_policy_episode(
    checkpoint: str | Path,
    out_npz: str | Path,
    *,
    max_steps: int = 200,
    seed: int = 0,
    deterministic: bool = True,
) -> Path:
    policy, _meta = load_policy(checkpoint, map_location="cpu")
    policy.eval()
    model, data = load_scene()
    contract = TaskContract(model)
    task = StandBalance(model, contract=contract)
    np.random.seed(seed)

    def action_fn(obs, t: int):
        del t
        obs_t = torch.as_tensor(obs.as_vector(), dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            action, _, _ = policy.act(obs_t, deterministic=deterministic)
        return contract.make_action(action.squeeze(0).numpy())

    result = run_episode(
        model,
        data,
        contract=contract,
        max_steps=max_steps,
        action_fn=action_fn,
        task=task,
        task_name="stand_balance",
    )
    path = save_run(out_npz, result.run)
    return path