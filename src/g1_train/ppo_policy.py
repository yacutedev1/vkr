"""Обёртка PyTorch PPO для демо (тот же API что ``MlpPolicy.act``)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ant_train.ppo import ActorCritic
from g1_task import ACTION_DIM, OBSERVATION_DIM


class G1PpoPolicy:
    """Детерминированный mean-action для ``g1_demo``."""

    def __init__(self, network: ActorCritic, *, action_scale: float = 10.0) -> None:
        self.network = network
        self.action_scale = float(action_scale)
        self.network.eval()

    def act(
        self,
        obs: np.ndarray,
        *,
        deterministic: bool = True,
    ) -> tuple[np.ndarray, float, float]:
        del deterministic
        with torch.no_grad():
            x = torch.as_tensor(obs, dtype=torch.float32).reshape(-1)
            mean, _val = self.network(x.unsqueeze(0))
            action = mean.squeeze(0).numpy() * self.action_scale
        return np.asarray(action, dtype=float), 0.0, 0.0

    @classmethod
    def load(cls, path: Path | str) -> tuple[G1PpoPolicy, dict]:
        data = torch.load(Path(path), map_location="cpu", weights_only=False)
        obs_dim = int(data.get("obs_dim", OBSERVATION_DIM))
        act_dim = int(data.get("act_dim", ACTION_DIM))
        hidden = int(data.get("hidden", 256))
        action_scale = float(data.get("action_scale", 10.0))
        net = ActorCritic(obs_dim, act_dim, hidden=hidden)
        net.load_state_dict(data["policy"])
        meta = {
            "robot": data.get("robot", "g1"),
            "task": data.get("task", ""),
            "format": "g1_ppo_pt",
        }
        return cls(net, action_scale=action_scale), meta