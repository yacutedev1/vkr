"""Actor–critic MLP: tanh-mean * scale, диагональный Gaussian."""

from __future__ import annotations

import torch
import torch.nn as nn

from g1_task import ACTION_DIM, OBSERVATION_DIM


class ActorCritic(nn.Module):
    def __init__(
        self,
        obs_dim: int = OBSERVATION_DIM,
        act_dim: int = ACTION_DIM,
        *,
        hidden: int = 128,
        action_scale: float = 10.0,
        log_std_init: float = -1.0,
    ) -> None:
        super().__init__()
        if obs_dim <= 0 or act_dim <= 0 or hidden <= 0:
            raise ValueError("invalid dimensions")
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.action_scale = float(action_scale)

        self.backbone = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
        )
        self.mu_head = nn.Linear(hidden, act_dim)
        self.value_head = nn.Linear(hidden, 1)
        self.log_std = nn.Parameter(torch.full((act_dim,), float(log_std_init)))

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.backbone(obs)
        raw = self.mu_head(h)
        mean = torch.tanh(raw) * self.action_scale
        value = self.value_head(h).squeeze(-1)
        std = torch.exp(self.log_std)
        return mean, std, value

    @torch.no_grad()
    def act(self, obs: torch.Tensor, *, deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, std, value = self(obs)
        if deterministic:
            return mean, torch.zeros(obs.shape[0], device=obs.device), value
        dist = torch.distributions.Normal(mean, std)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(-1)
        return action, log_prob, value

    def evaluate_actions(
        self, obs: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, std, value = self(obs)
        dist = torch.distributions.Normal(mean, std)
        log_prob = dist.log_prob(actions).sum(-1)
        entropy = dist.entropy().sum(-1)
        return log_prob, entropy, value