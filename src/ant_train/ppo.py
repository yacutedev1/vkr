"""Компактный PPO (PyTorch) для непрерывных действий."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Normal


def _mlp(sizes: list[int], activation=nn.Tanh) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(activation())
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden: int = 256,
        log_std_init: float = -0.5,
    ) -> None:
        super().__init__()
        self.actor = _mlp([obs_dim, hidden, hidden, act_dim])
        self.critic = _mlp([obs_dim, hidden, hidden, 1])
        # Меньше шума на Ant: иначе политика срывается в рывок и падает.
        self.log_std = nn.Parameter(torch.full((act_dim,), float(log_std_init)))

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Без tanh на mean: иначе политика «сжимается» и плохо исследует.
        # Ограничение действий — clip в env / при sample.
        mean = self.actor(obs)
        value = self.critic(obs).squeeze(-1)
        return mean, value

    def _dist(self, obs: torch.Tensor) -> tuple[Normal, torch.Tensor]:
        mean, value = self.forward(obs)
        log_std = self.log_std.clamp(-5.0, 2.0)
        std = log_std.exp().expand_as(mean)
        return Normal(mean, std), value

    def act(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dist, value = self._dist(obs)
        # Сырой sample для log_prob; clip только при подаче в среду.
        action = dist.sample()
        logp = dist.log_prob(action).sum(-1)
        return action, logp, value

    def evaluate(
        self, obs: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dist, value = self._dist(obs)
        logp = dist.log_prob(actions).sum(-1)
        entropy = dist.entropy().sum(-1)
        return logp, value, entropy