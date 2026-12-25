"""PPO на GPU для пакетной среды Warp."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .checkpoint import load_policy, save_policy
from .network import ActorCritic

if TYPE_CHECKING:
    from .ppo import PpoConfig

__all__ = [
    "ActorCritic",
    "PpoConfig",
    "load_policy",
    "save_policy",
    "train_ppo",
]


def __getattr__(name: str):
    if name in ("PpoConfig", "train_ppo"):
        from .ppo import PpoConfig, train_ppo

        return {"PpoConfig": PpoConfig, "train_ppo": train_ppo}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")