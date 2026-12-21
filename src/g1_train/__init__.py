"""Демонстрационный CPU-trainer политики для StandBalance (ВКР).

Минимальный on-policy REINFORCE с value-baseline на numpy MLP.
Без Warp/GPU/torch — не SOTA, только smoke и показ загрузки в демо.
"""

from .checkpoint import load_checkpoint, save_checkpoint
from .policy import MlpPolicy, policy_action_fn
from .reinforce import (
    TrainConfig,
    TrainResult,
    eval_avoid_obstacles,
    eval_stand_balance,
    train_avoid_obstacles,
    train_stand_balance,
)

__all__ = [
    "MlpPolicy",
    "TrainConfig",
    "TrainResult",
    "eval_avoid_obstacles",
    "eval_stand_balance",
    "load_checkpoint",
    "policy_action_fn",
    "save_checkpoint",
    "train_avoid_obstacles",
    "train_stand_balance",
]


def __getattr__(name: str):
    if name in ("G1PPOConfig", "train_g1_ppo"):
        from .ppo_g1 import G1PPOConfig, train_g1_ppo

        return G1PPOConfig if name == "G1PPOConfig" else train_g1_ppo
    raise AttributeError(name)
