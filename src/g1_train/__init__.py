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
