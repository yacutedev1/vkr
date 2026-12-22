"""Пример Python-политики Hopper: нулевые действия."""

from __future__ import annotations

import numpy as np

ROBOT = "hopper"
ACTION_DIM = 3


def act(obs):
    _ = obs
    return np.zeros(ACTION_DIM, dtype=np.float32)
