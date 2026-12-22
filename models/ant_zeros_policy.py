"""Пример Python-политики Ant: нулевые действия (стоит на месте).

Контракт Sim Lab:
    act(obs) -> np.ndarray shape (8,)
"""

from __future__ import annotations

import numpy as np

ROBOT = "ant"
ACTION_DIM = 8


def act(obs):
    _ = obs
    return np.zeros(ACTION_DIM, dtype=np.float32)
