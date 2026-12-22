"""Пример Python-политики G1: нулевой torque (робот падает — только для теста загрузки).

Для демо стойки используйте политику stand в G1 viewer.
Контракт: act(obs) -> np.ndarray shape (29,)
"""

from __future__ import annotations

import numpy as np

ROBOT = "g1"
ACTION_DIM = 29


def act(obs):
    _ = obs
    return np.zeros(ACTION_DIM, dtype=np.float32)
