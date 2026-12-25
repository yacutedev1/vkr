"""Smoke-тесты пакетной среды Warp (требуют CUDA)."""

from __future__ import annotations

import numpy as np
import pytest

try:
    import warp as wp
except ImportError:
    wp = None  # type: ignore[assignment]

pytestmark = pytest.mark.skipif(wp is None or not wp.is_cuda_available(), reason="CUDA/Warp unavailable")

from g1_task import OBSERVATION_DIM  # noqa: E402
from g1_warp import StandBalanceVecEnv, VecEnvConfig  # noqa: E402


def test_vec_env_reset_step_shapes():
    env = StandBalanceVecEnv(VecEnvConfig(nworld=8, max_episode_steps=60))
    try:
        obs = env.reset()
        assert obs.shape == (8, OBSERVATION_DIM)
        ctrl = np.zeros((8, env.action_dim), dtype=np.float32)
        obs2, rew, done, info = env.step(ctrl)
        assert obs2.shape == obs.shape
        assert rew.shape == (8,)
        assert done.shape == (8,)
        assert "mean_reward" in info
    finally:
        env.close()