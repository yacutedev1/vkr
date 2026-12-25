"""Короткий прогон PPO (CUDA + torch)."""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

try:
    import warp as wp
except ImportError:
    wp = None  # type: ignore[assignment]

pytestmark = pytest.mark.skipif(
    wp is None or not wp.is_cuda_available(),
    reason="CUDA/Warp unavailable",
)

from g1_rl.cpu_eval import eval_policy_cpu  # noqa: E402
from g1_rl.ppo import PpoConfig, train_ppo  # noqa: E402


def test_ppo_tiny_train_and_cpu_eval(tmp_path: Path):
    ckpt = tmp_path / "ppo_smoke.pt"
    result = train_ppo(
        PpoConfig(
            total_env_steps=4096,
            nworld=4,
            rollout_steps=32,
            max_episode_steps=80,
            ppo_epochs=2,
            minibatch_size=256,
            log_every_rollouts=1,
            checkpoint_path=ckpt,
            seed=1,
        )
    )
    assert ckpt.is_file()
    assert result.env_steps >= 4096
    ev = eval_policy_cpu(ckpt, episodes=2, max_steps=60)
    assert ev.episodes == 2