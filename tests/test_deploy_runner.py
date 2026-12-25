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


def test_deploy_run_policy_smoke(tmp_path: Path):
    from g1_deploy import run_policy_in_sim
    from g1_rl.ppo import PpoConfig, train_ppo

    ckpt = tmp_path / "mini.pt"
    train_ppo(
        PpoConfig(
            total_env_steps=2048,
            nworld=4,
            rollout_steps=32,
            max_episode_steps=60,
            checkpoint_path=ckpt,
            seed=0,
        )
    )
    log = tmp_path / "deploy.npz"
    result = run_policy_in_sim(ckpt, log, max_steps=30)
    assert result.log_path.is_file()
    assert result.steps >= 1