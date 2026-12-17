"""Smoke: короткий CPU-train StandBalance и загрузка политики в демо."""

from pathlib import Path

import numpy as np

from g1_demo import DemoController
from g1_sim import load_scene, run_episode
from g1_task import ACTION_DIM, OBSERVATION_DIM, TaskContract
from g1_train import MlpPolicy, TrainConfig, policy_action_fn, train_stand_balance
from g1_train.reinforce import eval_stand_balance


def test_mlp_forward_and_checkpoint_roundtrip(tmp_path: Path):
    policy = MlpPolicy(OBSERVATION_DIM, ACTION_DIM, hidden=16, seed=1)
    obs = np.zeros(OBSERVATION_DIM, dtype=float)
    action, logp, value = policy.act(obs, deterministic=True)
    assert action.shape == (ACTION_DIM,)
    assert np.isfinite(logp)
    assert np.isfinite(value)

    path = tmp_path / "policy.npz"
    policy.save(path, meta={"algorithm": "reinforce_baseline"})
    loaded, meta = MlpPolicy.load(path)
    assert meta["format"] == "g1_train_mlp_v1"
    action2, _, _ = loaded.act(obs, deterministic=True)
    assert np.allclose(action, action2)


def test_train_stand_balance_smoke(tmp_path: Path):
    out = tmp_path / "stand.npz"
    result = train_stand_balance(
        TrainConfig(
            total_env_steps=40,
            max_episode_steps=20,
            hidden=16,
            seed=0,
            log_every=0,
        ),
        checkpoint_path=out,
    )
    assert out.is_file()
    assert result.env_steps >= 40 or result.episodes >= 1
    assert result.checkpoint == out
    assert len(result.returns) == result.episodes

    policy, _ = MlpPolicy.load(out)
    ep_return, status, steps = eval_stand_balance(policy, max_steps=30)
    assert status in ("fallen", "max_steps")
    assert steps > 0
    assert np.isfinite(ep_return)


def test_run_episode_with_trained_policy(tmp_path: Path):
    out = tmp_path / "p.npz"
    train_stand_balance(
        TrainConfig(total_env_steps=20, max_episode_steps=10, hidden=16, log_every=0),
        checkpoint_path=out,
    )
    policy, _ = MlpPolicy.load(out)
    model, data = load_scene()
    contract = TaskContract(model)
    result = run_episode(
        model,
        data,
        contract,
        max_steps=25,
        action_fn=policy_action_fn(policy, contract, deterministic=True),
        task_name="stand_balance",
    )
    assert result.task == "stand_balance"
    assert result.steps > 0
    assert np.isfinite(result.episode_return)


def test_demo_loads_checkpoint_and_reports_return(tmp_path: Path):
    ckpt = tmp_path / "demo_policy.npz"
    train_stand_balance(
        TrainConfig(total_env_steps=20, max_episode_steps=10, hidden=16, log_every=0),
        checkpoint_path=ckpt,
    )
    ctrl = DemoController(mode="steps", steps_target=30, task="stand_balance")
    ctrl.load()
    st = ctrl.load_checkpoint(ckpt)
    assert st.policy == "mlp"
    assert st.checkpoint_path.endswith("demo_policy.npz")
    st = ctrl.run_eval(max_steps=30)
    assert st.episode_status in ("fallen", "max_steps")
    assert st.steps_done > 0
    assert np.isfinite(st.episode_return)
