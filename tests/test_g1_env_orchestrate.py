"""Smoke: g1_env vector, orchestrate, distributed train (one PC)."""

from pathlib import Path

import numpy as np
import pytest

from g1_env import G1Env, ScenarioConfig, run_benchmark
from g1_env.collect import collect_episode
from g1_orchestrate import JobManifest, run_job
from g1_train.checkpoint import policy_state_dict
from g1_train.distributed import train_distributed
from g1_train.policy import MlpPolicy
from g1_train.reinforce import TrainConfig
from g1_task import ACTION_DIM, CONTRACT_VERSION, OBSERVATION_DIM
from g1_twin import RunMeta, load_run_meta, save_run
from g1_twin.log import RunLog
from g1_sim.episode import run_episode
from g1_task import TaskContract
from g1_sim import load_scene


def test_g1_env_step_smoke():
    env = G1Env(ScenarioConfig(task="stand_balance", max_episode_steps=5))
    obs = env.reset()
    assert obs.shape == (OBSERVATION_DIM,)
    for _ in range(3):
        out = env.step(np.zeros(ACTION_DIM))
        assert out.obs.shape == (OBSERVATION_DIM,)


def test_run_meta_roundtrip(tmp_path: Path):
    model, data = load_scene()
    contract = TaskContract(model)
    result = run_episode(model, data, contract, max_steps=3, policy="zeros")
    meta = RunMeta(worker_id=2, scenario_seed=7, task="stand_balance")
    path = tmp_path / "run_meta.npz"
    save_run(path, result.run, meta=meta)
    loaded = load_run_meta(path)
    assert loaded is not None
    assert loaded.worker_id == 2
    assert loaded.contract_version == CONTRACT_VERSION


@pytest.mark.subproc
def test_benchmark_fast():
    results = run_benchmark(total_steps=12, n_envs_list=(2,))
    assert len(results) >= 2
    assert results[0].steps_per_second > 0


@pytest.mark.subproc
def test_orchestrate_benchmark_job(tmp_path: Path):
    out = tmp_path / "bench_out"
    manifest = JobManifest(
        mode="benchmark",
        num_workers=2,
        out_dir=str(out),
        benchmark_steps=16,
        benchmark_envs=[2],
    )
    result = run_job(manifest)
    assert result.mode == "benchmark"
    assert (out / "benchmark.json").is_file()
    assert (out / "job_result.json").is_file()


@pytest.mark.subproc
def test_distributed_train_smoke(tmp_path: Path):
    ckpt = tmp_path / "dist.npz"
    result = train_distributed(
        TrainConfig(
            total_env_steps=24,
            max_episode_steps=12,
            hidden=16,
            seed=1,
            log_every=0,
        ),
        num_workers=2,
        task="stand_balance",
        checkpoint_path=ckpt,
    )
    assert ckpt.is_file()
    assert result.env_steps >= 24
    assert result.episodes >= 1


def test_collect_episode():
    policy = MlpPolicy(OBSERVATION_DIM, ACTION_DIM, hidden=16, seed=0)
    roll = collect_episode(
        ScenarioConfig(task="stand_balance", seed=0, max_episode_steps=8),
        policy_state_dict(policy),
    )
    assert roll.steps >= 1
    assert roll.obs.shape[0] == roll.steps