"""MVP StandBalance: награда, падение, done по max_steps."""

import mujoco
import numpy as np

from g1_sim import load_scene, reset_episode, run_episode
from g1_task import OBSERVATION_DIM, StandBalance, TaskContract


def test_stand_balance_obs_action_dims():
    model, data = load_scene()
    reset_episode(model, data)
    task = StandBalance(model)

    assert task.action_dim == 29
    assert task.observation_dim == OBSERVATION_DIM
    obs = task.observe(data)
    assert obs.as_vector().shape == (OBSERVATION_DIM,)
    action = task.make_action(np.zeros(29))
    assert action.ctrl.shape == (29,)


def test_stand_balance_reward_high_when_upright():
    model, data = load_scene()
    reset_episode(model, data)
    task = StandBalance(model)

    assert not task.fallen(data)
    assert abs(task.upright(data) - 1.0) < 1e-5
    assert task.height(data) > 0.7
    r = task.reward(data)
    # upright≈1 + height_term≈1 − 0 * ang = ≈2
    assert r > 1.5
    info = task.info(data)
    assert info.status == "ok"
    assert not info.fallen
    assert info.reward == r


def test_stand_balance_fallen_by_height_and_tilt():
    model, data = load_scene()
    reset_episode(model, data)
    task = StandBalance(model, fall_height=0.45, fall_upright=0.35)

    data.qpos[2] = 0.2
    mujoco.mj_forward(model, data)
    assert task.fallen(data)
    assert task.height(data) < 0.45
    assert task.status(data, step_index=1, max_steps=100) == "fallen"

    reset_episode(model, data)
    # 90° about X → upright ≈ 0
    data.qpos[3:7] = [0.70710678, 0.70710678, 0.0, 0.0]
    mujoco.mj_forward(model, data)
    assert task.upright(data) < 0.35
    assert task.fallen(data)


def test_stand_balance_done_max_steps_without_fall():
    model, data = load_scene()
    reset_episode(model, data)
    task = StandBalance(model, fall_height=0.0, fall_upright=-1.0)

    assert not task.done(data, step_index=0, max_steps=5)
    assert not task.done(data, step_index=4, max_steps=5)
    assert task.done(data, step_index=5, max_steps=5)
    assert task.status(data, step_index=5, max_steps=5) == "max_steps"


def test_run_episode_stand_balance_falls_with_zeros():
    model, data = load_scene()
    contract = TaskContract(model)
    task = StandBalance(model, contract=contract)

    result = run_episode(
        model,
        data,
        contract,
        max_steps=2000,
        policy="zeros",
        task=task,
        task_name="stand_balance",
    )

    assert result.task == "stand_balance"
    assert result.status == "fallen"
    assert 0 < result.steps < 2000
    assert result.rewards.shape == (result.steps,)
    assert result.episode_return == float(result.rewards.sum())
    assert result.run.n_steps == result.steps
    # Награда падает по мере потери стойки (не обязательно монотонно, но
    # финальная заметно ниже стартовой при upright≈1).
    assert result.rewards[0] > result.rewards[-1]


def test_run_episode_none_task_keeps_max_steps():
    model, data = load_scene()
    result = run_episode(model, data, max_steps=6, policy="zeros", task_name="none")
    assert result.task == "none"
    assert result.status == "max_steps"
    assert result.steps == 6
    assert np.allclose(result.rewards, 0.0)
    assert result.episode_return == 0.0


def test_ang_vel_penalty_lowers_reward():
    model, data = load_scene()
    reset_episode(model, data)
    task = StandBalance(model, ang_vel_scale=1.0)
    base = task.reward(data)
    data.qvel[3:6] = [2.0, 0.0, 0.0]
    mujoco.mj_forward(model, data)
    # forward не обнуляет qvel; штраф по норме ω
    assert task.reward(data) < base - 1.5
