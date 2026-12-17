"""Форма контракта наблюдения и действия g1_task."""

import numpy as np
import pytest

from g1_device import EXPECTED_ACTUATOR_NAMES
from g1_sim import load_scene, step
from g1_task import (
    ACTION_DIM,
    OBSERVATION_DIM,
    Action,
    Observation,
    TaskContract,
)


def test_observation_and_action_shapes():
    model, data = load_scene()
    step(model, data, n=1)
    task = TaskContract(model)

    assert task.action_dim == ACTION_DIM == 29
    assert task.observation_dim == OBSERVATION_DIM == 29 + 29 + 4 + 3 + 3 + 5
    assert task.actuator_names == EXPECTED_ACTUATOR_NAMES
    assert task.joint_names[0] == "left_hip_pitch_joint"
    assert task.joint_names[2] == "left_hip_yaw_joint"
    assert task.joint_names[12] == "waist_yaw_joint"
    assert task.joint_names[28] == "right_wrist_yaw_joint"

    obs = task.observe(data)
    assert isinstance(obs, Observation)
    assert obs.joint_qpos.shape == (29,)
    assert obs.joint_qvel.shape == (29,)
    assert obs.imu_quat.shape == (4,)
    assert obs.imu_gyro.shape == (3,)
    assert obs.imu_acc.shape == (3,)
    assert obs.height_samples.shape == (5,)
    assert obs.as_vector().shape == (OBSERVATION_DIM,)
    assert np.all(obs.height_samples >= 0.0) and np.all(obs.height_samples <= 1.0)

    # Кватернион IMU после forward/step нормализован (норма ≈ 1).
    assert abs(float(np.linalg.norm(obs.imu_quat)) - 1.0) < 1e-5

    action = task.make_action(np.zeros(29))
    assert isinstance(action, Action)
    assert action.ctrl.shape == (29,)


def test_action_rejects_wrong_size():
    model, data = load_scene()
    task = TaskContract(model)
    with pytest.raises(ValueError, match="ctrl shape"):
        task.make_action(np.zeros(28))
    with pytest.raises(ValueError, match="imu_quat shape"):
        Observation(
            joint_qpos=np.zeros(29),
            joint_qvel=np.zeros(29),
            imu_quat=np.zeros(3),
            imu_gyro=np.zeros(3),
            imu_acc=np.zeros(3),
            height_samples=np.ones(5),
        )


def test_task_separated_from_device_module_surface():
    """g1_task не реэкспортирует G1Device — контракт живёт отдельно от device API."""
    import g1_task

    assert not hasattr(g1_task, "G1Device")
