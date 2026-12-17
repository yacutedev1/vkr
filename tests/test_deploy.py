"""Черновик g1_deploy: контракт без ROS."""

import numpy as np
import pytest

from g1_deploy import DeployContract, DeployStub
from g1_deploy.ros2_stub import Ros2UnitreeHgTransport
from g1_task.contract import Action


def test_deploy_stub_matches_task_dims():
    c = DeployContract()
    assert c.observation_dim == 73
    assert c.action_dim == 29
    assert c.rate.control_hz == 500.0
    stub = DeployStub(c)
    obs = stub.read_observation()
    assert obs.as_vector().shape == (73,)
    action = Action(ctrl=np.zeros(29))
    stub.write_action(action)
    assert stub.last_action.ctrl.shape == (29,)
    text = c.describe()
    assert "obs_dim=73" in text
    assert "action_dim=29" in text


def test_ros2_stub_safe_import_and_not_implemented():
    t = Ros2UnitreeHgTransport()
    assert t.contract.transport == "ros2_unitree_hg"
    with pytest.raises(NotImplementedError):
        t.connect()
