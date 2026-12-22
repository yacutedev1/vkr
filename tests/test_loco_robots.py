"""Hopper / Walker2d / HalfCheetah: env + PPO smoke."""

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from loco_env import LocoWalkEnv, get_loco_spec, list_loco_ids
from sim_runtime.catalog import get_robot, list_robot_ids, robot_id_from_label
from sim_runtime.lab import TrainRequest, checkpoint_path, train_robot


@pytest.mark.parametrize("robot_id", list_loco_ids())
def test_loco_env_reset_step(robot_id: str):
    spec = get_loco_spec(robot_id)
    env = LocoWalkEnv(robot_id)
    obs = env.reset(seed=0)
    assert obs.shape == (spec.observation_dim,)
    assert env._is_healthy() or robot_id == "half_cheetah"
    out = env.step(np.zeros(spec.action_dim, dtype=np.float32))
    assert out.obs.shape == (spec.observation_dim,)
    assert np.isfinite(out.reward)


def test_catalog_includes_simple_robots():
    ids = list_robot_ids()
    assert "hopper" in ids
    assert "walker2d" in ids
    assert "half_cheetah" in ids
    assert "ant" in ids
    assert "g1" in ids
    h = get_robot("hopper")
    assert h.action_dim == 3
    assert h.primary_metric == "x_distance"
    assert robot_id_from_label(h.display()) == "hopper"
    assert robot_id_from_label("half_cheetah — MuJoCo HalfCheetah (бег)") == "half_cheetah"


@pytest.mark.parametrize("robot_id", ["hopper", "walker2d", "half_cheetah"])
def test_train_loco_lab(robot_id: str, tmp_path: Path):
    out = tmp_path / robot_id
    path = train_robot(
        TrainRequest(
            robot=robot_id,  # type: ignore[arg-type]
            timesteps=512,
            n_envs=1,
            n_steps=64,
            lr=3e-4,
            seed=0,
            out_dir=out,
        )
    )
    assert path == checkpoint_path(robot_id, out)
    assert path.is_file()
    assert (out / "last.pt").is_file()
    assert (out / "train_log.txt").is_file()
    data = torch.load(path, map_location="cpu", weights_only=False)
    assert data.get("robot") == robot_id
    assert int(data.get("act_dim", 0)) == get_loco_spec(robot_id).action_dim
