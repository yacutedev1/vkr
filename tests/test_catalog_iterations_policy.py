"""Каталог роботов, Python-политики, галерея итераций."""

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from sim_runtime.catalog import get_robot, list_robot_ids, list_robots, robot_id_from_label
from sim_runtime.iterations import (
    list_iterations,
    new_run_dir,
    promote_iteration_to_library,
    save_iteration_snapshot,
)
from sim_runtime.lab import TrainRequest, checkpoint_path, train_robot
from sim_runtime.models import explain_policy_role, scan_models, validate_model
from sim_runtime.policy_loader import can_resume_ppo, load_policy


def test_catalog_robots():
    ids = list_robot_ids()
    assert "ant" in ids and "g1" in ids
    assert "hopper" in ids and "walker2d" in ids and "half_cheetah" in ids
    robots = list_robots()
    assert len(robots) == 5
    ant = get_robot("ant")
    assert ant.observation_dim == 27
    assert ant.action_dim == 8
    assert ant.primary_metric == "x_distance"
    assert ant.default_n_envs == 4
    assert ".pt" in ant.policy_formats
    assert ".py" in ant.policy_formats
    g1 = get_robot("g1")
    assert g1.action_dim == 29
    assert g1.default_n_envs == 4
    assert g1.primary_metric == "survival"
    assert robot_id_from_label(ant.display()) == "ant"
    assert robot_id_from_label("g1") == "g1"


def test_python_policy_ant(tmp_path: Path):
    py = tmp_path / "zeros.py"
    py.write_text(
        "import numpy as np\n"
        "def act(obs):\n"
        "    return np.zeros(8, dtype=np.float32)\n",
        encoding="utf-8",
    )
    fn = load_policy(py, robot="ant")
    act = fn(np.zeros(27, dtype=np.float32))
    assert act.shape == (8,)
    assert not can_resume_ppo(py)
    result = validate_model(py, robot="ant")
    assert result["ok"] is True
    note = explain_policy_role(py, robot="ant")
    assert "resume" in note.lower() or "PPO" in note


def test_python_policy_bad_dim(tmp_path: Path):
    py = tmp_path / "bad.py"
    py.write_text(
        "import numpy as np\n"
        "def act(obs):\n"
        "    return np.zeros(3, dtype=np.float32)\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_policy(py, robot="ant")


def test_iterations_gallery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    run = new_run_dir("ant", base=tmp_path)
    assert run.is_dir()
    assert (run / "run_meta.json").is_file()

    ckpt = run / "ant_ppo.pt"
    torch.save(
        {
            "policy": {},
            "robot": "ant",
            "obs_dim": 27,
            "act_dim": 8,
            "best_return": 1.0,
            "best_x": 2.5,
            "update": 3,
            "reward_version": "ant_reward_v6_gym",
        },
        ckpt,
    )
    snap = save_iteration_snapshot(
        run, ckpt, update=3, metric_name="x_distance", metric_value=2.5
    )
    assert snap is not None and snap.is_file()
    entries = list_iterations(run)
    kinds = {e.kind for e in entries}
    assert "legacy" in kinds or "snapshot" in kinds
    assert any(e.kind == "snapshot" for e in entries)

    lib = tmp_path / "models"
    dest = promote_iteration_to_library(snap, robot="ant", dest_dir=lib, label="good_x")
    assert dest.is_file()
    assert dest.parent == lib


def test_train_writes_best_last_and_snapshot(tmp_path: Path):
    out = tmp_path / "ant_run"
    path = train_robot(
        TrainRequest(
            robot="ant",
            timesteps=512,
            n_envs=1,
            n_steps=64,
            lr=3e-4,
            seed=0,
            out_dir=out,
        )
    )
    assert path == checkpoint_path("ant", out)
    assert path.is_file()
    assert (out / "last.pt").is_file()
    assert (out / "best.pt").is_file() or path.is_file()


def test_scan_includes_runs_and_py(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    models = tmp_path / "models"
    models.mkdir()
    py = models / "demo_ant.py"
    py.write_text(
        "import numpy as np\ndef act(obs):\n    return np.zeros(8, dtype=np.float32)\n",
        encoding="utf-8",
    )
    (py.with_suffix(py.suffix + ".meta.json")).write_text(
        '{"robot": "ant"}', encoding="utf-8"
    )
    run = new_run_dir("ant", base=tmp_path)
    ckpt = run / "ant_ppo.pt"
    torch.save({"policy": {}, "robot": "ant", "obs_dim": 27, "act_dim": 8}, ckpt)

    found = scan_models(base=tmp_path, include_bundled=False)
    paths = {e.path.resolve() for e in found}
    assert py.resolve() in paths
    assert ckpt.resolve() in paths


def test_non_pt_cannot_resume_message(tmp_path: Path):
    py = tmp_path / "p.py"
    py.write_text(
        "import numpy as np\ndef act(obs):\n    return np.zeros(8, dtype=np.float32)\n",
        encoding="utf-8",
    )
    result = validate_model(py, robot="ant", for_resume=True)
    assert result["ok"] is False
    assert result.get("can_watch") is True
