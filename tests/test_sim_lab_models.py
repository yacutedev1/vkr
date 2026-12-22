"""Реестр моделей и resume обучения."""

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from sim_runtime.lab import TrainRequest, checkpoint_path, train_robot
from sim_runtime.models import (
    ensure_library,
    filter_models,
    import_model,
    scan_models,
    validate_model,
)
from sim_runtime.settings import LabSettings, load_settings, save_settings


def test_ensure_library_and_import(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    lib = ensure_library(tmp_path)
    assert lib.is_dir()

    # Минимальный fake .pt
    ckpt = tmp_path / "fake_ant.pt"
    torch.save({"policy": {}, "robot": "ant", "best_return": 1.0}, ckpt)
    entry = import_model(ckpt, dest_dir=lib, robot_hint="ant")
    assert entry.path.is_file()
    assert entry.robot == "ant"

    found = scan_models(base=tmp_path, include_bundled=False)
    assert any(e.path == entry.path for e in found)


def test_filter_for_train_resume():
    from sim_runtime.models import ModelEntry

    entries = [
        ModelEntry("1", Path("a.pt"), "ant", "ppo_pt", "a.pt"),
        ModelEntry("2", Path("b.onnx"), "g1", "onnx", "b.onnx"),
    ]
    only = filter_models(entries, robot="ant", for_train_resume=True)
    assert len(only) == 1
    assert only[0].kind == "ppo_pt"


def test_resume_ant_train(tmp_path: Path):
    out1 = tmp_path / "a"
    path1 = train_robot(
        TrainRequest(
            robot="ant",
            timesteps=512,
            n_envs=1,
            n_steps=64,
            lr=3e-4,
            seed=0,
            out_dir=out1,
        )
    )
    assert path1.is_file()
    out2 = tmp_path / "b"
    path2 = train_robot(
        TrainRequest(
            robot="ant",
            timesteps=512,
            n_envs=1,
            n_steps=64,
            lr=3e-4,
            seed=1,
            out_dir=out2,
            resume_from=path1,
        )
    )
    assert path2 == checkpoint_path("ant", out2)
    assert path2.is_file()
    assert (out2 / "train_log.txt").is_file()
    txt = (out2 / "train_log.txt").read_text(encoding="utf-8")
    assert "resume_from=" in txt


def test_validate_ant_policy(tmp_path: Path):
    out = tmp_path / "v"
    path = train_robot(
        TrainRequest(
            robot="ant",
            timesteps=256,
            n_envs=1,
            n_steps=64,
            lr=3e-4,
            seed=0,
            out_dir=out,
        )
    )
    result = validate_model(path, robot="ant")
    assert result["ok"] is True
    assert int(result["action_dim"]) > 0


def test_settings_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    s = LabSettings(default_out_ant="x", last_ckpt_g1="y.pt")
    save_settings(s, tmp_path)
    loaded = load_settings(tmp_path)
    assert loaded.default_out_ant == "x"
    assert loaded.last_ckpt_g1 == "y.pt"


def test_reject_ant_ckpt_for_g1_resume(tmp_path: Path):
    from sim_runtime.models import assert_resume_compatible, inspect_pt_checkpoint

    out = tmp_path / "ant"
    path = train_robot(
        TrainRequest(
            robot="ant",
            timesteps=256,
            n_envs=1,
            n_steps=64,
            lr=3e-4,
            seed=0,
            out_dir=out,
        )
    )
    info = inspect_pt_checkpoint(path)
    assert info["robot"] == "ant"
    assert info["act_dim"] == 8
    with pytest.raises(ValueError, match="G1|g1|не G1"):
        assert_resume_compatible(path, "g1")


def test_view_live_forces_viewer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """view_live=True при view_every=0 всё равно включает live mode."""
    from sim_runtime import lab as lab_mod

    calls: dict[str, object] = {}

    def fake_train(cfg, *, view_modes=None, view_every=0, on_update=None, should_stop=None):
        calls["view_modes"] = set(view_modes or [])
        calls["view_every"] = view_every
        out = Path(cfg.checkpoint)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"x")
        return out

    monkeypatch.setattr("ant_train.train.train_ppo", fake_train)
    path = lab_mod.train_robot(
        TrainRequest(
            robot="ant",
            timesteps=512,
            n_envs=1,
            n_steps=64,
            lr=3e-4,
            seed=0,
            out_dir=tmp_path / "live",
            view_every=0,
            view_live=True,
        )
    )
    assert path.is_file()
    assert "live" in calls["view_modes"]
    assert calls["view_every"] == 1
