"""Воспроизводимый эксперимент и сравнение до/после политики."""

import os
from pathlib import Path

import pytest

from g1_demo import DemoController, run_experiment


def test_run_experiment_writes_artifacts(tmp_path: Path):
    out = tmp_path / "exp"
    result = run_experiment(
        out_dir=out,
        seed=7,
        steps=30,
        task="stand_balance",
        checkpoint=None,
        with_default_box=False,
        record_video=False,
    )
    assert result.out_dir == out
    assert (out / "config.json").is_file()
    assert (out / "metrics.json").is_file()
    assert (out / "summary.txt").is_file()
    assert (out / "run.npz").is_file()
    assert result.status.steps_done > 0
    assert result.config.seed == 7
    assert result.config.observation_dim == 73
    assert result.config.action_dim == 29
    assert result.config.control_hz > 0
    text = (out / "summary.txt").read_text(encoding="utf-8")
    assert "seed=7" in text
    assert "status=" in text


@pytest.mark.render
def test_run_experiment_avoid_plot_and_video(tmp_path: Path):
    out = tmp_path / "exp_avoid"
    record_video = os.environ.get("GITHUB_ACTIONS") != "true"
    result = run_experiment(
        out_dir=out,
        seed=1,
        steps=40,
        task="avoid_obstacles",
        goal_xy=(2.0, 0.0),
        with_default_box=True,
        record_video=record_video,
    )
    assert (out / "trajectory_vs_goal.svg").is_file()
    assert result.plot_path is not None
    if record_video:
        assert result.video_path is not None and Path(result.video_path).is_file()
    assert result.config.goal_x == 2.0
    assert result.config.props_count >= 1
    svg = (out / "trajectory_vs_goal.svg").read_text(encoding="utf-8")
    assert "цель" in svg or "goal" in svg


def test_policy_before_after_compare():
    ctrl = DemoController(mode="steps", steps_target=40, task="stand_balance")
    ctrl.load()
    before = ctrl.capture_before_eval(max_steps=40)
    assert before.before_status != ""
    assert "до:" in before.policy_compare

    # Без чекпоинта «после» на zeros — сравнение всё равно заполняется.
    after = ctrl.run_after_policy_eval(max_steps=40)
    assert after.after_status != ""
    assert "после:" in after.policy_compare
    assert "Δreturn=" in after.policy_compare


def test_contract_and_obs_in_status():
    ctrl = DemoController()
    st = ctrl.load()
    assert st.observation_dim == 73
    assert st.action_dim == 29
    assert st.control_hz > 0
    assert "obs_dim=73" in st.contract_summary
    assert st.obs_preview.startswith("obs[73]")
    assert "rays=" in st.obs_preview
    assert not st.fallen
