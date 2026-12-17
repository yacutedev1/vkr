"""Воспроизводимый эксперимент и сравнение до/после политики."""

from pathlib import Path

from g1_demo import DemoController, run_experiment


def test_run_experiment_writes_artifacts(tmp_path: Path):
    out = tmp_path / "exp"
    result = run_experiment(
        out_dir=out,
        seed=7,
        steps=30,
        task="stand_balance",
        checkpoint=None,
    )
    assert result.out_dir == out
    assert (out / "config.json").is_file()
    assert (out / "metrics.json").is_file()
    assert (out / "summary.txt").is_file()
    assert (out / "run.npz").is_file()
    assert result.status.steps_done > 0
    assert result.config.seed == 7
    assert result.config.observation_dim == 68
    assert result.config.action_dim == 29
    assert result.config.control_hz > 0
    text = (out / "summary.txt").read_text(encoding="utf-8")
    assert "seed=7" in text
    assert "status=" in text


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
    assert st.observation_dim == 68
    assert st.action_dim == 29
    assert st.control_hz > 0
    assert "obs_dim=68" in st.contract_summary
    assert st.obs_preview.startswith("obs[68]")
    assert not st.fallen
