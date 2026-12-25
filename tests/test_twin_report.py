"""Отчёт расхождения recorded vs replay и CLI g1_twin.report."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from g1_demo import DemoController
from g1_sim import load_scene
from g1_twin import (
    RunLog,
    SysIdRequest,
    compute_discrepancy,
    identify_parameters,
    load_run,
    record_run,
    replay_run,
    save_run,
    trajectories_close,
)
from g1_twin.report import (
    build_report,
    compare_run_to_model,
    format_markdown_report,
    format_text_report,
    main as report_main,
    write_report,
)


def _record_short() -> tuple:
    model, data = load_scene()
    commands = np.zeros((5, model.nu), dtype=float)
    commands[:, 0] = 0.05
    commands[:, 4] = -0.02
    recorded = record_run(model, data, commands)
    return model, recorded


def test_close_trajectories_near_zero_metrics():
    model, recorded = _record_short()
    predicted = replay_run(model, recorded)
    assert trajectories_close(recorded, predicted)

    metrics = compute_discrepancy(recorded, predicted)
    assert metrics.n_steps == 5
    assert metrics.commands_match
    assert metrics.qpos_rmse < 1e-12
    assert metrics.qpos_max_abs < 1e-12
    assert metrics.joint_qpos_rmse < 1e-12
    assert metrics.joint_qpos_max_abs < 1e-12
    assert metrics.qvel_rmse < 1e-12
    assert metrics.qvel_max_abs < 1e-12
    assert metrics.times_max_abs < 1e-15

    report = build_report(recorded, predicted, log_path="mem")
    assert report["trajectories_close"] is True
    assert report["metrics"]["qpos_rmse"] == metrics.qpos_rmse


def test_synthetic_divergent_trajectories_large_metrics():
    model, recorded = _record_short()
    predicted = replay_run(model, recorded)
    # Искусственное расхождение: сдвиг qpos/qvel.
    noisy = RunLog(
        nq=predicted.nq,
        nv=predicted.nv,
        nu=predicted.nu,
        timestep=predicted.timestep,
        initial_qpos=predicted.initial_qpos,
        initial_qvel=predicted.initial_qvel,
        commands=predicted.commands,
        times=predicted.times,
        qpos=predicted.qpos + 0.1,
        qvel=predicted.qvel + 0.05,
    )
    metrics = compute_discrepancy(recorded, noisy)
    assert metrics.qpos_rmse > 0.05
    assert metrics.qpos_max_abs >= 0.1
    assert metrics.joint_qpos_max_abs >= 0.1
    assert metrics.qvel_max_abs >= 0.05
    assert not trajectories_close(recorded, noisy)

    report = build_report(recorded, noisy)
    assert report["trajectories_close"] is False
    text = format_text_report(report)
    assert "qpos_rmse" in text
    md = format_markdown_report(report)
    assert "joint_qpos_max_abs" in md


def test_compare_run_to_model_and_write_report(tmp_path: Path):
    model, recorded = _record_short()
    log = tmp_path / "run.npz"
    save_run(log, recorded)

    predicted, metrics, report = compare_run_to_model(
        model, recorded, log_path=str(log)
    )
    assert predicted.n_steps == recorded.n_steps
    assert metrics.qpos_max_abs < 1e-12
    assert report["trajectories_close"] is True

    out = tmp_path / "report.json"
    text = tmp_path / "report.txt"
    md = tmp_path / "report.md"
    write_report(report, out, text_out=text, markdown_out=md)
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["kind"] == "g1_twin.replay_discrepancy"
    assert data["n_steps"] == 5
    assert "qpos_rmse" in data["metrics"]
    assert text.read_text(encoding="utf-8").startswith("g1_twin")
    assert md.read_text(encoding="utf-8").startswith("# Twin")


def test_report_cli_writes_json(tmp_path: Path):
    model, recorded = _record_short()
    log = tmp_path / "cli_run.npz"
    save_run(log, recorded)
    out = tmp_path / "out.json"
    text = tmp_path / "out.txt"
    rc = report_main(
        ["--log", str(log), "--out", str(out), "--text", str(text)]
    )
    assert rc == 0
    assert out.is_file()
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["trajectories_close"] is True
    assert "joint_qpos_rmse" in text.read_text(encoding="utf-8")
    # unused model keeps linters quiet if import side-effects matter
    assert model.nu == 29


def test_demo_compare_replay_summary(tmp_path: Path):
    log = tmp_path / "demo.npz"
    ctrl = DemoController(log_path=log, mode="steps", steps_target=4)
    ctrl.load()
    ctrl.start()
    while ctrl.running:
        ctrl.tick()
    ctrl.save_runlog()

    st = ctrl.compare_replay(log)
    assert st.episode_status == "replay_done"
    assert ctrl.last_compare_metrics is not None
    assert ctrl.last_compare_metrics.qpos_max_abs < 1e-12
    assert "close=True" in st.message
    assert "qpos_rmse" in st.message
    summary = ctrl.compare_summary_text()
    assert "trajectories_close=True" in summary

    # apply_now тоже пишет summary метрик
    ctrl2 = DemoController(log_path=log)
    ctrl2.load()
    st2 = ctrl2.replay_file(log, apply_now=True)
    assert "replay --check" in st2.message
    assert ctrl2.last_compare_report is not None
    assert load_run(log).n_steps == 4


def test_sysid_grid_returns_measured_rmse():
    model, recorded = _record_short()
    result = identify_parameters(SysIdRequest(run=recorded))
    assert result.status == "ok"
    assert "damping_scale" in result.updated_parameters
    assert result.nominal_joint_qpos_rmse >= 0.0
    assert result.identified_joint_qpos_rmse >= 0.0
    assert "status" in result.to_dict()
