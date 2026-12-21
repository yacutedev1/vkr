from pathlib import Path

import pytest

from ant_env import AntWalkEnv
from ant_twin import compare_ant_log, record_zeros_episode, save_ant_run
from g1_orchestrate import JobManifest, run_job
from sim_runtime.report import build_index_html


def test_ant_twin_replay_close(tmp_path: Path):
    env = AntWalkEnv()
    run = record_zeros_episode(env, 15, seed=1)
    log = tmp_path / "a.npz"
    save_ant_run(log, run, seed=1)
    rep = compare_ant_log(log, out_json=tmp_path / "r.json")
    assert rep["trajectories_close"] is True


@pytest.mark.slow
def test_roadmap_smoke_job(tmp_path: Path):
    m = JobManifest(mode="roadmap_smoke", out_dir=str(tmp_path / "smoke"), seed=0)
    result = run_job(m)
    assert result.mode == "roadmap_smoke"
    assert (tmp_path / "smoke" / "job_result.json").is_file()


def test_sim_runtime_report(tmp_path: Path):
    p = build_index_html(out=tmp_path / "reports", roots=[tmp_path])
    assert p.is_file()