from pathlib import Path

from g1_jobs.spec import CampaignJobSpec


def test_campaign_job_spec_from_json(tmp_path: Path):
    p = tmp_path / "job.json"
    p.write_text(
        '{"seeds": [0, 2], "total_env_steps": 1000, "nworld": 4, "artifacts_dir": "out"}',
        encoding="utf-8",
    )
    spec = CampaignJobSpec.from_json(p)
    assert spec.seeds == (0, 2)
    assert spec.total_env_steps == 1000
    assert spec.nworld == 4
    assert spec.artifacts_dir == Path("out")