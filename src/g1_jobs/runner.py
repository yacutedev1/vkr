from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from g1_rl.campaign import train_seeds
from g1_twin.gates import run_gates, write_gate_report

from .registry import register_artifact
from .spec import CampaignJobSpec


def run_gate_only(artifacts_dir: Path, checkpoint: Path) -> dict[str, Any]:
    from g1_twin.gates import run_gates, write_gate_report

    gate_path = artifacts_dir / "gate_report.json"
    report = run_gates(checkpoint, artifacts_dir=artifacts_dir)
    write_gate_report(gate_path, report)
    register_artifact(
        artifacts_dir,
        {
            "job": "gate_only",
            "checkpoint": str(checkpoint.resolve()),
            "gate_report": str(gate_path.resolve()),
            "overall_gate_pass": report.overall_pass,
        },
    )
    return {
        "kind": "gate_only",
        "overall_gate_pass": report.overall_pass,
        "gate_report": str(gate_path.resolve()),
    }


def run_campaign_job(spec: CampaignJobSpec) -> dict[str, Any]:
    spec.artifacts_dir.mkdir(parents=True, exist_ok=True)
    if spec.kind == "gate_only":
        if not spec.checkpoint:
            raise ValueError("gate_only job requires checkpoint path")
        out = run_gate_only(spec.artifacts_dir, Path(spec.checkpoint))
        job_log = spec.artifacts_dir / "job_gate_only_last.json"
        job_log.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        return out

    summary = train_seeds(
        spec.seeds,
        artifacts_dir=spec.artifacts_dir,
        total_env_steps=spec.total_env_steps,
        nworld=spec.nworld,
    )
    best = int(summary["best_seed"])
    ckpt = spec.artifacts_dir / f"ppo_stand_balance_seed{best}.pt"
    gate_path = spec.artifacts_dir / "gate_report.json"
    report = run_gates(ckpt, artifacts_dir=spec.artifacts_dir)
    write_gate_report(gate_path, report)

    out = {
        "job": spec.to_dict(),
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "campaign": summary,
        "gate_report": str(gate_path.resolve()),
        "overall_gate_pass": report.overall_pass,
    }
    job_log = spec.artifacts_dir / "job_campaign_last.json"
    job_log.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    register_artifact(
        spec.artifacts_dir,
        {
            "job": "ppo_train_seeds_gate",
            "campaign": str((spec.artifacts_dir / "ppo_stage2_campaign.json").resolve()),
            "gate_report": str(gate_path.resolve()),
            "overall_gate_pass": report.overall_pass,
        },
    )
    return out