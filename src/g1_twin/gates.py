"""Ворота качества политики: CPU-eval, replay, sysid, лимиты ctrl, контракт."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from g1_rl.checkpoint import load_policy
from g1_rl.cpu_eval import eval_policy_cpu_detailed
from g1_rl.criteria import load_gate_thresholds, stage2_cpu_passes
from g1_rl.record_episode import record_policy_episode
from g1_twin.io import load_run
from g1_twin.metrics import compute_discrepancy
from g1_twin.replay import replay_run
from g1_twin.sysid import IdentifiedParameters, SysIdRequest, identify_parameters, model_with_identified_parameters


@dataclass(frozen=True)
class GateCheck:
    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class GateReport:
    checkpoint: str
    overall_pass: bool
    checks: tuple[GateCheck, ...]
    sysid: dict[str, Any]
    cpu_eval: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "checkpoint": self.checkpoint,
            "overall_pass": self.overall_pass,
            "checks": [asdict(c) for c in self.checks],
            "sysid": self.sysid,
            "cpu_eval": self.cpu_eval,
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }


def run_gates(
    checkpoint: Path,
    *,
    thresholds_path: Path | None = None,
    artifacts_dir: Path = Path("artifacts"),
    record_steps: int = 180,
) -> GateReport:
    th = load_gate_thresholds(thresholds_path or artifacts_dir / "stand_balance_gate_thresholds.json")
    s3_replay = th.raw.get("stage3_replay", {})
    nom_max = float(s3_replay.get("nominal_max_joint_qpos_rmse", 0.02))
    id_max = float(s3_replay.get("identified_max_joint_qpos_rmse", 0.02))

    policy, _meta = load_policy(checkpoint, map_location="cpu")
    checks: list[GateCheck] = []

    checks.append(
        GateCheck(
            "contract_dims",
            policy.obs_dim == th.contract_obs_dim and policy.act_dim == th.contract_act_dim,
            f"obs={policy.obs_dim} act={policy.act_dim} expected {th.contract_obs_dim}/{th.contract_act_dim}",
        )
    )

    surv = int(th.raw.get("stage2_cpu_eval", {}).get("survival_steps", 200))
    cpu = eval_policy_cpu_detailed(
        checkpoint,
        episodes=th.stage2_cpu_eval.episodes_per_seed,
        max_steps=th.stage2_cpu_eval.max_episode_steps,
        seed=0,
        survival_steps=surv,
    )
    cpu_ok = stage2_cpu_passes(
        cpu["mean_return"],
        cpu["success_rate"],
        th,
        survival_rate=float(cpu.get("survival_rate", 0.0)),
    )
    checks.append(
        GateCheck(
            "cpu_eval_stand",
            cpu_ok,
            f"mean_return={cpu['mean_return']:.2f} success={cpu['success_rate']:.3f} "
            f"survival={cpu.get('survival_rate', 0):.3f}",
        )
    )

    log_path = artifacts_dir / f"gate_record_{checkpoint.stem}.npz"
    record_policy_episode(checkpoint, log_path, max_steps=record_steps, seed=42)
    run = load_run(log_path)
    from g1_sim.sim import load_scene

    nominal_model, _ = load_scene()
    predicted = replay_run(nominal_model, run)
    disc = compute_discrepancy(run, predicted)
    checks.append(
        GateCheck(
            "replay_nominal",
            disc.joint_qpos_rmse <= nom_max,
            f"joint_qpos_rmse={disc.joint_qpos_rmse:.4e} max={nom_max}",
        )
    )

    sysid = identify_parameters(SysIdRequest(run=run))
    id_params = IdentifiedParameters(
        sysid.updated_parameters["damping_scale"],
        sysid.updated_parameters["friction_scale"],
        sysid.updated_parameters["actuator_gain_scale"],
    )
    id_model = model_with_identified_parameters(id_params)
    predicted_id = replay_run(id_model, run)
    disc_id = compute_discrepancy(run, predicted_id)
    checks.append(
        GateCheck(
            "replay_identified",
            disc_id.joint_qpos_rmse <= id_max,
            f"joint_qpos_rmse={disc_id.joint_qpos_rmse:.4e} max={id_max}",
        )
    )

    max_ctrl = float(np.max(np.abs(run.commands))) if run.commands.size else 0.0
    checks.append(
        GateCheck(
            "ctrl_limits",
            max_ctrl <= th.max_abs_ctrl + 1e-6,
            f"max_abs_ctrl={max_ctrl:.3f} limit={th.max_abs_ctrl}",
        )
    )

    overall = all(c.passed for c in checks)
    return GateReport(
        checkpoint=str(checkpoint.resolve()),
        overall_pass=overall,
        checks=tuple(checks),
        sysid=sysid.to_dict(),
        cpu_eval=cpu,
    )


def write_gate_report(path: Path, report: GateReport) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")