"""Кампания обучения: несколько сидов, логи return, CPU-eval, сводка этапа 2."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from g1_rl.criteria import load_gate_thresholds, stage2_cpu_passes
from g1_rl.cpu_eval import eval_policy_cpu_detailed
from g1_rl.ppo import PpoConfig, train_ppo
from g1_sim import load_scene


@dataclass(frozen=True)
class SeedRunResult:
    seed: int
    checkpoint: Path
    train_log: Path
    cpu_eval: dict[str, Any]
    stage2_pass: bool


def refresh_stage2_campaign(
    seeds: Sequence[int],
    *,
    artifacts_dir: Path = Path("artifacts"),
    total_env_steps_label: int | None = None,
) -> dict[str, Any]:
    """Пересчитать CPU-eval и сводку по уже существующим чекпоинтам."""
    thresholds = load_gate_thresholds(artifacts_dir / "stand_balance_gate_thresholds.json")
    surv_steps = int(thresholds.raw.get("stage2_cpu_eval", {}).get("survival_steps", 200))
    results: list[SeedRunResult] = []

    for seed in seeds:
        ckpt = artifacts_dir / f"ppo_stand_balance_seed{seed}.pt"
        if not ckpt.is_file():
            continue
        cpu = eval_policy_cpu_detailed(
            ckpt,
            episodes=thresholds.stage2_cpu_eval.episodes_per_seed,
            max_steps=thresholds.stage2_cpu_eval.max_episode_steps,
            seed=int(seed) + 10_000,
            survival_steps=surv_steps,
        )
        passed = stage2_cpu_passes(
            cpu["mean_return"],
            cpu["success_rate"],
            thresholds,
            survival_rate=float(cpu.get("survival_rate", 0.0)),
        )
        cpu_path = ckpt.with_suffix(".cpu_eval.json")
        cpu_path.write_text(json.dumps(cpu, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        log = ckpt.with_suffix(".train_log.json")
        results.append(
            SeedRunResult(
                seed=int(seed),
                checkpoint=ckpt,
                train_log=log if log.is_file() else ckpt.with_suffix(".train_log.json"),
                cpu_eval=cpu,
                stage2_pass=passed,
            )
        )

    if not results:
        raise FileNotFoundError("no checkpoints found for refresh_stage2_campaign")

    from g1_sim.sim import load_scene

    model, _ = load_scene()
    summary: dict[str, Any] = {
        "kind": "g1_rl_stage2_campaign",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "refreshed_eval_only": True,
        "control_hz": 1.0 / float(model.opt.timestep),
        "observation_dim": thresholds.contract_obs_dim,
        "action_dim": thresholds.contract_act_dim,
        "total_env_steps_per_seed": total_env_steps_label,
        "seeds": [r.seed for r in results],
        "thresholds_file": str((artifacts_dir / "stand_balance_gate_thresholds.json").resolve()),
        "runs": [
            {
                "seed": r.seed,
                "checkpoint": str(r.checkpoint.resolve()),
                "train_log": str(r.train_log.resolve()) if r.train_log.is_file() else None,
                "cpu_eval": r.cpu_eval,
                "stage2_pass": r.stage2_pass,
            }
            for r in results
        ],
        "mean_success_rate": float(sum(r.cpu_eval["success_rate"] for r in results) / len(results)),
        "mean_survival_rate": float(sum(r.cpu_eval.get("survival_rate", 0) for r in results) / len(results)),
        "mean_return": float(sum(r.cpu_eval["mean_return"] for r in results) / len(results)),
        "stage2_all_seeds_pass": all(r.stage2_pass for r in results),
        "best_seed": max(results, key=lambda r: r.cpu_eval["mean_return"]).seed,
    }
    out = artifacts_dir / "ppo_stage2_campaign.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def train_seeds(
    seeds: Sequence[int],
    *,
    artifacts_dir: Path = Path("artifacts"),
    total_env_steps: int = 50_000,
    nworld: int = 16,
    rollout_steps: int = 128,
    max_episode_steps: int = 400,
) -> dict[str, Any]:
    thresholds = load_gate_thresholds(artifacts_dir / "stand_balance_gate_thresholds.json")
    model, _ = load_scene()
    control_hz = 1.0 / float(model.opt.timestep)

    results: list[SeedRunResult] = []

    for seed in seeds:
        ckpt = artifacts_dir / f"ppo_stand_balance_seed{seed}.pt"
        cfg = PpoConfig(
            total_env_steps=total_env_steps,
            nworld=nworld,
            rollout_steps=rollout_steps,
            max_episode_steps=max_episode_steps,
            seed=int(seed),
            checkpoint_path=ckpt,
        )
        train_out = train_ppo(cfg)
        surv_steps = int(thresholds.raw.get("stage2_cpu_eval", {}).get("survival_steps", 200))
        cpu = eval_policy_cpu_detailed(
            ckpt,
            episodes=thresholds.stage2_cpu_eval.episodes_per_seed,
            max_steps=thresholds.stage2_cpu_eval.max_episode_steps,
            seed=int(seed) + 10_000,
            survival_steps=surv_steps,
        )
        passed = stage2_cpu_passes(
            cpu["mean_return"],
            cpu["success_rate"],
            thresholds,
            survival_rate=float(cpu.get("survival_rate", 0.0)),
        )
        cpu_path = ckpt.with_suffix(".cpu_eval.json")
        cpu_path.write_text(json.dumps(cpu, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        results.append(
            SeedRunResult(
                seed=int(seed),
                checkpoint=ckpt,
                train_log=train_out.artifacts_log,
                cpu_eval=cpu,
                stage2_pass=passed,
            )
        )

    summary: dict[str, Any] = {
        "kind": "g1_rl_stage2_campaign",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "control_hz": control_hz,
        "observation_dim": thresholds.contract_obs_dim,
        "action_dim": thresholds.contract_act_dim,
        "total_env_steps_per_seed": total_env_steps,
        "seeds": list(seeds),
        "thresholds_file": str((artifacts_dir / "stand_balance_gate_thresholds.json").resolve()),
        "runs": [
            {
                "seed": r.seed,
                "checkpoint": str(r.checkpoint.resolve()),
                "train_log": str(r.train_log.resolve()),
                "cpu_eval": r.cpu_eval,
                "stage2_pass": r.stage2_pass,
            }
            for r in results
        ],
        "mean_success_rate": float(
            sum(r.cpu_eval["success_rate"] for r in results) / max(len(results), 1)
        ),
        "mean_survival_rate": float(
            sum(float(r.cpu_eval.get("survival_rate", 0)) for r in results) / max(len(results), 1)
        ),
        "mean_return": float(sum(r.cpu_eval["mean_return"] for r in results) / max(len(results), 1)),
        "stage2_all_seeds_pass": all(r.stage2_pass for r in results),
        "best_seed": max(results, key=lambda r: r.cpu_eval["mean_return"]).seed if results else None,
    }
    out = artifacts_dir / "ppo_stage2_campaign.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary