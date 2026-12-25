"""Критерии успеха StandBalance (см. ``artifacts/stand_balance_gate_thresholds.json``)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_THRESHOLDS_PATH = Path("artifacts/stand_balance_gate_thresholds.json")


@dataclass(frozen=True)
class Stage2CpuCriteria:
    episodes_per_seed: int
    max_episode_steps: int
    min_mean_episode_return: float
    min_success_rate: float


@dataclass(frozen=True)
class GateThresholds:
    version: str
    stage2_cpu_eval: Stage2CpuCriteria
    contract_obs_dim: int
    contract_act_dim: int
    max_abs_ctrl: float
    raw: dict[str, Any]


def load_gate_thresholds(path: Path | None = None) -> GateThresholds:
    src = path or DEFAULT_THRESHOLDS_PATH
    doc = json.loads(Path(src).read_text(encoding="utf-8"))
    s2 = doc["stage2_cpu_eval"]
    ctrl = doc["ctrl_limits"]
    contract = doc["contract"]
    return GateThresholds(
        version=str(doc.get("version", "v1")),
        stage2_cpu_eval=Stage2CpuCriteria(
            episodes_per_seed=int(s2["episodes_per_seed"]),
            max_episode_steps=int(s2["max_episode_steps"]),
            min_mean_episode_return=float(s2["min_mean_episode_return"]),
            min_success_rate=float(s2["min_success_rate"]),
        ),
        contract_obs_dim=int(contract["observation_dim"]),
        contract_act_dim=int(contract["action_dim"]),
        max_abs_ctrl=float(ctrl["max_abs_ctrl"]),
        raw=doc,
    )


def stage2_cpu_passes(
    mean_return: float,
    success_rate: float,
    thresholds: GateThresholds,
    *,
    survival_rate: float = 0.0,
) -> bool:
    c = thresholds.stage2_cpu_eval
    raw = thresholds.raw.get("stage2_cpu_eval", {})
    min_survival_rate = float(raw.get("min_survival_rate", 0.0))
    stand_ok = success_rate >= c.min_success_rate
    survival_ok = survival_rate >= min_survival_rate
    return (
        mean_return >= c.min_mean_episode_return
        and (stand_ok or survival_ok)
    )