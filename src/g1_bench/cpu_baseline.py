"""CPU baseline: скорость шага MuJoCo на G1."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import mujoco
import numpy as np

from g1_sim import load_scene
from g1_sim.episode import reset_episode, run_episode
from g1_task import StandBalance, TaskContract

BenchMode = Literal["physics_only", "stand_balance_loop"]


@dataclass(frozen=True)
class CpuBenchConfig:
    warmup_steps: int = 200
    measure_steps: int = 2000
    mode: BenchMode = "physics_only"
    max_episode_steps: int = 10_000
    seed: int = 0


def _bench_physics_only(model: mujoco.MjModel, data: mujoco.MjData, cfg: CpuBenchConfig) -> dict[str, Any]:
    rng = np.random.default_rng(cfg.seed)
    for _ in range(cfg.warmup_steps):
        data.ctrl[:] = rng.uniform(-2.0, 2.0, model.nu)
        mujoco.mj_step(model, data)

    reset_episode(model, data)
    t0 = time.perf_counter()
    for _ in range(cfg.measure_steps):
        data.ctrl[:] = rng.uniform(-2.0, 2.0, model.nu)
        mujoco.mj_step(model, data)
    elapsed = time.perf_counter() - t0
    return {
        "mode": "physics_only",
        "measure_steps": cfg.measure_steps,
        "elapsed_s": elapsed,
        "steps_per_second": cfg.measure_steps / elapsed if elapsed > 0 else 0.0,
    }


def _bench_stand_balance_loop(model: mujoco.MjModel, data: mujoco.MjData, cfg: CpuBenchConfig) -> dict[str, Any]:
    contract = TaskContract(model)
    task = StandBalance(model, contract=contract)
    zeros = np.zeros(contract.action_dim, dtype=float)

    def action_fn(obs, _t):
        return contract.make_action(zeros)

    # Прогрев нескольких коротких эпизодов.
    for _ in range(3):
        run_episode(
            model,
            data,
            contract,
            max_steps=min(200, cfg.warmup_steps),
            action_fn=action_fn,
            task=task,
            reset=True,
        )

    reset_episode(model, data)
    t0 = time.perf_counter()
    env_steps = 0
    episodes = 0
    while env_steps < cfg.measure_steps:
        result = run_episode(
            model,
            data,
            contract,
            max_steps=cfg.max_episode_steps,
            action_fn=action_fn,
            task=task,
            reset=True,
        )
        env_steps += result.steps
        episodes += 1
    elapsed = time.perf_counter() - t0
    return {
        "mode": "stand_balance_loop",
        "target_env_steps": cfg.measure_steps,
        "env_steps": env_steps,
        "episodes": episodes,
        "elapsed_s": elapsed,
        "env_steps_per_second": env_steps / elapsed if elapsed > 0 else 0.0,
    }


def run_cpu_baseline(cfg: CpuBenchConfig) -> dict[str, Any]:
    model, data = load_scene()
    if cfg.mode == "physics_only":
        stats = _bench_physics_only(model, data, cfg)
    elif cfg.mode == "stand_balance_loop":
        stats = _bench_stand_balance_loop(model, data, cfg)
    else:
        raise ValueError(f"unknown mode {cfg.mode!r}")
    return stats


def build_cpu_baseline_document(
    cfg: CpuBenchConfig,
    passport: dict[str, Any] | None = None,
) -> dict[str, Any]:
    stats = run_cpu_baseline(cfg)
    return {
        "kind": "g1_cpu_baseline",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config": {
            "warmup_steps": cfg.warmup_steps,
            "measure_steps": cfg.measure_steps,
            "mode": cfg.mode,
            "max_episode_steps": cfg.max_episode_steps,
            "seed": cfg.seed,
        },
        "passport": passport,
        "results": stats,
    }


def write_cpu_baseline(
    path: Path,
    cfg: CpuBenchConfig,
    *,
    passport: dict[str, Any] | None = None,
) -> dict[str, Any]:
    doc = build_cpu_baseline_document(cfg, passport=passport)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return doc