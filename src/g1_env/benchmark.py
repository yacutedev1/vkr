"""Бенчмарк throughput: одна среда vs vector env на одном ПК."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .env import G1Env
from .scenario import ScenarioConfig
from .vector import SubprocVectorEnv


@dataclass(frozen=True)
class BenchmarkResult:
    mode: str
    n_envs: int
    total_steps: int
    wall_seconds: float
    steps_per_second: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _run_sync(env: G1Env, total_steps: int) -> float:
    obs = env.reset()
    action = np.zeros(env.action_dim, dtype=float)
    t0 = time.perf_counter()
    for _ in range(total_steps):
        out = env.step(action)
        obs = out.obs
        if out.terminated or out.truncated:
            obs = env.reset()
    return time.perf_counter() - t0


def _run_vector(vec: SubprocVectorEnv, total_steps: int) -> float:
    obs = vec.reset()
    action = np.zeros((vec.n_envs, vec.action_dim), dtype=float)
    steps = 0
    t0 = time.perf_counter()
    while steps < total_steps:
        vec.step(action)
        steps += vec.n_envs
    return time.perf_counter() - t0


def run_benchmark(
    *,
    total_steps: int = 200,
    n_envs_list: tuple[int, ...] = (1, 2, 4),
    scenario: ScenarioConfig | None = None,
) -> list[BenchmarkResult]:
    """Сравнить steps/sec для sync=1 и SubprocVectorEnv."""
    if total_steps < 1:
        raise ValueError("total_steps must be >= 1")
    sc = scenario or ScenarioConfig(task="stand_balance", max_episode_steps=10_000)
    results: list[BenchmarkResult] = []

    env = G1Env(sc)
    wall = _run_sync(env, total_steps)
    results.append(
        BenchmarkResult(
            mode="sync",
            n_envs=1,
            total_steps=total_steps,
            wall_seconds=wall,
            steps_per_second=total_steps / wall if wall > 0 else 0.0,
        )
    )

    for n in n_envs_list:
        if n < 2:
            continue
        with SubprocVectorEnv(n, sc) as vec:
            # vector считает шаги как n_envs за один step()
            rounds = max(1, total_steps // n)
            effective = rounds * n
            wall = _run_vector(vec, effective)
        results.append(
            BenchmarkResult(
                mode="subproc_vector",
                n_envs=n,
                total_steps=effective,
                wall_seconds=wall,
                steps_per_second=effective / wall if wall > 0 else 0.0,
            )
        )
    return results


def write_benchmark_json(path: Path | str, results: list[BenchmarkResult]) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "kind": "g1_env.benchmark",
        "version": 1,
        "results": [r.to_dict() for r in results],
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out