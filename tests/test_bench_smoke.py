"""Smoke для g1_bench (этапы 0–1)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from g1_bench.cpu_baseline import CpuBenchConfig, run_cpu_baseline
from g1_bench.passport import collect_passport


def test_passport_has_mujoco_dims():
    doc = collect_passport()
    assert doc["mujoco"]["nu"] == 29
    assert doc["mujoco"]["nq"] == 36


def test_cpu_baseline_physics_only_fast():
    stats = run_cpu_baseline(CpuBenchConfig(warmup_steps=5, measure_steps=20, mode="physics_only"))
    assert stats["steps_per_second"] > 100.0


@pytest.mark.parametrize("steps", [15])
def test_warp_cpu_compare_if_installed(steps: int):
    mujoco_warp = pytest.importorskip("mujoco_warp")
    _ = mujoco_warp
    from g1_bench.compare import compare_trajectories

    doc = compare_trajectories(steps=steps, seed=0)
    assert doc["metrics"]["qpos_max_abs"] < 1e-3


def test_warp_point_if_installed(tmp_path: Path):
    mujoco_warp = pytest.importorskip("mujoco_warp")
    _ = mujoco_warp
    from g1_assets import SCENE_XML
    from g1_bench.warp_bench import run_warp_point

    point = run_warp_point(SCENE_XML, nworld=1, nstep=30, njmax=4096, nconmax=512, timeout_s=600.0)
    assert point["exit_code"] == 0
    assert point["metrics"].get("steps_per_second", 0) > 0
    out = tmp_path / "warp_point.json"
    out.write_text(json.dumps(point), encoding="utf-8")