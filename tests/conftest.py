"""CI-friendly pytest hooks (headless MuJoCo, skip subprocess envs on GHA)."""

from __future__ import annotations

import os
import sys

# Must run before any test module imports mujoco (collection order).
if os.environ.get("GITHUB_ACTIONS") == "true" and sys.platform == "linux":
    os.environ.setdefault("MUJOCO_GL", "osmesa")

import pytest


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "subproc: uses multiprocessing vector env (skipped on GitHub Actions)",
    )
    config.addinivalue_line(
        "markers",
        "render: MuJoCo offscreen Renderer (skipped on GitHub Actions)",
    )


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    if os.environ.get("GITHUB_ACTIONS") != "true":
        return
    skip_subproc = pytest.mark.skip(
        reason="subprocess vector env / pool is skipped on GitHub Actions"
    )
    skip_slow = pytest.mark.skip(reason="slow integration skipped on GitHub Actions")
    skip_render = pytest.mark.skip(
        reason="MuJoCo offscreen rendering skipped on GitHub Actions"
    )
    for item in items:
        if "subproc" in item.keywords:
            item.add_marker(skip_subproc)
        if "slow" in item.keywords:
            item.add_marker(skip_slow)
        if "render" in item.keywords:
            item.add_marker(skip_render)