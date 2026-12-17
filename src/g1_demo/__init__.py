"""Визуальное демо G1: сессия симуляции + GUI поверх g1_sim / g1_twin / g1_task."""

from .controller import DemoController, DemoStatus
from .snapshot import render_snapshot

__all__ = ["DemoController", "DemoStatus", "render_snapshot"]
