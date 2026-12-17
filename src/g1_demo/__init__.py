"""Визуальное демо G1: сессия симуляции + GUI поверх g1_sim / g1_twin / g1_task."""

from .controller import DemoController, DemoStatus
from .experiment import ExperimentResult, run_experiment
from .props import Prop, PropLayout, load_layout, load_scene_with_props, save_layout
from .snapshot import render_snapshot

__all__ = [
    "DemoController",
    "DemoStatus",
    "ExperimentResult",
    "Prop",
    "PropLayout",
    "load_layout",
    "load_scene_with_props",
    "render_snapshot",
    "run_experiment",
    "save_layout",
]
