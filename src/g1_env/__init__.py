"""Векторизованные среды G1 (headless, multiprocess на одном ПК)."""

from .benchmark import BenchmarkResult, run_benchmark, write_benchmark_json
from .collect import EpisodeRollout, collect_episode, collect_episode_worker
from .env import G1Env, StepResult
from .scenario import ScenarioConfig, layout_for_scenario, load_scenario, save_scenario
from .vector import SubprocVectorEnv, VectorStepResult

__all__ = [
    "BenchmarkResult",
    "EpisodeRollout",
    "G1Env",
    "ScenarioConfig",
    "StepResult",
    "SubprocVectorEnv",
    "VectorStepResult",
    "collect_episode",
    "collect_episode_worker",
    "layout_for_scenario",
    "load_scenario",
    "run_benchmark",
    "save_scenario",
    "write_benchmark_json",
]