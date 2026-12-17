"""Журнал короткого прогона, диск (NPZ), CPU-replay и отчёт расхождения."""

from .io import load_run, save_run
from .log import RunLog
from .metrics import DiscrepancyMetrics, compute_discrepancy
from .record import record_run
from .replay import replay_run, trajectories_close
from .report import (
    build_report,
    compare_run_to_model,
    format_markdown_report,
    format_text_report,
    write_report,
)
from .plot import write_trajectory_goal_plot, write_trajectory_goal_svg
from .sysid import SysIdRequest, SysIdResult, identify_parameters

__all__ = [
    "DiscrepancyMetrics",
    "RunLog",
    "SysIdRequest",
    "SysIdResult",
    "build_report",
    "compare_run_to_model",
    "compute_discrepancy",
    "format_markdown_report",
    "format_text_report",
    "identify_parameters",
    "load_run",
    "record_run",
    "replay_run",
    "save_run",
    "trajectories_close",
    "write_report",
    "write_trajectory_goal_plot",
    "write_trajectory_goal_svg",
]
