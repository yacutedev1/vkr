"""Журнал короткого прогона, диск (NPZ), CPU-replay и отчёт расхождения."""

from .io import load_run, load_run_meta, save_run
from .batch_report import batch_twin_report
from .meta import RunMeta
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
from .sysid_fit import DampingFitResult, fit_dof_damping_scale

__all__ = [
    "DampingFitResult",
    "DiscrepancyMetrics",
    "RunLog",
    "RunMeta",
    "SysIdRequest",
    "SysIdResult",
    "batch_twin_report",
    "build_report",
    "compare_run_to_model",
    "compute_discrepancy",
    "format_markdown_report",
    "format_text_report",
    "fit_dof_damping_scale",
    "identify_parameters",
    "load_run",
    "load_run_meta",
    "record_run",
    "replay_run",
    "save_run",
    "trajectories_close",
    "write_report",
    "write_trajectory_goal_plot",
    "write_trajectory_goal_svg",
]
