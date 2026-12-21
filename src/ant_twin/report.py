"""Twin replay для Ant (тот же RunLog что у G1)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ant_env import AntWalkEnv
from g1_twin import compare_run_to_model, load_run, write_report


def compare_ant_log(
    log_path: Path | str,
    *,
    out_json: Path | str | None = None,
) -> dict[str, Any]:
    recorded = load_run(log_path)
    env = AntWalkEnv()
    if recorded.nq != env.model.nq:
        raise ValueError("RunLog dims do not match Ant model")
    _pred, _metrics, report = compare_run_to_model(env.model, recorded, log_path=str(log_path))
    report["robot"] = "ant"
    if out_json is not None:
        write_report(report, out_json)
    else:
        out_json = Path(log_path).with_suffix(".twin.json")
        write_report(report, out_json)
    return report