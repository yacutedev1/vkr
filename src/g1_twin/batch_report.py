"""Пакетный twin-отчёт по каталогу RunLog NPZ."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .io import load_run, load_run_meta
from .report import compare_run_to_model, write_report


def batch_twin_report(
    out_dir: Path | str,
    *,
    logs_dir: Path | str,
    glob_pattern: str = "*.npz",
) -> Path:
    """Для каждого NPZ в ``logs_dir`` — replay report в ``out_dir``."""
    from g1_sim import load_scene

    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    root = Path(logs_dir)
    model, _ = load_scene()
    entries: list[dict[str, Any]] = []

    for log_path in sorted(root.glob(glob_pattern)):
        if not log_path.is_file():
            continue
        recorded = load_run(log_path)
        meta = load_run_meta(log_path)
        _pred, _metrics, report = compare_run_to_model(model, recorded, log_path=str(log_path))
        per_path = dest / f"{log_path.stem}_report.json"
        write_report(report, per_path)
        entry = {
            "log": str(log_path),
            "report": str(per_path),
            "trajectories_close": report.get("trajectories_close"),
            "qpos_rmse": report.get("metrics", {}).get("qpos_rmse"),
        }
        if meta is not None:
            entry["meta"] = json.loads(meta.to_json())
        entries.append(entry)

    summary = {
        "kind": "g1_twin.batch_report",
        "version": 1,
        "logs_dir": str(root),
        "count": len(entries),
        "entries": entries,
    }
    summary_path = dest / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary_path