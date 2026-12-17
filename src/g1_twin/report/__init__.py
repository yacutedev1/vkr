"""Отчёт расхождения recorded RunLog vs replay модели (JSON / текст / markdown)."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mujoco

from g1_sim.sim import load_scene

from ..io import load_run
from ..log import RunLog
from ..metrics import DiscrepancyMetrics, compute_discrepancy
from ..replay import replay_run, trajectories_close


def build_report(
    recorded: RunLog,
    predicted: RunLog,
    *,
    log_path: str | None = None,
    scene_path: str | None = None,
    close_rtol: float = 1e-9,
    close_atol: float = 1e-9,
) -> dict[str, Any]:
    """Собрать словарь отчёта (метрики + метаданные)."""
    metrics = compute_discrepancy(recorded, predicted)
    close = trajectories_close(
        recorded, predicted, rtol=close_rtol, atol=close_atol
    )
    return {
        "kind": "g1_twin.replay_discrepancy",
        "version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "log_path": log_path,
        "scene_path": scene_path,
        "n_steps": metrics.n_steps,
        "nq": recorded.nq,
        "nv": recorded.nv,
        "nu": recorded.nu,
        "timestep": recorded.timestep,
        "trajectories_close": close,
        "close_rtol": close_rtol,
        "close_atol": close_atol,
        "metrics": metrics.to_dict(),
    }


def compare_run_to_model(
    model: mujoco.MjModel,
    recorded: RunLog,
    *,
    log_path: str | None = None,
    scene_path: str | None = None,
    close_rtol: float = 1e-9,
    close_atol: float = 1e-9,
) -> tuple[RunLog, DiscrepancyMetrics, dict[str, Any]]:
    """Replay на модели и отчёт расхождения с ``recorded``."""
    predicted = replay_run(model, recorded)
    metrics = compute_discrepancy(recorded, predicted)
    report = build_report(
        recorded,
        predicted,
        log_path=log_path,
        scene_path=scene_path,
        close_rtol=close_rtol,
        close_atol=close_atol,
    )
    return predicted, metrics, report


def format_text_report(report: dict[str, Any]) -> str:
    """Короткий текстовый отчёт для CLI / статуса демо."""
    m = report["metrics"]
    lines = [
        "g1_twin replay discrepancy",
        f"log={report.get('log_path') or '—'}",
        f"n_steps={report['n_steps']} nq={report['nq']} nv={report['nv']} nu={report['nu']}",
        f"trajectories_close={report['trajectories_close']}",
        f"qpos_rmse={m['qpos_rmse']:.6e}  qpos_max_abs={m['qpos_max_abs']:.6e}",
        f"joint_qpos_rmse={m['joint_qpos_rmse']:.6e}  "
        f"joint_qpos_max_abs={m['joint_qpos_max_abs']:.6e}",
        f"qvel_rmse={m['qvel_rmse']:.6e}  qvel_max_abs={m['qvel_max_abs']:.6e}",
        f"joint_qvel_rmse={m['joint_qvel_rmse']:.6e}  "
        f"joint_qvel_max_abs={m['joint_qvel_max_abs']:.6e}",
        f"times_max_abs={m['times_max_abs']:.6e}  commands_match={m['commands_match']}",
    ]
    return "\n".join(lines)


def format_markdown_report(report: dict[str, Any]) -> str:
    """Простой markdown-отчёт."""
    m = report["metrics"]
    return "\n".join(
        [
            "# Twin replay discrepancy",
            "",
            f"- log: `{report.get('log_path') or '—'}`",
            f"- scene: `{report.get('scene_path') or '—'}`",
            f"- generated_at: `{report.get('generated_at')}`",
            f"- n_steps: **{report['n_steps']}**",
            f"- trajectories_close: **{report['trajectories_close']}**",
            "",
            "| metric | value |",
            "|---|---|",
            f"| qpos_rmse | `{m['qpos_rmse']:.6e}` |",
            f"| qpos_max_abs | `{m['qpos_max_abs']:.6e}` |",
            f"| joint_qpos_rmse | `{m['joint_qpos_rmse']:.6e}` |",
            f"| joint_qpos_max_abs | `{m['joint_qpos_max_abs']:.6e}` |",
            f"| qvel_rmse | `{m['qvel_rmse']:.6e}` |",
            f"| qvel_max_abs | `{m['qvel_max_abs']:.6e}` |",
            f"| joint_qvel_rmse | `{m['joint_qvel_rmse']:.6e}` |",
            f"| joint_qvel_max_abs | `{m['joint_qvel_max_abs']:.6e}` |",
            f"| times_max_abs | `{m['times_max_abs']:.6e}` |",
            f"| commands_match | `{m['commands_match']}` |",
            "",
        ]
    )


def write_report(
    report: dict[str, Any],
    out: Path | str,
    *,
    text_out: Path | str | None = None,
    markdown_out: Path | str | None = None,
) -> Path:
    """Записать JSON-отчёт; опционально текст / markdown рядом."""
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if text_out is not None:
        tpath = Path(text_out)
        tpath.parent.mkdir(parents=True, exist_ok=True)
        tpath.write_text(format_text_report(report) + "\n", encoding="utf-8")
    if markdown_out is not None:
        mpath = Path(markdown_out)
        mpath.parent.mkdir(parents=True, exist_ok=True)
        mpath.write_text(format_markdown_report(report), encoding="utf-8")
    return path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="g1-twin-report",
        description=(
            "Цифровой двойник (CPU): сравнить RunLog с replay тех же команд "
            "и записать отчёт расхождения (RMSE / max abs)."
        ),
    )
    parser.add_argument(
        "--log",
        type=Path,
        required=True,
        help="путь к NPZ RunLog",
    )
    parser.add_argument(
        "--out",
        "-o",
        type=Path,
        default=Path("report.json"),
        help="путь к JSON-отчёту (по умолчанию report.json)",
    )
    parser.add_argument(
        "--text",
        type=Path,
        default=None,
        help="опционально: записать текстовый отчёт",
    )
    parser.add_argument(
        "--markdown",
        type=Path,
        default=None,
        help="опционально: записать markdown-отчёт",
    )
    parser.add_argument(
        "--scene",
        type=Path,
        default=None,
        help="опционально: путь к MJCF (по умолчанию встроенная сцена G1)",
    )
    parser.add_argument(
        "--rtol",
        type=float,
        default=1e-9,
        help="rtol для trajectories_close",
    )
    parser.add_argument(
        "--atol",
        type=float,
        default=1e-9,
        help="atol для trajectories_close",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    recorded = load_run(args.log)
    model, _data = load_scene(args.scene) if args.scene is not None else load_scene()
    _predicted, metrics, report = compare_run_to_model(
        model,
        recorded,
        log_path=str(args.log),
        scene_path=str(args.scene) if args.scene is not None else None,
        close_rtol=args.rtol,
        close_atol=args.atol,
    )
    write_report(
        report,
        args.out,
        text_out=args.text,
        markdown_out=args.markdown,
    )
    print(format_text_report(report))
    print(f"wrote={args.out}")
    if args.text is not None:
        print(f"wrote_text={args.text}")
    if args.markdown is not None:
        print(f"wrote_markdown={args.markdown}")
    return 0 if report["trajectories_close"] else 1


__all__ = [
    "DiscrepancyMetrics",
    "build_parser",
    "build_report",
    "compare_run_to_model",
    "format_markdown_report",
    "format_text_report",
    "main",
    "write_report",
]


