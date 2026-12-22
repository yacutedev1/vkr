"""Персистентные настройки Sim Lab (пути, пресеты, последняя модель)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


SETTINGS_NAME = "sim_lab_settings.json"


@dataclass
class LabSettings:
    default_out_ant: str = "sim_lab_ant"
    default_out_g1: str = "sim_lab_g1"
    models_dir: str = "models"
    last_robot: str = "ant"
    last_ckpt_ant: str = ""
    last_ckpt_g1: str = ""
    last_demo_ckpt: str = "sim_lab_g1/g1_ppo.pt"
    twin_log: str = "sim_lab_g1_demo/run.npz"
    reports_dir: str = "reports"
    auto_open_curve: bool = False
    language: str = "ru"
    sim_speed: float = 1.0
    g1_default_task: str = "stand_balance"
    g1_default_policy: str = "stand"
    extra: dict[str, Any] = field(default_factory=dict)


def settings_path(base: Path | None = None) -> Path:
    root = Path(base) if base is not None else Path.cwd()
    return root / SETTINGS_NAME


def load_settings(base: Path | None = None) -> LabSettings:
    path = settings_path(base)
    if not path.is_file():
        return LabSettings()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return LabSettings()
    known = {f.name for f in LabSettings.__dataclass_fields__.values()}  # type: ignore[attr-defined]
    kwargs: dict[str, Any] = {}
    extra: dict[str, Any] = {}
    for key, value in raw.items():
        if key in known and key != "extra":
            kwargs[key] = value
        else:
            extra[key] = value
    if "extra" in raw and isinstance(raw["extra"], dict):
        extra.update(raw["extra"])
    return LabSettings(**kwargs, extra=extra)


def save_settings(settings: LabSettings, base: Path | None = None) -> Path:
    path = settings_path(base)
    path.write_text(
        json.dumps(asdict(settings), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return path
