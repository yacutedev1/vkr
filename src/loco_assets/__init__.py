"""MJCF assets for simple locomotion robots (Hopper, Walker2d, HalfCheetah)."""

from __future__ import annotations

from pathlib import Path

ASSETS_DIR = Path(__file__).resolve().parent

ROBOT_XML: dict[str, Path] = {
    "hopper": ASSETS_DIR / "hopper.xml",
    "walker2d": ASSETS_DIR / "walker2d.xml",
    "half_cheetah": ASSETS_DIR / "half_cheetah.xml",
}


def xml_path(robot_id: str) -> Path:
    rid = robot_id.strip().lower()
    if rid not in ROBOT_XML:
        raise ValueError(f"unknown loco robot {robot_id!r}; expected {sorted(ROBOT_XML)}")
    path = ROBOT_XML[rid]
    if not path.is_file():
        raise FileNotFoundError(path)
    return path
