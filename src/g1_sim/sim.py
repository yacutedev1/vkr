"""Загрузка scene_29dof.xml и шаг физики."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import mujoco

from g1_assets import SCENE_XML

# Windows Explorer virtual paths look like ``C:\\...\\bundle.zip\\g1_demo\\...``.
# MuJoCo's OS resource provider cannot open those (ParseXML: No provider found).
_ZIP_PATH_RE = re.compile(r"\.zip(?:[/\\]|$)", re.IGNORECASE)

_ZIP_RUN_ERROR = (
    "Cannot run from inside a .zip archive.\n"
    "Extract the archive first, then run g1_demo.exe (or Launch_G1_Demo.bat).\n"
    "Нельзя запускать изнутри архива .zip.\n"
    "Сначала распакуйте архив, затем запустите g1_demo.exe (или Launch_G1_Demo.bat)."
)


def path_looks_inside_zip(path: Path | str | None) -> bool:
    """True if ``path`` contains a ``.zip/`` or ``.zip\\`` segment (or ends with ``.zip``)."""
    if path is None:
        return False
    return bool(_ZIP_PATH_RE.search(str(path)))


def assert_not_inside_zip(*paths: Path | str | None) -> None:
    """Raise a clear bilingual error if any path is under an unextracted ``.zip``."""
    for path in paths:
        if path_looks_inside_zip(path):
            raise RuntimeError(_ZIP_RUN_ERROR)


def is_frozen() -> bool:
    """True when running as a PyInstaller (or similar) frozen binary."""
    return bool(getattr(sys, "frozen", False)) or hasattr(sys, "_MEIPASS")


def _frozen_roots() -> list[Path | str]:
    roots: list[Path | str] = []
    exe = getattr(sys, "executable", None)
    if exe:
        roots.append(exe)
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        roots.append(meipass)
    return roots


def _asset_map_for_scene(scene_path: Path) -> dict[str, bytes]:
    """Relative paths → bytes for includes/meshes next to the scene XML."""
    assets_dir = scene_path.parent
    assets: dict[str, bytes] = {}
    for path in assets_dir.rglob("*"):
        if not path.is_file() or path == scene_path:
            continue
        # Skip Python / packaging noise if present beside MJCF.
        if path.suffix.lower() in {".py", ".pyc", ".pyo"}:
            continue
        assets[path.relative_to(assets_dir).as_posix()] = path.read_bytes()
    return assets


def _load_model(scene_path: Path) -> mujoco.MjModel:
    """Load MJCF; use in-memory assets when frozen so meshdir/includes resolve."""
    if is_frozen():
        xml = scene_path.read_text(encoding="utf-8")
        return mujoco.MjModel.from_xml_string(xml, _asset_map_for_scene(scene_path))
    return mujoco.MjModel.from_xml_path(str(scene_path))


def load_scene(xml_path: Path | str | None = None) -> tuple[mujoco.MjModel, mujoco.MjData]:
    path = Path(xml_path) if xml_path is not None else SCENE_XML
    assert_not_inside_zip(path, *_frozen_roots())
    if not path.is_file():
        raise FileNotFoundError(f"Scene XML not found: {path}")
    model = _load_model(path)
    data = mujoco.MjData(model)
    return model, data


def load_scene_from_xml_string(
    xml: str,
    *,
    assets_dir: Path | str | None = None,
) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Собрать модель из MJCF-строки; assets (include/meshes) из ``assets_dir``.

    Нужно для compose сцены с props: include ``g1_29dof.xml`` и STL резолвятся
    через in-memory asset map (как в frozen-режиме).
    """
    root = Path(assets_dir) if assets_dir is not None else SCENE_XML.parent
    assert_not_inside_zip(root, *_frozen_roots())
    # _asset_map_for_scene ожидает путь к scene-файлу внутри каталога ассетов.
    scene_anchor = root / "scene_29dof.xml"
    if not scene_anchor.is_file():
        scene_anchor = root
        assets = {
            p.relative_to(root).as_posix(): p.read_bytes()
            for p in root.rglob("*")
            if p.is_file() and p.suffix.lower() not in {".py", ".pyc", ".pyo"}
        }
    else:
        assets = _asset_map_for_scene(scene_anchor)
    model = mujoco.MjModel.from_xml_string(xml, assets)
    data = mujoco.MjData(model)
    return model, data


def step(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    n: int = 1,
) -> None:
    if n < 0:
        raise ValueError("n must be >= 0")
    for _ in range(n):
        mujoco.mj_step(model, data)
