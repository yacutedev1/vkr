"""Zip-path guard and frozen (PyInstaller) scene loading for load_scene."""

from __future__ import annotations

from pathlib import Path

import pytest

from g1_assets import SCENE_XML
from g1_sim.sim import (
    assert_not_inside_zip,
    is_frozen,
    load_scene,
    path_looks_inside_zip,
)


@pytest.mark.parametrize(
    "path,expected",
    [
        (r"C:\Users\a\Downloads\g1_demo_windows_onedir.zip\g1_demo\_internal\g1_assets\scene_29dof.xml", True),
        (r"C:/Users/a/Downloads/bundle.zip/g1_demo/g1_demo.exe", True),
        ("/tmp/bundle.ZIP/g1_demo/_internal", True),
        ("/tmp/not_a_zip_dir/g1_demo", False),
        (SCENE_XML, False),
        (None, False),
    ],
)
def test_path_looks_inside_zip(path, expected):
    assert path_looks_inside_zip(path) is expected


def test_assert_not_inside_zip_message():
    with pytest.raises(RuntimeError, match=r"Extract the archive|распакуйте архив"):
        assert_not_inside_zip(
            r"C:\Users\a\Downloads\g1_demo_windows_onedir.zip\g1_demo\_internal\g1_assets\scene_29dof.xml"
        )


def test_load_scene_rejects_zip_path():
    zip_scene = Path(
        r"/tmp/g1_demo_windows_onedir.zip/g1_demo/_internal/g1_assets/scene_29dof.xml"
    )
    with pytest.raises(RuntimeError, match=r"\.zip"):
        load_scene(zip_scene)


def test_load_scene_frozen_uses_asset_map(monkeypatch):
    """Under sys.frozen, load via from_xml_string + relative assets (meshdir/includes)."""
    monkeypatch.setattr("g1_sim.sim.sys.frozen", True, raising=False)
    assert is_frozen()
    model, data = load_scene(SCENE_XML)
    assert model.nq == 36
    assert model.nu == 29
    assert data.time == 0.0


def test_load_scene_missing_file():
    with pytest.raises(FileNotFoundError, match="Scene XML not found"):
        load_scene(Path("/tmp/definitely_missing_scene_29dof.xml"))
