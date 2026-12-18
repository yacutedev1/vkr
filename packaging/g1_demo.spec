# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for standalone g1_demo (Windows onedir).

Build on Windows (recommended):
  powershell -ExecutionPolicy Bypass -File scripts\\build_windows_exe.ps1

Produces:
  dist\\g1_demo\\g1_demo.exe   (+ _internal\\ with MuJoCo DLLs and G1 assets)
  dist\\Launch_G1_Demo.bat     (double-click shortcut next to the folder)

onedir is intentional: MuJoCo ships native DLLs/plugins that are fragile in
onefile (temp extract + DLL search path). Bundle size is large; that is OK.
"""

from __future__ import annotations

from pathlib import Path

from PyInstaller.building.api import COLLECT, EXE, PYZ
from PyInstaller.building.build_main import Analysis
from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_dynamic_libs

SPEC_DIR = Path(SPECPATH).resolve()  # noqa: F821 — injected by PyInstaller
REPO_ROOT = SPEC_DIR.parent
ENTRY = SPEC_DIR / "g1_demo_entry.py"

datas: list = []
binaries: list = []
hiddenimports: list = []

# G1 MJCF + STL meshes (package-data).
datas += collect_data_files("g1_assets")

# Unitree ONNX policies (walk/stand/jump) — without these UI falls back incorrectly.
datas += collect_data_files("g1_demo")

# onnxruntime for Unitree locomotion (walk / avoid / jump).
try:
    ort_datas, ort_bins, ort_hidden = collect_all("onnxruntime")
    datas += ort_datas
    binaries += ort_bins
    hiddenimports += ort_hidden
except Exception:
    pass

# MuJoCo: native libs, plugins, GL backends. Skip docs/testdata/studio bloat.
def _mujoco_keep(name: str) -> bool:
    return not name.startswith(
        (
            "mujoco.sysid",
            "mujoco.studio",
            "mujoco.doc",
            "mujoco.testdata",
            "mujoco.usd",
        )
    )


mj_datas, mj_bins, mj_hidden = collect_all(
    "mujoco",
    include_py_files=True,
    filter_submodules=_mujoco_keep,
)
# collect_all still pulls many data files; drop heavy non-runtime trees.
mj_datas = [
    item
    for item in mj_datas
    if not any(
        part in str(item[0]).replace("\\", "/")
        for part in ("/doc/", "/testdata/", "/studio/", "/sysid/", "/usd/")
    )
]
datas += mj_datas
binaries += mj_bins
hiddenimports += mj_hidden
binaries += collect_dynamic_libs("mujoco")

# dearpygui (companion / embedded panel)
dpg_datas, dpg_bins, dpg_hidden = collect_all("dearpygui")
datas += dpg_datas
binaries += dpg_bins
hiddenimports += dpg_hidden

# glfw ships a native binary; let Analysis pull numpy/OpenGL via imports.
try:
    glfw_datas, glfw_bins, glfw_hidden = collect_all("glfw")
    datas += glfw_datas
    binaries += glfw_bins
    hiddenimports += glfw_hidden
except Exception:
    pass

hiddenimports += [
    "g1_assets",
    "g1_demo",
    "g1_demo.cli",
    "g1_demo.controller",
    "g1_demo.panel",
    "g1_demo.snapshot",
    "g1_demo.viewer",
    "g1_demo.unitree_locomotion",
    "g1_demo.stand_assist",
    "g1_device",
    "g1_sim",
    "g1_sim.sim",
    "g1_task",
    "g1_twin",
    "g1_twin.io",
    "g1_twin.log",
    "g1_twin.metrics",
    "g1_twin.record",
    "g1_twin.replay",
    "g1_twin.report",
    "g1_twin.report.__main__",
    "g1_twin.sysid",
    "mujoco.viewer",
    "mujoco.glfw",
    "mujoco.cgl",
    "dearpygui.dearpygui",
    "onnxruntime",
]

# Windows: keep a console so colleagues see startup errors / help text.
# Set console=False later if you want a pure GUI double-click.
block_cipher = None

a = Analysis(
    [str(ENTRY)],
    pathex=[str(REPO_ROOT / "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "tkinter",
        "matplotlib",
        "scipy",
        "IPython",
        "jupyter",
        "mujoco.sysid",
        "mujoco.studio",
        "mujoco_studio_wasm",
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="g1_demo",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="g1_demo",
)
