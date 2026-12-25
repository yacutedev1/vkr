# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec: standalone Sim Lab (Windows onedir).

Build:
  powershell -ExecutionPolicy Bypass -File scripts\\build_sim_lab_windows_exe.ps1

Output:
  dist\\sim_lab\\sim_lab.exe
  dist\\Launch_Sim_Lab.bat
"""

from __future__ import annotations

from pathlib import Path

from PyInstaller.building.api import COLLECT, EXE, PYZ
from PyInstaller.building.build_main import Analysis
from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_dynamic_libs

SPEC_DIR = Path(SPECPATH).resolve()  # noqa: F821
REPO_ROOT = SPEC_DIR.parent
ENTRY = SPEC_DIR / "sim_lab_entry.py"

datas: list = []
binaries: list = []
hiddenimports: list = []

datas += collect_data_files("ant_assets")
datas += collect_data_files("loco_assets")
datas += collect_data_files("g1_assets")
datas += collect_data_files("g1_demo")
datas.append((str(REPO_ROOT / "docs" / "jobs"), "docs/jobs"))

try:
    ort_datas, ort_bins, ort_hidden = collect_all("onnxruntime")
    datas += ort_datas
    binaries += ort_bins
    hiddenimports += ort_hidden
except Exception:
    pass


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

try:
    torch_datas, torch_bins, torch_hidden = collect_all("torch")
    datas += torch_datas
    binaries += torch_bins
    hiddenimports += torch_hidden
except Exception:
    pass

try:
    glfw_datas, glfw_bins, glfw_hidden = collect_all("glfw")
    datas += glfw_datas
    binaries += glfw_bins
    hiddenimports += glfw_hidden
except Exception:
    pass

try:
    dpg_datas, dpg_bins, dpg_hidden = collect_all("dearpygui")
    datas += dpg_datas
    binaries += dpg_bins
    hiddenimports += dpg_hidden
except Exception:
    pass

hiddenimports += [
    "ant_assets",
    "ant_assets.runtime",
    "ant_env",
    "ant_env.env",
    "ant_env.vector",
    "ant_train",
    "ant_train.train",
    "ant_train.ppo",
    "ant_train.viewer",
    "ant_train.logger",
    "ant_train.plot_returns",
    "ant_twin",
    "ant_twin.report",
    "loco_assets",
    "loco_env",
    "loco_env.env",
    "loco_env.specs",
    "loco_env.vector",
    "loco_train",
    "loco_train.train",
    "loco_train.viewer",
    "g1_assets",
    "g1_demo",
    "g1_demo.controller",
    "g1_demo.camera",
    "g1_demo.unitree_locomotion",
    "g1_demo.stand_assist",
    "g1_env",
    "g1_env.vector",
    "g1_sim",
    "g1_task",
    "g1_train",
    "g1_train.ppo_g1",
    "g1_train.viewer_g1",
    "g1_twin",
    "g1_orchestrate",
    "sim_runtime",
    "sim_runtime.cli",
    "sim_runtime.ui",
    "sim_runtime.lab",
    "sim_runtime.g1_session",
    "sim_runtime.models",
    "sim_runtime.settings",
    "sim_runtime.policy_loader",
    "sim_runtime.report",
    "sim_runtime.catalog",
    "sim_runtime.eval_suite",
    "sim_runtime.iterations",
    "mujoco.viewer",
    "mujoco.glfw",
    "dearpygui.dearpygui",
    "numpy",
    "torch",
    "onnxruntime",
]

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
    name="sim_lab",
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
    name="sim_lab",
)
