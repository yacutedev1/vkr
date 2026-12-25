"""Паспорт среды: версии Python, MuJoCo, GPU и git."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mujoco

from g1_assets import SCENE_XML
from g1_sim import load_scene


def _run_text(cmd: list[str], *, timeout_s: float = 15.0) -> str | None:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return None
    out = (proc.stdout or "").strip()
    if proc.returncode != 0 and not out:
        out = (proc.stderr or "").strip()
    return out or None


def collect_passport(repo_root: Path | None = None) -> dict[str, Any]:
    root = repo_root or Path.cwd()
    git_head: str | None = None
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        if proc.returncode == 0:
            git_head = proc.stdout.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        git_head = None

    model, _data = load_scene()
    gpu: dict[str, Any] = {"nvidia_smi": _run_text(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"])}

    warp_version: str | None = None
    try:
        import mujoco_warp as mjw  # type: ignore import-not-found

        warp_version = getattr(mjw, "__version__", None)
    except ImportError:
        warp_version = None

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
        "python": {
            "version": sys.version.split()[0],
            "executable": sys.executable,
        },
        "git": {"head": git_head, "repo_root": str(root.resolve())},
        "mujoco": {
            "version": mujoco.__version__,
            "scene_xml": str(SCENE_XML.resolve()),
            "nq": int(model.nq),
            "nv": int(model.nv),
            "nu": int(model.nu),
            "nbody": int(model.nbody),
            "timestep": float(model.opt.timestep),
        },
        "mujoco_warp": {"installed": warp_version is not None, "version": warp_version},
        "gpu": gpu,
    }


def write_passport(path: Path, *, repo_root: Path | None = None) -> dict[str, Any]:
    doc = collect_passport(repo_root=repo_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return doc