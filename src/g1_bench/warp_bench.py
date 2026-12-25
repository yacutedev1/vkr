"""MuJoCo Warp: пропускная способность пакета миров на G1."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from g1_assets import SCENE_XML
from g1_bench.defaults import DEFAULT_WARP_NCONMAX, DEFAULT_WARP_NJMAX


@dataclass(frozen=True)
class WarpSweepConfig:
    nworlds: tuple[int, ...] = (1, 8, 16, 32, 64, 128)
    nstep: int = 200
    njmax: int = DEFAULT_WARP_NJMAX
    nconmax: int = DEFAULT_WARP_NCONMAX
    stop_on_error: bool = True


def _testspeed_executable() -> list[str]:
    exe = shutil.which("mjwarp-testspeed")
    if exe:
        return [exe]
    return [sys.executable, "-m", "mujoco_warp.testspeed"]


def _parse_short_output(text: str) -> dict[str, float | int]:
    out: dict[str, float | int] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, _, val = line.partition(":")
        key = key.strip()
        val = val.strip()
        try:
            if "." in val or "e" in val.lower():
                out[key] = float(val)
            else:
                out[key] = int(val)
        except ValueError:
            continue
    return out


def run_warp_point(
    scene_xml: Path,
    *,
    nworld: int,
    nstep: int,
    njmax: int,
    nconmax: int,
    timeout_s: float = 600.0,
) -> dict[str, Any]:
    cmd = [
        *_testspeed_executable(),
        str(scene_xml),
        "--nworld",
        str(nworld),
        "--nstep",
        str(nstep),
        "--njmax",
        str(njmax),
        "--nconmax",
        str(nconmax),
        "--format",
        "short",
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    metrics = _parse_short_output(proc.stdout)
    return {
        "nworld": nworld,
        "nstep": nstep,
        "exit_code": proc.returncode,
        "metrics": metrics,
        "stderr_tail": (proc.stderr or "").strip()[-2000:] if proc.returncode != 0 else "",
    }


def run_warp_sweep(cfg: WarpSweepConfig, scene_xml: Path | None = None) -> dict[str, Any]:
    scene = scene_xml or SCENE_XML
    points: list[dict[str, Any]] = []
    for nworld in cfg.nworlds:
        point = run_warp_point(
            scene,
            nworld=nworld,
            nstep=cfg.nstep,
            njmax=cfg.njmax,
            nconmax=cfg.nconmax,
        )
        points.append(point)
        if cfg.stop_on_error and point["exit_code"] != 0:
            break
    return {
        "kind": "g1_warp_throughput",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "scene_xml": str(scene.resolve()),
        "config": {
            "nworlds": list(cfg.nworlds),
            "nstep": cfg.nstep,
            "njmax": cfg.njmax,
            "nconmax": cfg.nconmax,
        },
        "points": points,
    }


def write_warp_sweep(path: Path, cfg: WarpSweepConfig) -> dict[str, Any]:
    doc = run_warp_sweep(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return doc


def parse_nworld_list(text: str) -> tuple[int, ...]:
    parts = [p.strip() for p in text.replace(";", ",").split(",") if p.strip()]
    return tuple(int(p) for p in parts)