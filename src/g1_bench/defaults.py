"""Значения по умолчанию для бенчмарков G1 29 DOF."""

from __future__ import annotations

# CPU MuJoCo на сцене scene_29dof держит nefc до ~127 при случайном ctrl;
# дефолтные буферы MJWarp для этой сцены дают overflow NEFC.
DEFAULT_WARP_NJMAX = 4096
DEFAULT_WARP_NCONMAX = 512