"""MJCF Unitree G1 29 DOF и meshes из unitree_mujoco.

XML и STL не изменялись. Лицензия и источник: LICENSE, SOURCE.md.
"""

from pathlib import Path

ASSETS_DIR = Path(__file__).resolve().parent
SCENE_XML = ASSETS_DIR / "scene_29dof.xml"
MODEL_XML = ASSETS_DIR / "g1_29dof.xml"
MESH_DIR = ASSETS_DIR / "meshes"

__all__ = ["ASSETS_DIR", "SCENE_XML", "MODEL_XML", "MESH_DIR"]
