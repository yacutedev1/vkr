"""MJCF Ant (locomotion benchmark), совместим с Gymnasium Ant."""

from pathlib import Path

ANT_XML = Path(__file__).resolve().parent / "ant.xml"
SOURCE_URL = (
    "https://github.com/Farama-Foundation/Gymnasium/"
    "blob/main/gymnasium/envs/mujoco/assets/ant.xml"
)