"""Каталог роботов Sim Lab — единый контракт для UI, train и политик."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

# ant + простые loco + g1
RobotId = str
PrimaryMetric = Literal["x_distance", "survival", "return"]
PolicyFormat = Literal[".pt", ".npz", ".onnx", ".py"]

LOCO_ROBOT_IDS: tuple[str, ...] = ("hopper", "walker2d", "half_cheetah")
SIMPLE_LOCO_IDS: tuple[str, ...] = ("ant",) + LOCO_ROBOT_IDS


@dataclass(frozen=True)
class RobotSpec:
    id: str
    title: str
    observation_dim: int
    action_dim: int
    contract_version: str
    policy_formats: tuple[PolicyFormat, ...]
    supports_ppo_resume: bool
    primary_metric: PrimaryMetric
    primary_metric_label: str
    default_timesteps: int
    default_n_envs: int
    default_n_steps: int
    default_lr: float
    default_out_dir: str
    action_clip: float = 1.0
    checkpoint_stem: str = "policy"
    family: str = "loco"  # loco | g1

    def display(self) -> str:
        return f"{self.id} — {self.title}"


def _ant_spec() -> RobotSpec:
    from ant_env import ACTION_DIM, CONTRACT_VERSION, OBSERVATION_DIM

    return RobotSpec(
        id="ant",
        title="MuJoCo Ant (муравей)",
        observation_dim=OBSERVATION_DIM,
        action_dim=ACTION_DIM,
        contract_version=CONTRACT_VERSION,
        policy_formats=(".pt", ".py"),
        supports_ppo_resume=True,
        primary_metric="x_distance",
        primary_metric_label="дистанция X (м)",
        default_timesteps=250_000,
        default_n_envs=4,
        default_n_steps=256,
        default_lr=3e-4,
        default_out_dir="sim_lab_ant",
        action_clip=1.0,
        checkpoint_stem="ant_ppo",
        family="loco",
    )


def _loco_spec(robot_id: str) -> RobotSpec:
    from loco_env import get_loco_spec

    s = get_loco_spec(robot_id)
    return RobotSpec(
        id=s.id,
        title=s.title,
        observation_dim=s.observation_dim,
        action_dim=s.action_dim,
        contract_version=s.contract_version,
        policy_formats=(".pt", ".py"),
        supports_ppo_resume=True,
        primary_metric="x_distance",
        primary_metric_label="дистанция X (м)",
        default_timesteps=s.default_timesteps,
        default_n_envs=s.default_n_envs,
        default_n_steps=256,
        default_lr=3e-4,
        default_out_dir=f"sim_lab_{s.id}",
        action_clip=1.0,
        checkpoint_stem=f"{s.id}_ppo",
        family="loco",
    )


def _g1_spec() -> RobotSpec:
    from g1_task import ACTION_DIM, CONTRACT_VERSION, OBSERVATION_DIM

    return RobotSpec(
        id="g1",
        title="Unitree G1 29 DOF",
        observation_dim=OBSERVATION_DIM,
        action_dim=ACTION_DIM,
        contract_version=CONTRACT_VERSION,
        policy_formats=(".pt", ".npz", ".onnx", ".py"),
        supports_ppo_resume=True,
        primary_metric="survival",
        primary_metric_label="survival / upright",
        default_timesteps=50_000,
        default_n_envs=4,
        default_n_steps=128,
        default_lr=3e-4,
        default_out_dir="sim_lab_g1",
        action_clip=10.0,
        checkpoint_stem="g1_ppo",
        family="g1",
    )


_REGISTRY: dict[str, Callable[[], RobotSpec]] = {
    "ant": _ant_spec,
    "hopper": lambda: _loco_spec("hopper"),
    "walker2d": lambda: _loco_spec("walker2d"),
    "half_cheetah": lambda: _loco_spec("half_cheetah"),
    "g1": _g1_spec,
}


def list_robot_ids() -> list[str]:
    # Простые модели первыми, G1 в конце.
    return ["ant", "hopper", "walker2d", "half_cheetah", "g1"]


def is_loco_family(robot_id: str) -> bool:
    rid = robot_id.strip().lower()
    if rid == "g1":
        return False
    return rid in SIMPLE_LOCO_IDS or rid in LOCO_ROBOT_IDS


def is_simple_loco(robot_id: str) -> bool:
    """Hopper / Walker / Cheetah (не Ant, не G1)."""
    return robot_id.strip().lower() in LOCO_ROBOT_IDS


def list_robots() -> list[RobotSpec]:
    return [get_robot(rid) for rid in list_robot_ids()]


def get_robot(robot_id: str) -> RobotSpec:
    rid = robot_id.strip().lower()
    factory = _REGISTRY.get(rid)
    if factory is None:
        raise ValueError(f"unknown robot {robot_id!r}; expected {'|'.join(list_robot_ids())}")
    return factory()


def robot_combo_items() -> list[str]:
    return [get_robot(rid).display() for rid in list_robot_ids()]


def robot_id_from_label(label: str) -> str:
    raw = (label or "").strip()
    low = raw.lower()
    known = set(list_robot_ids())
    if low in known:
        return low
    for rid in list_robot_ids():
        spec = get_robot(rid)
        if raw == spec.display() or low.startswith(f"{rid} ") or low.startswith(f"{rid}—") or low.startswith(f"{rid} -"):
            return rid
    if "cheetah" in low or "гепард" in low:
        return "half_cheetah"
    if "walker" in low or "ходьба" in low:
        return "walker2d"
    if "hopper" in low or "прыж" in low:
        return "hopper"
    if low.startswith("g1") or "гуманоид" in low or "unitree" in low:
        return "g1"
    if low.startswith("ant") or "муравей" in low:
        return "ant"
    return "ant"
