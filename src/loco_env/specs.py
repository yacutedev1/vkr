"""Спеки простых локомоционных роботов (Gym-style)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LocoSpec:
    id: str
    title: str
    action_dim: int
    observation_dim: int
    contract_version: str
    reward_version: str
    frame_skip: int
    max_episode_steps: int
    # Сколько первых qpos исключить из obs (обычно x).
    exclude_qpos: int
    healthy_z: tuple[float, float] | None
    healthy_angle: tuple[float, float] | None  # угол rooty (rad)
    forward_reward_weight: float
    ctrl_cost_weight: float
    healthy_reward: float
    terminate_when_unhealthy: bool
    reset_noise_scale: float
    # Индекс высоты и угла в qpos.
    z_index: int
    angle_index: int
    default_timesteps: int
    default_n_envs: int


SPECS: dict[str, LocoSpec] = {
    "hopper": LocoSpec(
        id="hopper",
        title="MuJoCo Hopper (прыжки)",
        action_dim=3,
        observation_dim=11,
        contract_version="loco_hopper_v1",
        reward_version="loco_hopper_v1",
        frame_skip=4,
        max_episode_steps=1000,
        exclude_qpos=1,
        healthy_z=(0.7, 2.0),
        healthy_angle=(-0.2, 0.2),
        forward_reward_weight=1.0,
        ctrl_cost_weight=1e-3,
        healthy_reward=1.0,
        terminate_when_unhealthy=True,
        reset_noise_scale=5e-3,
        z_index=1,
        angle_index=2,
        default_timesteps=200_000,
        default_n_envs=4,
    ),
    "walker2d": LocoSpec(
        id="walker2d",
        title="MuJoCo Walker2d (ходьба)",
        action_dim=6,
        observation_dim=17,
        contract_version="loco_walker2d_v1",
        reward_version="loco_walker2d_v1",
        frame_skip=4,
        max_episode_steps=1000,
        exclude_qpos=1,
        healthy_z=(0.8, 2.0),
        healthy_angle=(-1.0, 1.0),
        forward_reward_weight=1.0,
        ctrl_cost_weight=1e-3,
        healthy_reward=1.0,
        terminate_when_unhealthy=True,
        reset_noise_scale=5e-3,
        z_index=1,
        angle_index=2,
        default_timesteps=250_000,
        default_n_envs=4,
    ),
    "half_cheetah": LocoSpec(
        id="half_cheetah",
        title="MuJoCo HalfCheetah (бег)",
        action_dim=6,
        observation_dim=17,
        contract_version="loco_cheetah_v1",
        reward_version="loco_cheetah_v1",
        frame_skip=5,
        max_episode_steps=1000,
        exclude_qpos=1,
        healthy_z=None,
        healthy_angle=None,
        forward_reward_weight=1.0,
        ctrl_cost_weight=0.1,
        healthy_reward=0.0,
        terminate_when_unhealthy=False,
        reset_noise_scale=0.1,
        z_index=1,
        angle_index=2,
        default_timesteps=250_000,
        default_n_envs=4,
    ),
}


def get_loco_spec(robot_id: str) -> LocoSpec:
    rid = robot_id.strip().lower()
    if rid not in SPECS:
        raise ValueError(f"unknown loco robot {robot_id!r}; expected {sorted(SPECS)}")
    return SPECS[rid]


def list_loco_ids() -> list[str]:
    return list(SPECS.keys())
