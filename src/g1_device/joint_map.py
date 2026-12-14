"""Порядок актуаторов 0..28 из скомпилированной модели.

Индекс — номер актуатора в MjModel, имя сустава — ``*_joint``.
Учебная карта блокнота сюда не входит.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco

NU = 29

# Справка: официальный порядок совпадает с актуаторами модели.
# Каркас читает имена из скомпилированной сцены, а не из этой таблицы.
EXPECTED_ACTUATOR_NAMES = (
    "left_hip_pitch",
    "left_hip_roll",
    "left_hip_yaw",
    "left_knee",
    "left_ankle_pitch",
    "left_ankle_roll",
    "right_hip_pitch",
    "right_hip_roll",
    "right_hip_yaw",
    "right_knee",
    "right_ankle_pitch",
    "right_ankle_roll",
    "waist_yaw",
    "waist_roll",
    "waist_pitch",
    "left_shoulder_pitch",
    "left_shoulder_roll",
    "left_shoulder_yaw",
    "left_elbow",
    "left_wrist_roll",
    "left_wrist_pitch",
    "left_wrist_yaw",
    "right_shoulder_pitch",
    "right_shoulder_roll",
    "right_shoulder_yaw",
    "right_elbow",
    "right_wrist_roll",
    "right_wrist_pitch",
    "right_wrist_yaw",
)


@dataclass(frozen=True)
class ActuatorSlot:
    index: int
    actuator_name: str
    joint_name: str
    joint_id: int
    qpos_adr: int
    qvel_adr: int


def _name(model: mujoco.MjModel, obj: int, idx: int) -> str:
    name = mujoco.mj_id2name(model, obj, idx)
    if name is None:
        raise ValueError(f"unnamed object type={obj} id={idx}")
    return name


def actuator_map(model: mujoco.MjModel) -> tuple[ActuatorSlot, ...]:
    """Карта 0..nu-1 из скомпилированной модели."""
    slots: list[ActuatorSlot] = []
    for i in range(model.nu):
        joint_id = int(model.actuator_trnid[i, 0])
        slots.append(
            ActuatorSlot(
                index=i,
                actuator_name=_name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i),
                joint_name=_name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id),
                joint_id=joint_id,
                qpos_adr=int(model.jnt_qposadr[joint_id]),
                qvel_adr=int(model.jnt_dofadr[joint_id]),
            )
        )
    return tuple(slots)


def assert_g1_29dof_map(model: mujoco.MjModel) -> tuple[ActuatorSlot, ...]:
    slots = actuator_map(model)
    if model.nu != NU or len(slots) != NU:
        raise ValueError(f"expected nu={NU}, got nu={model.nu}")
    names = tuple(s.actuator_name for s in slots)
    if names != EXPECTED_ACTUATOR_NAMES:
        raise ValueError("actuator order does not match G1 29 DOF joint map")
    for slot in slots:
        expected_joint = f"{slot.actuator_name}_joint"
        if slot.joint_name != expected_joint:
            raise ValueError(
                f"actuator {slot.index} {slot.actuator_name!r} "
                f"drives {slot.joint_name!r}, expected {expected_joint!r}"
            )
    return slots
