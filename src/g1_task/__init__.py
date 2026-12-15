"""Черновик контракта задачи: наблюдение и действие по величинам модели.

Награда MVP и выбор «стойка vs шаг» сюда не входят. Слой задачи
отделён от ``g1_device``: чтение идёт из ``MjModel``/``MjData`` и
порядка актуаторов модели ``0..28``.
"""

from .contract import (
    ACTION_DIM,
    IMU_ACC_DIM,
    IMU_GYRO_DIM,
    IMU_QUAT_DIM,
    JOINT_DIM,
    OBSERVATION_DIM,
    Action,
    Observation,
    TaskContract,
)

__all__ = [
    "ACTION_DIM",
    "IMU_ACC_DIM",
    "IMU_GYRO_DIM",
    "IMU_QUAT_DIM",
    "JOINT_DIM",
    "OBSERVATION_DIM",
    "Action",
    "Observation",
    "TaskContract",
]
