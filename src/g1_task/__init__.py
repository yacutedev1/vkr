"""Контракт и MVP-задача: наблюдение/действие + StandBalance (награда/done).

Слой задачи отделён от ``g1_device``: чтение идёт из ``MjModel``/``MjData`` и
порядка актуаторов модели ``0..28``. ROS / Warp / RL trainer сюда не входят.
"""

from .contract import (
    ACTION_DIM,
    CONTRACT_VERSION,
    HEIGHT_SAMPLE_DIM,
    IMU_ACC_DIM,
    IMU_GYRO_DIM,
    IMU_QUAT_DIM,
    JOINT_DIM,
    OBSERVATION_DIM,
    Action,
    Observation,
    TaskContract,
)
from .avoid_obstacles import AvoidObstacles, AvoidObstaclesInfo
from .stand_balance import (
    DEFAULT_ANG_VEL_SCALE,
    DEFAULT_FALL_HEIGHT,
    DEFAULT_FALL_UPRIGHT,
    DEFAULT_HEIGHT_SCALE,
    DEFAULT_TARGET_HEIGHT,
    EpisodeStatus,
    StandBalance,
    StandBalanceInfo,
)

__all__ = [
    "ACTION_DIM",
    "CONTRACT_VERSION",
    "DEFAULT_ANG_VEL_SCALE",
    "DEFAULT_FALL_HEIGHT",
    "DEFAULT_FALL_UPRIGHT",
    "DEFAULT_HEIGHT_SCALE",
    "DEFAULT_TARGET_HEIGHT",
    "HEIGHT_SAMPLE_DIM",
    "IMU_ACC_DIM",
    "IMU_GYRO_DIM",
    "IMU_QUAT_DIM",
    "JOINT_DIM",
    "OBSERVATION_DIM",
    "Action",
    "AvoidObstacles",
    "AvoidObstaclesInfo",
    "EpisodeStatus",
    "Observation",
    "StandBalance",
    "StandBalanceInfo",
    "TaskContract",
]
