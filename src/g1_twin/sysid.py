"""Заглушка API идентификации параметров (полный sysid — позже).

Без ROS и без полного цикла ``mujoco.sysid``. Контракт оставлен, чтобы
слой двойника мог позже подключить идентификацию масс / трения / приводов.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .log import RunLog


@dataclass(frozen=True)
class SysIdRequest:
    """Запрос на идентификацию по журналу прогона."""

    run: RunLog
    parameter_names: tuple[str, ...] = ()
    notes: str = ""


@dataclass(frozen=True)
class SysIdResult:
    """Результат-заглушка: параметров нет, статус not_implemented."""

    status: str
    updated_parameters: dict[str, float]
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "updated_parameters": dict(self.updated_parameters),
            "message": self.message,
        }


def identify_parameters(request: SysIdRequest) -> SysIdResult:
    """Stub: полный цикл sysid в этом этапе не реализован."""
    _ = request
    return SysIdResult(
        status="not_implemented",
        updated_parameters={},
        message=(
            "g1_twin.sysid.identify_parameters is a stub; "
            "full mujoco.sysid cycle is out of scope for stage 4"
        ),
    )
