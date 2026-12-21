"""Заглушка API идентификации параметров (полный sysid — позже).

Без ROS и без полного цикла ``mujoco.sysid``. Контракт оставлен, чтобы
слой двойника мог позже подключить идентификацию масс / трения / приводов.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import mujoco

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


def identify_parameters(
    request: SysIdRequest,
    model: Any | None = None,
) -> SysIdResult:
    """MVP: подгонка ``dof_damping`` scale; полный mujoco.sysid — вне scope."""
    names = {n.strip() for n in request.parameter_names if n.strip()}
    if "dof_damping_scale" in names or names == {"dof_damping"}:
        if model is None:
            from g1_sim import load_scene

            model, _ = load_scene()
        from .sysid_fit import fit_dof_damping_scale

        fit = fit_dof_damping_scale(model, request.run)
        return SysIdResult(
            status="ok",
            updated_parameters={"dof_damping_scale": fit.best_scale},
            message=(
                f"grid search dof_damping scale={fit.best_scale:.4f} "
                f"joint_qpos_rmse={fit.joint_qpos_rmse:.6e}"
            ),
        )
    return SysIdResult(
        status="not_implemented",
        updated_parameters={},
        message=(
            "stub: supported parameter_names: dof_damping_scale; "
            "full mujoco.sysid not implemented."
        ),
    )
