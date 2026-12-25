"""Идентификация малого набора масштабов: демпфирование, трение, усиление приводов."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from g1_twin.metrics import compute_discrepancy
from g1_twin.replay import replay_run

from .log import RunLog


@dataclass(frozen=True)
class SysIdRequest:
    """Запрос на идентификацию по журналу прогона."""

    run: RunLog
    parameter_names: tuple[str, ...] = ("damping_scale", "friction_scale", "actuator_gain_scale")
    notes: str = ""


@dataclass(frozen=True)
class SysIdResult:
    """Подобранные масштабы и ошибка replay до/после."""

    status: str
    updated_parameters: dict[str, float]
    message: str
    nominal_joint_qpos_rmse: float = 0.0
    identified_joint_qpos_rmse: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "updated_parameters": dict(self.updated_parameters),
            "message": self.message,
            "nominal_joint_qpos_rmse": self.nominal_joint_qpos_rmse,
            "identified_joint_qpos_rmse": self.identified_joint_qpos_rmse,
        }


@dataclass(frozen=True)
class IdentifiedParameters:
    damping_scale: float
    friction_scale: float
    actuator_gain_scale: float


def apply_identified_parameters(model: mujoco.MjModel, params: IdentifiedParameters) -> None:
    """Применить масштабы к уже загруженной модели (относительно её текущих значений)."""
    model.dof_damping[:] = np.asarray(model.dof_damping, dtype=float) * params.damping_scale
    if model.geom_friction.size:
        model.geom_friction[:, 0] = np.asarray(model.geom_friction[:, 0], dtype=float) * params.friction_scale
    if model.actuator_gainprm.size:
        model.actuator_gainprm[:, 0] = np.asarray(model.actuator_gainprm[:, 0], dtype=float) * params.actuator_gain_scale


def model_with_identified_parameters(params: IdentifiedParameters) -> mujoco.MjModel:
    from g1_sim.sim import load_scene

    model, _ = load_scene()
    apply_identified_parameters(model, params)
    return model


def _replay_rmse(run: RunLog, model: mujoco.MjModel) -> float:
    predicted = replay_run(model, run)
    return compute_discrepancy(run, predicted).joint_qpos_rmse


def _grid_identify_three_scales(request: SysIdRequest) -> SysIdResult:
    from g1_sim.sim import load_scene

    nominal_model, _ = load_scene()
    nominal_rmse = _replay_rmse(request.run, nominal_model)

    grid = (0.85, 1.0, 1.15)
    best = IdentifiedParameters(1.0, 1.0, 1.0)
    best_rmse = nominal_rmse

    for d in grid:
        for f in grid:
            for g in grid:
                params = IdentifiedParameters(d, f, g)
                model = model_with_identified_parameters(params)
                rmse = _replay_rmse(request.run, model)
                if rmse < best_rmse:
                    best_rmse = rmse
                    best = params

    return SysIdResult(
        status="ok",
        updated_parameters={
            "damping_scale": best.damping_scale,
            "friction_scale": best.friction_scale,
            "actuator_gain_scale": best.actuator_gain_scale,
        },
        message="grid search over 3x3x3 scales on dof_damping, geom_friction slide, actuator_gainprm",
        nominal_joint_qpos_rmse=float(nominal_rmse),
        identified_joint_qpos_rmse=float(best_rmse),
    )


def identify_parameters(
    request: SysIdRequest,
    model: mujoco.MjModel | None = None,
) -> SysIdResult:
    """Подбор параметров: 3-масштабный grid (default) или только ``dof_damping_scale``."""
    names = {n.strip() for n in request.parameter_names if n.strip()}
    damping_only = names == {"dof_damping_scale"} or names == {"dof_damping"}
    if damping_only:
        if model is None:
            from g1_sim.sim import load_scene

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
            identified_joint_qpos_rmse=float(fit.joint_qpos_rmse),
        )

    if names and not names.issubset({"damping_scale", "friction_scale", "actuator_gain_scale"}):
        return SysIdResult(
            status="not_implemented",
            updated_parameters={},
            message="unsupported parameter_names; use damping/friction/gain scales or dof_damping_scale",
        )

    return _grid_identify_three_scales(request)