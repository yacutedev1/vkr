"""Воспроизводимый эксперимент: сцена + seed + checkpoint → метрики + отчёт."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from g1_demo.controller import DemoController, DemoStatus, PolicyName, TaskName
from g1_twin import compare_run_to_model, write_report


@dataclass(frozen=True)
class ExperimentConfig:
    """Один защищаемый прогон: всё нужное для повтора."""

    scene: str
    seed: int
    task: TaskName
    policy: PolicyName
    checkpoint: str
    steps: int
    control_hz: float
    observation_dim: int
    action_dim: int


@dataclass(frozen=True)
class ExperimentResult:
    out_dir: Path
    config: ExperimentConfig
    status: DemoStatus
    runlog_path: Path
    report_json: Path | None
    summary_path: Path
    summary_text: str


def _set_seed(seed: int) -> None:
    np.random.seed(int(seed))


def run_experiment(
    *,
    out_dir: Path | str = Path("experiment_out"),
    seed: int = 0,
    steps: int = 200,
    task: TaskName = "stand_balance",
    checkpoint: Path | str | None = None,
    scene: Path | str | None = None,
    ctrl: DemoController | None = None,
) -> ExperimentResult:
    """Один CLI/кнопка: загрузка → эпизод → NPZ + twin-отчёт + summary.

    Не требует GUI. Пишет артефакты в ``out_dir``.
    """
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    _set_seed(seed)

    if ctrl is None:
        ctrl = DemoController(
            log_path=dest / "run.npz",
            policy="zeros",
            mode="steps",
            task=task,
            steps_target=steps,
        )
    else:
        ctrl.log_path = dest / "run.npz"
        ctrl.set_task(task)
        ctrl.set_mode("steps", steps_target=steps)

    ctrl.seed = int(seed)
    st = ctrl.load(scene)
    if checkpoint is not None:
        ctrl.load_checkpoint(checkpoint)
    elif ctrl.checkpoint_path and ctrl.checkpoint_path.is_file():
        ctrl.load_checkpoint(ctrl.checkpoint_path)

    st = ctrl.run_eval(max_steps=steps)
    runlog_path = ctrl.save_runlog(dest / "run.npz")

    report_json: Path | None = None
    twin_summary = ""
    if ctrl.model is not None and st.steps_done > 0:
        run = ctrl.build_runlog()
        _pred, _metrics, report = compare_run_to_model(
            ctrl.model,
            run,
            log_path=str(runlog_path),
            scene_path=str(ctrl.scene_path),
        )
        report_json = write_report(
            report,
            dest / "twin_report.json",
            text_out=dest / "twin_report.txt",
            markdown_out=dest / "twin_report.md",
        )
        twin_summary = (
            f"twin close={report['trajectories_close']} "
            f"qpos_rmse={report['metrics']['qpos_rmse']:.4e}"
        )

    hz = float(1.0 / ctrl.model.opt.timestep) if ctrl.model is not None else 0.0
    obs_dim = int(ctrl.contract.observation_dim) if ctrl.contract is not None else 0
    act_dim = int(ctrl.contract.action_dim) if ctrl.contract is not None else 0
    cfg = ExperimentConfig(
        scene=str(ctrl.scene_path),
        seed=int(seed),
        task=st.task,
        policy=st.policy,
        checkpoint=st.checkpoint_path or "",
        steps=int(steps),
        control_hz=hz,
        observation_dim=obs_dim,
        action_dim=act_dim,
    )
    (dest / "config.json").write_text(
        json.dumps(asdict(cfg), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    summary_lines = [
        "g1_demo experiment",
        f"generated_at={datetime.now(timezone.utc).isoformat()}",
        f"scene={cfg.scene}",
        f"seed={cfg.seed}",
        f"task={cfg.task}",
        f"policy={cfg.policy}",
        f"checkpoint={cfg.checkpoint or '—'}",
        f"steps_target={cfg.steps}",
        f"control_hz={cfg.control_hz:.3f}",
        f"obs_dim={cfg.observation_dim} action_dim={cfg.action_dim}",
        f"status={st.episode_status}",
        f"steps_done={st.steps_done}",
        f"return={st.episode_return:.6f}",
        f"upright={st.upright:.4f}",
        f"height={st.height:.4f}",
        f"runlog={runlog_path}",
        f"twin={twin_summary or '—'}",
    ]
    summary_text = "\n".join(summary_lines)
    summary_path = dest / "summary.txt"
    summary_path.write_text(summary_text + "\n", encoding="utf-8")

    metrics: dict[str, Any] = {
        "episode_status": st.episode_status,
        "steps_done": st.steps_done,
        "episode_return": st.episode_return,
        "upright": st.upright,
        "height": st.height,
        "last_reward": st.last_reward,
        "twin": twin_summary,
    }
    (dest / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    # Layout препятствий рядом с экспериментом (даже если пустой).
    from g1_demo.props import save_layout

    save_layout(dest / "props_layout.json", ctrl.props_layout)

    ctrl.message = f"experiment → {dest} status={st.episode_status} return={st.episode_return:.4f}"
    ctrl.last_experiment_summary = summary_text
    ctrl.last_experiment_dir = str(dest)
    return ExperimentResult(
        out_dir=dest,
        config=cfg,
        status=ctrl.status(),
        runlog_path=runlog_path,
        report_json=report_json,
        summary_path=summary_path,
        summary_text=summary_text,
    )
