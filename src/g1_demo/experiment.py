"""Воспроизводимый эксперимент: props + goal + seed + отчёт + plot + видео."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from g1_demo.controller import DemoController, DemoStatus, PolicyName, TaskName
from g1_demo.props import Prop, save_layout
from g1_demo.video import render_frame, write_episode_video
from g1_twin import compare_run_to_model, write_report
from g1_twin.plot import write_trajectory_goal_plot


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
    goal_x: float = 2.0
    goal_y: float = 0.0
    props_count: int = 0


@dataclass(frozen=True)
class ExperimentResult:
    out_dir: Path
    config: ExperimentConfig
    status: DemoStatus
    runlog_path: Path
    report_json: Path | None
    summary_path: Path
    summary_text: str
    plot_path: Path | None = None
    video_path: Path | None = None


def _set_seed(seed: int) -> None:
    np.random.seed(int(seed))


def run_experiment(
    *,
    out_dir: Path | str = Path("experiment_out"),
    seed: int = 0,
    steps: int = 200,
    task: TaskName = "avoid_obstacles",
    checkpoint: Path | str | None = None,
    scene: Path | str | None = None,
    goal_xy: tuple[float, float] = (2.0, 0.0),
    with_default_box: bool = True,
    record_video: bool = True,
    ctrl: DemoController | None = None,
) -> ExperimentResult:
    """Одна кнопка: props+goal+seed → эпизод → NPZ + twin + SVG plot + видео."""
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
        ctrl.set_mode("steps", steps_target=steps)

    ctrl.seed = int(seed)
    ctrl.goal_xy = (float(goal_xy[0]), float(goal_xy[1]))
    st = ctrl.load(scene)

    if with_default_box and not ctrl.props_layout.props:
        pid = ctrl.props_layout.next_id("box")
        ctrl.props_layout.add(
            Prop(
                id=pid,
                type="box",
                pos=(1.0, 0.75, 0.25),
                size=(0.2, 0.2, 0.25),
            )
        )
        ctrl.apply_props()

    ctrl.set_goal(*ctrl.goal_xy)
    ctrl.set_task(task)

    if checkpoint is not None:
        ctrl.load_checkpoint(checkpoint)
    elif ctrl.checkpoint_path and Path(ctrl.checkpoint_path).is_file():
        ctrl.load_checkpoint(ctrl.checkpoint_path)

    # Видео: отдельный короткий прогон с кадрами (до eval, на копии логики).
    video_path: Path | None = None
    if record_video and ctrl.model is not None and ctrl.data is not None:
        ctrl.restart()
        ctrl.sync_goal_marker()
        ctrl.start()
        frames = []
        renderer = None
        look = (float(ctrl.goal_xy[0]) * 0.45, 0.0, 0.7)
        for i in range(min(steps, 240)):
            if not ctrl.tick():
                break
            if i % 4 != 0:
                continue
            rgb, renderer = render_frame(
                ctrl.model,
                ctrl.data,
                width=320,
                height=240,
                lookat=look,
                renderer=renderer,
            )
            frames.append(rgb)
        if frames:
            video_path = write_episode_video(dest / "episode.gif", frames, fps=8.0)

    st = ctrl.run_eval(max_steps=steps)
    runlog_path = ctrl.save_runlog(dest / "run.npz")

    report_json: Path | None = None
    twin_summary = ""
    plot_path: Path | None = None
    if ctrl.model is not None and st.steps_done > 0:
        run = ctrl.build_runlog()
        _pred, _metrics, report = compare_run_to_model(
            ctrl.model,
            run,
            log_path=str(runlog_path),
            scene_path=str(ctrl.scene_path),
        )
        report["goal_xy"] = [float(ctrl.goal_xy[0]), float(ctrl.goal_xy[1])]
        report["task"] = st.task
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
        plot_path = write_trajectory_goal_plot(
            dest / "trajectory_vs_goal.svg",
            run,
            goal_xy=ctrl.goal_xy,
            title="Траектория vs цель (эксперимент)",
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
        goal_x=float(ctrl.goal_xy[0]),
        goal_y=float(ctrl.goal_xy[1]),
        props_count=len(ctrl.props_layout.props),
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
        f"goal=({cfg.goal_x:.3f},{cfg.goal_y:.3f})",
        f"props_count={cfg.props_count}",
        f"steps_target={cfg.steps}",
        f"control_hz={cfg.control_hz:.3f}",
        f"obs_dim={cfg.observation_dim} action_dim={cfg.action_dim}",
        f"status={st.episode_status}",
        f"steps_done={st.steps_done}",
        f"return={st.episode_return:.6f}",
        f"dist_to_goal={st.dist_to_goal:.4f}",
        f"upright={st.upright:.4f}",
        f"height={st.height:.4f}",
        f"runlog={runlog_path}",
        f"twin={twin_summary or '—'}",
        f"plot={plot_path or '—'}",
        f"video={video_path or '—'}",
    ]
    summary_text = "\n".join(summary_lines)
    summary_path = dest / "summary.txt"
    summary_path.write_text(summary_text + "\n", encoding="utf-8")

    metrics: dict[str, Any] = {
        "episode_status": st.episode_status,
        "steps_done": st.steps_done,
        "episode_return": st.episode_return,
        "dist_to_goal": st.dist_to_goal,
        "upright": st.upright,
        "height": st.height,
        "last_reward": st.last_reward,
        "goal_xy": [cfg.goal_x, cfg.goal_y],
        "props_count": cfg.props_count,
        "twin": twin_summary,
        "plot": str(plot_path) if plot_path else "",
        "video": str(video_path) if video_path else "",
    }
    (dest / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    save_layout(dest / "props_layout.json", ctrl.props_layout)

    ctrl.message = (
        f"experiment → {dest} status={st.episode_status} "
        f"return={st.episode_return:.4f} d={st.dist_to_goal:.3f}"
    )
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
        plot_path=plot_path,
        video_path=video_path,
    )
