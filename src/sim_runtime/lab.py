"""Адаптеры Sim Lab: обучение, просмотр, twin, бенч, пресет «Защита»."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from sim_runtime.catalog import get_robot, is_simple_loco

RobotId = str
G1Task = Literal["stand_balance", "avoid_obstacles"]

APP_NAME = "Sim Lab"
APP_VERSION = "0.5.0"
RELEASES_URL = "https://github.com/yacutedev1/vkr/releases/tag/windows-standalone-latest"
SIM_LAB_RELEASE_URL = "https://github.com/yacutedev1/vkr/releases/tag/sim-lab-latest"


def resolve_bundled_path(relative: str | Path) -> Path:
    """Файл из репозитория или из PyInstaller ``_MEIPASS``."""
    rel = Path(relative)
    candidates: list[Path] = []
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            candidates.append(Path(meipass))
        exe_dir = Path(sys.executable).resolve().parent
        candidates.extend([exe_dir, exe_dir.parent])
    candidates.append(Path.cwd())
    for base in candidates:
        hit = base / rel
        if hit.is_file() or hit.is_dir():
            return hit
    return Path.cwd() / rel


def default_job_manifest_path() -> Path:
    return resolve_bundled_path("docs/jobs/roadmap_smoke.json")


@dataclass
class TrainRequest:
    robot: RobotId
    timesteps: int
    n_envs: int
    n_steps: int
    lr: float
    seed: int
    out_dir: Path
    view_every: int = 0
    view_live: bool = False
    g1_task: G1Task = "stand_balance"
    resume_from: Path | None = None


@dataclass
class ProgressInfo:
    update: int = 0
    timesteps: int = 0
    total_timesteps: int = 0
    episodes: int = 0
    mean_ep_return: float = 0.0
    best_return: float = float("-inf")
    eta_seconds: float | None = None
    started_at: float = field(default_factory=time.time)


def product_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "app": APP_NAME,
        "version": APP_VERSION,
        "releases": RELEASES_URL,
        "python": sys.version.split()[0],
        "platform": sys.platform,
        "frozen": bool(getattr(sys, "frozen", False)),
    }
    try:
        import mujoco

        info["mujoco"] = getattr(mujoco, "__version__", "?")
    except Exception:
        info["mujoco"] = None
    try:
        import torch

        info["torch"] = torch.__version__
    except Exception:
        info["torch"] = None
    try:
        import onnxruntime as ort

        info["onnxruntime"] = ort.__version__
    except Exception:
        info["onnxruntime"] = None
    try:
        import dearpygui

        info["dearpygui"] = getattr(dearpygui, "__version__", "?")
    except Exception:
        info["dearpygui"] = None
    return info


def onnx_available() -> tuple[bool, str]:
    try:
        import onnxruntime as ort  # noqa: F401

        return True, f"onnxruntime {ort.__version__}"
    except Exception as exc:  # noqa: BLE001
        return False, f"onnxruntime недоступен: {exc}"


def default_out_dir(robot: RobotId) -> Path:
    return Path(get_robot(robot).default_out_dir)


def checkpoint_name(robot: RobotId) -> str:
    return f"{get_robot(robot).checkpoint_stem}.pt"


def checkpoint_path(robot: RobotId, out_dir: Path) -> Path:
    return Path(out_dir) / checkpoint_name(robot)


def resolve_watch_checkpoint(robot: RobotId, out_dir: Path) -> Path | None:
    """Найти чекпоинт для просмотра: best → legacy → last."""
    root = Path(out_dir)
    for name in ("best.pt", checkpoint_name(robot), "last.pt"):
        path = root / name
        if path.is_file():
            return path
    return None


def train_robot(
    req: TrainRequest,
    *,
    on_update: Callable[[dict[str, Any]], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> Path:
    out = Path(req.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ckpt = checkpoint_path(req.robot, out)
    modes: set[str] = set()
    view_every = int(req.view_every)
    # «Обучить + live viewer»: даже если в поле 0 — открывать viewer после каждого update.
    if req.view_live:
        modes.add("live")
        if view_every <= 0:
            view_every = 1
    resume = Path(req.resume_from) if req.resume_from else None
    if resume is not None:
        from sim_runtime.models import assert_resume_compatible

        assert_resume_compatible(resume, req.robot)

    if req.robot == "ant":
        from ant_train.train import PPOConfig, train_ppo

        n_envs = max(1, int(req.n_envs))
        cfg = PPOConfig(
            total_timesteps=max(256, int(req.timesteps)),
            n_envs=n_envs,
            n_steps=max(32, int(req.n_steps)),
            lr=max(1e-6, float(req.lr)),
            seed=int(req.seed),
            log_dir=out,
            checkpoint=ckpt,
            resume_from=resume,
        )
        return train_ppo(
            cfg,
            view_modes=modes,
            view_every=view_every if modes else 0,
            on_update=on_update,
            should_stop=should_stop,
        )

    if is_simple_loco(req.robot):
        from loco_train import LocoPPOConfig, train_loco_ppo

        n_envs = max(1, int(req.n_envs))
        return train_loco_ppo(
            LocoPPOConfig(
                robot=req.robot,
                total_timesteps=max(256, int(req.timesteps)),
                n_envs=n_envs,
                n_steps=max(32, int(req.n_steps)),
                lr=max(1e-6, float(req.lr)),
                seed=int(req.seed),
                log_dir=out,
                checkpoint=ckpt,
                resume_from=resume,
            ),
            view_modes=modes,
            view_every=view_every if modes else 0,
            on_update=on_update,
            should_stop=should_stop,
        )

    if req.robot != "g1":
        raise ValueError(f"неизвестный робот для обучения: {req.robot}")

    from g1_train.ppo_g1 import G1PPOConfig, train_g1_ppo

    n_envs = max(1, int(req.n_envs))
    return train_g1_ppo(
        G1PPOConfig(
            total_timesteps=max(256, int(req.timesteps)),
            n_envs=n_envs,
            n_steps=max(32, int(req.n_steps)),
            lr=max(1e-6, float(req.lr)),
            seed=int(req.seed),
            task=req.g1_task,
            log_dir=out,
            checkpoint=ckpt,
            resume_from=resume,
        ),
        view_modes=modes,
        view_every=view_every if modes else 0,
        on_update=on_update,
        should_stop=should_stop,
    )


def watch_robot(
    robot: RobotId,
    checkpoint: Path | str,
    *,
    g1_task: G1Task = "stand_balance",
    steps: int = 2000,
    sim_speed: float = 1.0,
) -> None:
    path = Path(checkpoint)
    if not path.is_file():
        raise FileNotFoundError(f"чекпоинт не найден: {path}")
    speed = max(0.1, float(sim_speed))
    suf = path.suffix.lower()

    if is_simple_loco(robot) and suf == ".pt":
        from loco_train import watch_loco_checkpoint

        watch_loco_checkpoint(str(path), robot, steps=steps, sim_speed=speed)
        return

    if is_simple_loco(robot) and suf == ".py":
        _watch_loco_policy_fn(path, robot, steps=steps, sim_speed=speed)
        return

    # .py / .npz / .onnx — через единый policy_loader + простой viewer.
    if suf in (".py", ".npz", ".onnx") or (suf == ".pt" and robot == "ant"):
        if robot == "ant" and suf == ".pt":
            from ant_env import ACTION_DIM, OBSERVATION_DIM
            from ant_train.viewer import watch_checkpoint

            watch_checkpoint(
                str(path),
                obs_dim=OBSERVATION_DIM,
                act_dim=ACTION_DIM,
                steps=steps,
                sim_speed=speed,
            )
            return
        if robot == "ant":
            _watch_ant_policy_fn(path, steps=steps, sim_speed=speed)
            return

    if robot == "g1" and suf == ".pt":
        import torch

        from ant_train.ppo import ActorCritic
        from g1_task import ACTION_DIM, OBSERVATION_DIM
        from g1_train.viewer_g1 import rollout_g1_ppo_viewer

        data = torch.load(path, map_location="cpu", weights_only=False)
        hidden = int(data.get("hidden", 256))
        action_scale = float(data.get("action_scale", 10.0))
        task = str(data.get("task") or g1_task)
        policy = ActorCritic(OBSERVATION_DIM, ACTION_DIM, hidden=hidden)
        policy.load_state_dict(data["policy"])
        rollout_g1_ppo_viewer(
            policy,
            task=task,
            action_scale=action_scale,
            steps=steps,
            realtime=True,
            sim_speed=speed,
        )
        return

    if robot == "g1":
        raise ValueError(
            f"формат {suf} для G1 смотрите во вкладке «G1 демо» "
            "(stand/ONNX). PPO-viewer принимает .pt."
        )
    raise ValueError(f"не удалось открыть viewer для {robot}: {path}")


def _watch_ant_policy_fn(path: Path, *, steps: int, sim_speed: float) -> None:
    """Viewer для Ant .py / иных политик через load_policy."""
    import time as _time

    import mujoco.viewer

    from ant_env import AntWalkEnv
    from sim_runtime.policy_loader import load_policy

    policy = load_policy(path, robot="ant")
    env = AntWalkEnv(max_episode_steps=steps)
    obs = env.reset(seed=0)
    speed = max(0.1, float(sim_speed))
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        for _ in range(steps):
            if not viewer.is_running():
                break
            act = policy(obs)
            out = env.step(act)
            obs = out.obs
            viewer.sync()
            _time.sleep(float(env.control_dt) / speed)
            if out.terminated or out.truncated:
                obs = env.reset()


def _watch_loco_policy_fn(path: Path, robot: str, *, steps: int, sim_speed: float) -> None:
    import time as _time

    import mujoco.viewer

    from loco_env import LocoWalkEnv
    from sim_runtime.policy_loader import load_policy

    policy = load_policy(path, robot=robot)
    env = LocoWalkEnv(robot, max_episode_steps=steps)
    obs = env.reset(seed=0)
    speed = max(0.1, float(sim_speed))
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        for _ in range(steps):
            if not viewer.is_running():
                break
            act = policy(obs)
            out = env.step(act)
            obs = out.obs
            viewer.sync()
            _time.sleep(float(env.control_dt) / speed)
            if out.terminated or out.truncated:
                obs = env.reset()


def run_twin(
    robot: RobotId,
    log_path: Path | str,
    *,
    out_json: Path | str | None = None,
) -> dict[str, Any]:
    log = Path(log_path)
    if not log.is_file():
        raise FileNotFoundError(f"RunLog не найден: {log}")
    if robot == "ant":
        from ant_twin import compare_ant_log

        return compare_ant_log(log, out_json=out_json)
    from g1_sim import load_scene
    from g1_twin import compare_run_to_model, load_run, write_report

    model, _ = load_scene()
    recorded = load_run(log)
    _pred, _metrics, rep = compare_run_to_model(model, recorded, log_path=str(log))
    out = Path(out_json) if out_json else log.with_suffix(".twin.json")
    write_report(rep, out)
    data = dict(rep) if isinstance(rep, dict) else {"report": str(out)}
    data["out"] = str(out)
    return data


def build_reports(out: Path | str = "reports") -> Path:
    from sim_runtime.report import build_index_html

    return build_index_html(out=Path(out))


def run_bench_quick(robot: RobotId, *, steps: int = 80) -> str:
    if robot == "ant" or is_simple_loco(robot):
        import numpy as np

        if robot == "ant":
            from ant_env import AntWalkEnv

            env = AntWalkEnv()
        else:
            from loco_env import LocoWalkEnv

            env = LocoWalkEnv(robot)
        t0 = time.perf_counter()
        env.reset()
        for _ in range(steps):
            out = env.step(np.zeros(env.action_dim))
            if out.terminated or out.truncated:
                env.reset()
        wall = time.perf_counter() - t0
        return f"{robot} sync steps={steps} steps/s={steps / wall:.1f}"

    from g1_env import ScenarioConfig, run_benchmark

    sc = ScenarioConfig(task="stand_balance", seed=0)
    res = run_benchmark(total_steps=steps, n_envs_list=(1, 2), scenario=sc)
    lines = [f"g1 {r.mode} n={r.n_envs} {r.steps_per_second:.0f} steps/s" for r in res]
    return "\n".join(lines)


def run_job_manifest(manifest: Path | str) -> str:
    from g1_orchestrate import load_manifest, run_job

    path = Path(manifest)
    if not path.is_file():
        path = resolve_bundled_path(manifest)
    result = run_job(load_manifest(path))
    return f"job {result.mode} wall={result.wall_seconds:.2f}s -> {result.out_dir}"


def open_path_os(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(path)
    if sys.platform == "win32":
        subprocess.Popen(  # noqa: S603
            ["cmd", "/c", "start", "", str(path.resolve())],
            shell=False,
        )
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path.resolve())])  # noqa: S603
    else:
        subprocess.Popen(["xdg-open", str(path.resolve())])  # noqa: S603


def open_folder_os(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":
        subprocess.Popen(["explorer", str(path.resolve())])  # noqa: S603
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path.resolve())])  # noqa: S603
    else:
        subprocess.Popen(["xdg-open", str(path.resolve())])  # noqa: S603


def read_return_series(out_dir: Path, limit: int = 200) -> list[float]:
    """Средний return из train_log.csv для мини-графика."""
    series = read_metric_series(out_dir, keys=("mean_ep_return", "mean_return", "return", "ep_return"), limit=limit)
    return series


def read_metric_series(
    out_dir: Path,
    *,
    keys: tuple[str, ...] = ("return",),
    limit: int = 200,
    from_scalars: str | None = None,
) -> list[float]:
    """Ряд метрик из train_log.csv (эпизоды или scalar-ключи)."""
    csv_path = Path(out_dir) / "train_log.csv"
    if not csv_path.is_file():
        return []
    try:
        import csv

        vals: list[float] = []
        with csv_path.open(encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if from_scalars is not None:
                    if row.get("key") == from_scalars and row.get("value") not in (None, ""):
                        try:
                            vals.append(float(row["value"]))
                        except ValueError:
                            pass
                    continue
                for key in keys:
                    if key in row and row[key] not in (None, ""):
                        try:
                            vals.append(float(row[key]))
                        except ValueError:
                            pass
                        break
        return vals[-limit:]
    except OSError:
        return []


def read_train_curves(out_dir: Path, robot: RobotId, limit: int = 200) -> dict[str, list[float]]:
    """Кривые для UI: return + primary metric + length."""
    returns = read_return_series(out_dir, limit=limit)
    lengths = read_metric_series(out_dir, keys=("length",), limit=limit)
    out: dict[str, list[float]] = {"return": returns, "length": lengths}
    if robot == "g1":
        out["survival"] = read_metric_series(out_dir, from_scalars="eval_survival", limit=limit)
    else:
        # ant + hopper/walker/cheetah — дистанция X
        out["x_distance"] = read_metric_series(out_dir, from_scalars="eval_x", limit=limit)
    return out


def defense_train_request(robot: RobotId) -> TrainRequest:
    spec = get_robot(robot)
    if robot == "g1":
        return TrainRequest(
            robot="g1",
            timesteps=50_000,
            n_envs=spec.default_n_envs,
            n_steps=spec.default_n_steps,
            lr=spec.default_lr,
            seed=0,
            out_dir=Path("sim_lab_g1_defense"),
            g1_task="stand_balance",
        )
    return TrainRequest(
        robot=spec.id,  # type: ignore[arg-type]
        timesteps=min(250_000, max(80_000, spec.default_timesteps)),
        n_envs=spec.default_n_envs,
        n_steps=spec.default_n_steps,
        lr=spec.default_lr,
        seed=0,
        out_dir=Path(f"sim_lab_{spec.id}_defense"),
    )


def quick_train_request(robot: RobotId) -> TrainRequest:
    spec = get_robot(robot)
    if robot == "g1":
        return TrainRequest(
            robot="g1",
            timesteps=4_000,
            n_envs=spec.default_n_envs,
            n_steps=spec.default_n_steps,
            lr=spec.default_lr,
            seed=0,
            out_dir=Path(spec.default_out_dir),
            g1_task="stand_balance",
        )
    return TrainRequest(
        robot=spec.id,  # type: ignore[arg-type]
        timesteps=40_000 if spec.id == "ant" else 30_000,
        n_envs=spec.default_n_envs,
        n_steps=spec.default_n_steps,
        lr=spec.default_lr,
        seed=0,
        out_dir=Path(spec.default_out_dir),
    )


def full_train_request(robot: RobotId) -> TrainRequest:
    spec = get_robot(robot)
    if robot == "g1":
        return TrainRequest(
            robot="g1",
            timesteps=100_000,
            n_envs=spec.default_n_envs,
            n_steps=spec.default_n_steps,
            lr=spec.default_lr,
            seed=0,
            out_dir=Path("sim_lab_g1_full"),
            g1_task="stand_balance",
        )
    return TrainRequest(
        robot=spec.id,  # type: ignore[arg-type]
        timesteps=500_000 if spec.id == "ant" else spec.default_timesteps,
        n_envs=spec.default_n_envs,
        n_steps=spec.default_n_steps,
        lr=spec.default_lr,
        seed=0,
        out_dir=Path(f"sim_lab_{spec.id}_full"),
    )


def write_run_summary(out_dir: Path, payload: dict[str, Any]) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "sim_lab_summary.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
