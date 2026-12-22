"""Автооценка политик: цифры для главы экспериментов ВКР."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np

RobotId = str
PolicyFn = Callable[[np.ndarray], np.ndarray]


@dataclass
class EvalMetrics:
    robot: str
    policy: str
    episodes: int
    mean_return: float
    mean_length: float
    survival_rate: float
    mean_x_distance: float
    mean_speed: float
    extras: dict[str, Any]

    def summary_ru(self) -> str:
        return (
            f"{self.robot}/{self.policy}: return={self.mean_return:.1f}  "
            f"len={self.mean_length:.0f}  survive={100 * self.survival_rate:.0f}%  "
            f"x={self.mean_x_distance:.2f}  speed={self.mean_speed:.2f}"
        )


def _zeros_policy(act_dim: int) -> PolicyFn:
    def fn(obs: np.ndarray) -> np.ndarray:  # noqa: ARG001
        return np.zeros(act_dim, dtype=np.float32)

    return fn


def _random_policy(act_dim: int, seed: int = 0) -> PolicyFn:
    rng = np.random.default_rng(seed)

    def fn(obs: np.ndarray) -> np.ndarray:  # noqa: ARG001
        return rng.uniform(-1.0, 1.0, size=act_dim).astype(np.float32)

    return fn


def eval_ant(
    policy: PolicyFn,
    *,
    name: str = "policy",
    episodes: int = 5,
    max_steps: int = 1000,
    seed: int = 0,
) -> EvalMetrics:
    from ant_env import AntWalkEnv

    env = AntWalkEnv(max_episode_steps=max_steps)
    returns: list[float] = []
    lengths: list[int] = []
    survived: list[float] = []
    distances: list[float] = []
    speeds: list[float] = []

    for ep in range(episodes):
        obs = env.reset(seed=seed + ep)
        total = 0.0
        x0 = float(env.data.qpos[0])
        steps = 0
        last_healthy = True
        for _ in range(max_steps):
            act = policy(obs)
            out = env.step(act)
            total += out.reward
            steps += 1
            last_healthy = bool(out.info.get("healthy", True))
            obs = out.obs
            if out.terminated or out.truncated:
                break
        x1 = float(env.data.qpos[0])
        dist = x1 - x0
        returns.append(total)
        lengths.append(steps)
        survived.append(1.0 if last_healthy and steps >= max_steps else 0.0)
        distances.append(dist)
        speeds.append(dist / max(1e-6, steps * env.control_dt))

    return EvalMetrics(
        robot="ant",
        policy=name,
        episodes=episodes,
        mean_return=float(np.mean(returns)),
        mean_length=float(np.mean(lengths)),
        survival_rate=float(np.mean(survived)),
        mean_x_distance=float(np.mean(distances)),
        mean_speed=float(np.mean(speeds)),
        extras={"control_dt": env.control_dt},
    )


def eval_g1(
    policy: PolicyFn,
    *,
    name: str = "policy",
    task: str = "stand_balance",
    episodes: int = 3,
    max_steps: int = 200,
    seed: int = 0,
) -> EvalMetrics:
    from g1_env import G1Env, ScenarioConfig

    sc = ScenarioConfig(task=task, seed=seed, max_episode_steps=max_steps)  # type: ignore[arg-type]
    env = G1Env(sc)
    returns: list[float] = []
    lengths: list[int] = []
    survived: list[float] = []
    uprights: list[float] = []

    for ep in range(episodes):
        obs = env.reset(seed=seed + ep)
        total = 0.0
        steps = 0
        last_status = "running"
        last_upright = 0.0
        for _ in range(max_steps):
            act = policy(obs)
            out = env.step(act)
            total += float(out.reward)
            steps += 1
            info = getattr(out, "info", {}) or {}
            last_status = str(info.get("status") or "running")
            last_upright = float(info.get("upright", info.get("z", 0.0)) or 0.0)
            obs = out.obs
            if out.terminated or out.truncated:
                break
        returns.append(total)
        lengths.append(steps)
        survived.append(1.0 if last_status == "max_steps" or steps >= max_steps else 0.0)
        uprights.append(last_upright)

    return EvalMetrics(
        robot="g1",
        policy=name,
        episodes=episodes,
        mean_return=float(np.mean(returns)),
        mean_length=float(np.mean(lengths)),
        survival_rate=float(np.mean(survived)),
        mean_x_distance=0.0,
        mean_speed=0.0,
        extras={"mean_upright": float(np.mean(uprights)), "task": task},
    )


def load_trained_policy(path: Path | str, *, robot: RobotId) -> PolicyFn:
    from sim_runtime.policy_loader import load_policy

    return load_policy(path, robot=robot)


def eval_loco(
    policy: PolicyFn,
    robot: str,
    *,
    name: str = "policy",
    episodes: int = 5,
    max_steps: int = 1000,
    seed: int = 0,
) -> EvalMetrics:
    from loco_env import LocoWalkEnv

    env = LocoWalkEnv(robot, max_episode_steps=max_steps)
    returns: list[float] = []
    lengths: list[int] = []
    survived: list[float] = []
    distances: list[float] = []
    speeds: list[float] = []

    for ep in range(episodes):
        obs = env.reset(seed=seed + ep)
        total = 0.0
        x0 = float(env.data.qpos[0])
        steps = 0
        last_healthy = True
        for _ in range(max_steps):
            act = policy(obs)
            out = env.step(act)
            total += out.reward
            steps += 1
            last_healthy = bool(out.info.get("healthy", True))
            obs = out.obs
            if out.terminated or out.truncated:
                break
        x1 = float(env.data.qpos[0])
        dist = x1 - x0
        returns.append(total)
        lengths.append(steps)
        survived.append(1.0 if last_healthy and steps >= max_steps else 0.0)
        distances.append(dist)
        speeds.append(dist / max(1e-6, steps * env.control_dt))

    return EvalMetrics(
        robot=robot,
        policy=name,
        episodes=episodes,
        mean_return=float(np.mean(returns)),
        mean_length=float(np.mean(lengths)),
        survival_rate=float(np.mean(survived)),
        mean_x_distance=float(np.mean(distances)),
        mean_speed=float(np.mean(speeds)),
        extras={"control_dt": env.control_dt},
    )


def compare_policies(
    *,
    robot: RobotId,
    checkpoint: Path | str | None = None,
    episodes: int = 5,
    seed: int = 0,
    g1_task: str = "stand_balance",
) -> list[EvalMetrics]:
    from sim_runtime.catalog import is_simple_loco

    results: list[EvalMetrics] = []
    if robot == "ant":
        from ant_env import ACTION_DIM

        results.append(
            eval_ant(_zeros_policy(ACTION_DIM), name="нули", episodes=episodes, seed=seed)
        )
        results.append(
            eval_ant(
                _random_policy(ACTION_DIM, seed=seed),
                name="случайная",
                episodes=episodes,
                seed=seed,
            )
        )
        if checkpoint and Path(checkpoint).is_file():
            results.append(
                eval_ant(
                    load_trained_policy(checkpoint, robot="ant"),
                    name="обученная",
                    episodes=episodes,
                    seed=seed,
                )
            )
        return results

    if is_simple_loco(robot):
        from loco_env import get_loco_spec

        act_dim = get_loco_spec(robot).action_dim
        results.append(
            eval_loco(
                _zeros_policy(act_dim), robot, name="нули", episodes=episodes, seed=seed
            )
        )
        results.append(
            eval_loco(
                _random_policy(act_dim, seed=seed),
                robot,
                name="случайная",
                episodes=episodes,
                seed=seed,
            )
        )
        if checkpoint and Path(checkpoint).is_file():
            results.append(
                eval_loco(
                    load_trained_policy(checkpoint, robot=robot),
                    robot,
                    name="обученная",
                    episodes=episodes,
                    seed=seed,
                )
            )
        return results

    from g1_task import ACTION_DIM as G1_ACT

    results.append(
        eval_g1(
            _zeros_policy(G1_ACT),
            name="нули",
            task=g1_task,
            episodes=max(2, episodes // 2),
            seed=seed,
        )
    )
    if checkpoint and Path(checkpoint).is_file():
        results.append(
            eval_g1(
                load_trained_policy(checkpoint, robot="g1"),
                name="обученная",
                task=g1_task,
                episodes=max(2, episodes // 2),
                seed=seed,
            )
        )
    return results


def write_experiment_card(
    out_dir: Path | str,
    *,
    robot: str,
    checkpoint: Path | str,
    train_cfg: dict[str, Any],
    metrics: list[EvalMetrics] | None = None,
) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    primary_metric = "survival" if robot == "g1" else "x_distance"
    trained = next((m for m in (metrics or []) if m.policy == "обученная"), None)
    primary_value = None
    if trained is not None:
        primary_value = (
            trained.survival_rate if robot == "g1" else trained.mean_x_distance
        )
    card = {
        "kind": "sim_lab.experiment",
        "robot": robot,
        "checkpoint": str(checkpoint),
        "primary_metric": primary_metric,
        "primary_value": primary_value,
        "train": train_cfg,
        "metrics": [asdict(m) for m in (metrics or [])],
    }
    path = out / "experiment.json"
    path.write_text(json.dumps(card, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        "Sim Lab — карточка эксперимента",
        f"robot={robot}",
        f"checkpoint={checkpoint}",
        "",
        "Параметры обучения:",
    ]
    for k, v in train_cfg.items():
        lines.append(f"  {k}={v}")
    lines.append("")
    lines.append(f"Главная метрика: {primary_metric}={primary_value}")
    lines.append("Оценка политик:")
    zeros = next((m for m in (metrics or []) if m.policy == "нули"), None)
    for m in metrics or []:
        lines.append(f"  {m.summary_ru()}")
    if trained is not None and trained.robot != "g1":
        lines.append("")
        lines.append(
            f"Главный критерий {trained.robot}: дистанция X = {trained.mean_x_distance:.2f} м "
            f"(нули ≈ 0 м)."
        )
        if trained.mean_x_distance < 1.0:
            lines.append(
                "Подсказка: X < 1 м — походка слабая. Очистите resume, envs=4, "
                "пресет «Полное обучение»."
            )
        elif zeros is not None and trained.mean_x_distance > max(1.0, abs(zeros.mean_x_distance) + 1.0):
            lines.append("OK: обученная политика уходит дальше нулевой по +X.")
    elif trained and zeros and trained.mean_return < zeros.mean_return:
        lines.append("")
        lines.append(
            "ВНИМАНИЕ: обученная политика хуже нулевой по return. "
            "Проверьте resume и версию награды."
        )
    report = out / "experiment_report.txt"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
