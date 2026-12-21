"""Локальный планировщик: N worker-процессов на одной машине."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from g1_env import ScenarioConfig, run_benchmark, write_benchmark_json
from g1_sim.bench_mjx import run_mjx_benchmark, write_mjx_benchmark_json
from g1_train.distributed import train_distributed
from g1_twin.batch_report import batch_twin_report

from .manifest import JobManifest


@dataclass(frozen=True)
class JobResult:
    mode: str
    out_dir: Path
    wall_seconds: float
    summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "out_dir": str(self.out_dir),
            "wall_seconds": self.wall_seconds,
            "summary": self.summary,
        }


def _scenario_from_manifest(m: JobManifest) -> ScenarioConfig:
    task = m.task if m.task in ("stand_balance", "avoid_obstacles") else "stand_balance"
    return ScenarioConfig(
        task=task,  # type: ignore[arg-type]
        seed=m.seed,
        goal_xy=(m.goal_x, m.goal_y),
        with_box=bool(m.with_box),
        max_episode_steps=max(m.train_max_episode_steps, m.rollout_steps),
    )


def run_job(manifest: JobManifest) -> JobResult:
    out = Path(manifest.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    summary: dict[str, Any] = {}

    if manifest.mode == "benchmark":
        sc = _scenario_from_manifest(manifest)
        results = run_benchmark(
            total_steps=manifest.benchmark_steps,
            n_envs_list=tuple(manifest.benchmark_envs),
            scenario=sc,
        )
        path = write_benchmark_json(out / "benchmark.json", results)
        summary = {"benchmark_json": str(path), "results": [r.to_dict() for r in results]}

    elif manifest.mode == "train_distributed":
        from g1_train.reinforce import TrainConfig

        cfg = TrainConfig(
            total_env_steps=manifest.train_total_steps,
            max_episode_steps=manifest.train_max_episode_steps,
            hidden=manifest.train_hidden,
            seed=manifest.train_seed,
            log_every=0,
        )
        result = train_distributed(
            cfg,
            num_workers=manifest.num_workers,
            task=manifest.train_task,  # type: ignore[arg-type]
            goal_xy=(manifest.goal_x, manifest.goal_y),
            with_box=manifest.with_box,
            checkpoint_path=out / manifest.checkpoint_out,
        )
        summary = {
            "checkpoint": str(result.checkpoint),
            "episodes": result.episodes,
            "env_steps": result.env_steps,
            "mean_return": result.mean_return,
            "workers": manifest.num_workers,
        }

    elif manifest.mode == "rollout_smoke":
        from g1_env.collect import collect_episode
        from g1_task import OBSERVATION_DIM, ACTION_DIM
        from g1_train.checkpoint import policy_state_dict
        from g1_train.policy import MlpPolicy

        policy = MlpPolicy(OBSERVATION_DIM, ACTION_DIM, hidden=16, seed=manifest.seed)
        state = policy_state_dict(policy)
        sc = _scenario_from_manifest(manifest)
        rolls = []
        for w in range(manifest.num_workers):
            sc_w = ScenarioConfig(
                task=sc.task,
                seed=sc.seed + w,
                goal_xy=sc.goal_xy,
                with_box=sc.with_box,
                max_episode_steps=manifest.rollout_steps,
            )
            rolls.append(collect_episode(sc_w, state, worker_id=w))
        summary = {
            "episodes": len(rolls),
            "returns": [r.episode_return for r in rolls],
            "statuses": [r.status for r in rolls],
        }

    elif manifest.mode == "twin_batch":
        report_path = batch_twin_report(
            out / "twin_reports",
            logs_dir=Path(manifest.twin_logs_dir),
            glob_pattern=manifest.twin_logs_glob,
        )
        summary = {"batch_report": str(report_path)}

    elif manifest.mode == "mjx_benchmark":
        mjx = run_mjx_benchmark(steps=manifest.benchmark_steps, batch_size=max(1, manifest.num_workers))
        path = write_mjx_benchmark_json(out / "mjx_benchmark.json", mjx)
        summary = {"mjx_benchmark_json": str(path), **mjx}

    elif manifest.mode == "ant_ppo_train":
        from ant_train.train import PPOConfig, train_ppo

        modes = {m.strip() for m in manifest.ant_view.split(",") if m.strip()}
        ckpt = train_ppo(
            PPOConfig(
                total_timesteps=manifest.ant_timesteps,
                n_envs=max(1, manifest.ant_envs),
                seed=manifest.seed,
                log_dir=out,
                checkpoint=out / "ant_ppo.pt",
            ),
            view_modes=modes,
            view_every=manifest.ant_view_every,
        )
        summary = {"checkpoint": str(ckpt), "curve": str(out / "learning_curve.svg")}

    elif manifest.mode == "ant_benchmark":
        import numpy as np
        from ant_env import AntWalkEnv

        env = AntWalkEnv()
        n = manifest.benchmark_steps
        t0 = time.perf_counter()
        obs = env.reset(seed=manifest.seed)
        for _ in range(n):
            step = env.step(np.zeros(env.action_dim))
            obs = step.obs
            if step.terminated or step.truncated:
                obs = env.reset()
        wall = time.perf_counter() - t0
        summary = {"steps": n, "wall_seconds": wall, "steps_per_second": n / wall if wall > 0 else 0}

    elif manifest.mode == "ant_twin_smoke":
        from ant_env import AntWalkEnv
        from ant_twin import compare_ant_log, record_zeros_episode, save_ant_run

        env = AntWalkEnv()
        run = record_zeros_episode(env, manifest.rollout_steps, seed=manifest.seed)
        log_path = out / "ant_smoke.npz"
        save_ant_run(log_path, run, seed=manifest.seed)
        report = compare_ant_log(log_path, out_json=out / "ant_smoke.twin.json")
        summary = {
            "log": str(log_path),
            "trajectories_close": report.get("trajectories_close"),
        }

    elif manifest.mode == "g1_ppo_train":
        from g1_train.ppo_g1 import G1PPOConfig, train_g1_ppo

        modes = {m.strip() for m in manifest.g1_view.split(",") if m.strip()}
        ckpt = train_g1_ppo(
            G1PPOConfig(
                total_timesteps=manifest.g1_timesteps,
                n_envs=max(1, manifest.g1_envs),
                seed=manifest.seed,
                task=manifest.g1_task,  # type: ignore[arg-type]
                max_episode_steps=manifest.g1_max_episode_steps,
                log_dir=out,
                checkpoint=out / "g1_ppo.pt",
            ),
            view_modes=modes,
            view_every=manifest.g1_view_every,
        )
        summary = {
            "checkpoint": str(ckpt),
            "curve": str(out / "learning_curve.svg"),
            "task": manifest.g1_task,
        }

    elif manifest.mode == "roadmap_smoke":
        from sim_runtime.report import build_index_html

        # Короткий Ant PPO + twin + G1 benchmark
        mini = JobManifest(
            mode="ant_ppo_train",
            out_dir=str(out / "ant"),
            ant_timesteps=2048,
            ant_envs=2,
            seed=manifest.seed,
        )
        a = run_job(mini)
        twin = JobManifest(
            mode="ant_twin_smoke",
            out_dir=str(out / "ant_twin"),
            rollout_steps=20,
            seed=manifest.seed,
        )
        t = run_job(twin)
        gb = JobManifest(
            mode="benchmark",
            out_dir=str(out / "g1_bench"),
            benchmark_steps=40,
            benchmark_envs=[2],
            task="stand_balance",
        )
        g = run_job(gb)
        gp = run_job(
            JobManifest(
                mode="g1_ppo_train",
                out_dir=str(out / "g1_ppo"),
                g1_timesteps=1536,
                g1_envs=2,
                g1_max_episode_steps=80,
                g1_task="stand_balance",
                seed=manifest.seed,
            )
        )
        report_path = build_index_html(out=out / "report")
        summary = {
            "ant_train": a.summary,
            "ant_twin": t.summary,
            "g1_benchmark": g.summary,
            "g1_ppo": gp.summary,
            "html_report": str(report_path),
        }

    else:
        raise ValueError(f"unknown job mode {manifest.mode!r}")

    wall = time.perf_counter() - t0
    result = JobResult(mode=manifest.mode, out_dir=out, wall_seconds=wall, summary=summary)
    (out / "job_result.json").write_text(
        json.dumps(result.to_dict(), indent=2),
        encoding="utf-8",
    )
    return result