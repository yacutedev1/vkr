"""Job manifest (JSON) для локального «кластера» на одном ПК."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

MANIFEST_KIND = "g1_orchestrate_job_v1"
JobMode = Literal[
    "benchmark",
    "rollout_smoke",
    "train_distributed",
    "twin_batch",
    "mjx_benchmark",
    "ant_ppo_train",
    "ant_benchmark",
    "ant_twin_smoke",
    "roadmap_smoke",
    "g1_ppo_train",
]


@dataclass
class JobManifest:
    """Описание задания для ``g1-orchestrate local``."""

    mode: JobMode = "benchmark"
    num_workers: int = 4
    out_dir: str = "orchestrate_out"
    # benchmark
    benchmark_steps: int = 80
    benchmark_envs: list[int] = field(default_factory=lambda: [2, 4])
    # train
    train_total_steps: int = 200
    train_max_episode_steps: int = 40
    train_task: str = "stand_balance"
    train_seed: int = 0
    train_hidden: int = 32
    checkpoint_out: str = "policy_dist.npz"
    # rollout / twin
    rollout_steps: int = 30
    twin_logs_glob: str = "*.npz"
    twin_logs_dir: str = "."
    # scenario
    task: str = "stand_balance"
    seed: int = 0
    goal_x: float = 2.0
    goal_y: float = 0.0
    with_box: bool = True  # domain randomization props для avoid_obstacles
    notes: str = ""
    # ant PPO
    ant_timesteps: int = 8192
    ant_envs: int = 4
    ant_view: str = ""
    ant_view_every: int = 0
    # g1 PPO
    g1_timesteps: int = 4096
    g1_envs: int = 2
    g1_task: str = "stand_balance"
    g1_max_episode_steps: int = 150
    g1_view: str = ""
    g1_view_every: int = 0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["kind"] = MANIFEST_KIND
        return d

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> JobManifest:
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        kwargs = {k: v for k, v in raw.items() if k in known}
        return cls(**kwargs)


def save_manifest(path: Path | str, manifest: JobManifest) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest.to_dict(), indent=2), encoding="utf-8")
    return out


def load_manifest(path: Path | str) -> JobManifest:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if raw.get("kind") not in (MANIFEST_KIND, None):
        raise ValueError(f"unknown manifest kind {raw.get('kind')!r}")
    return JobManifest.from_dict(raw)