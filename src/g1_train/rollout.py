"""Формат хранения rollouts между sim workers и learner."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

ROLLOUT_FORMAT = "g1_rollout_v1"


@dataclass(frozen=True)
class StoredRollout:
    obs: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    values: np.ndarray
    status: str
    episode_return: float
    worker_id: int
    seed: int

    def save(self, path: Path | str) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out,
            format=np.array(ROLLOUT_FORMAT),
            obs=self.obs,
            actions=self.actions,
            rewards=self.rewards,
            values=self.values,
            status=np.array(self.status),
            episode_return=np.float64(self.episode_return),
            worker_id=np.int64(self.worker_id),
            seed=np.int64(self.seed),
        )
        return out

    @classmethod
    def load(cls, path: Path | str) -> StoredRollout:
        data = np.load(Path(path))
        fmt = str(data["format"])
        if fmt != ROLLOUT_FORMAT:
            raise ValueError(f"unknown rollout format {fmt!r}")
        return cls(
            obs=np.asarray(data["obs"], dtype=np.float64),
            actions=np.asarray(data["actions"], dtype=np.float64),
            rewards=np.asarray(data["rewards"], dtype=np.float64),
            values=np.asarray(data["values"], dtype=np.float64),
            status=str(data["status"]),
            episode_return=float(data["episode_return"]),
            worker_id=int(data["worker_id"]),
            seed=int(data["seed"]),
        )


def rollout_from_worker_payload(payload: dict[str, Any]) -> StoredRollout:
    meta = payload["meta"]
    return StoredRollout(
        obs=np.asarray(payload["obs"], dtype=np.float64),
        actions=np.asarray(payload["actions"], dtype=np.float64),
        rewards=np.asarray(payload["rewards"], dtype=np.float64),
        values=np.asarray(payload["values"], dtype=np.float64),
        status=str(meta["status"]),
        episode_return=float(meta["episode_return"]),
        worker_id=int(meta["worker_id"]),
        seed=int(meta["seed"]),
    )