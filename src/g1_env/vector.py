"""Параллельные среды через subprocess (один компьютер, несколько процессов)."""

from __future__ import annotations

import multiprocessing as mp
from dataclasses import dataclass
from typing import Any

import numpy as np

from .env import G1Env, StepResult
from .scenario import ScenarioConfig


@dataclass(frozen=True)
class VectorStepResult:
    obs: np.ndarray
    rewards: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    infos: list[dict[str, Any]]


def _worker_main(
    conn: mp.connection.Connection,
    scenario_dict: dict[str, Any],
) -> None:
    scenario = ScenarioConfig.from_dict(scenario_dict)
    env = G1Env(scenario)
    try:
        while True:
            msg = conn.recv()
            if msg[0] == "close":
                conn.send(("ok", None))
                break
            if msg[0] == "reset":
                seed = msg[1]
                obs = env.reset(seed=seed)
                conn.send(("ok", obs))
            elif msg[0] == "step":
                action = msg[1]
                result = env.step(action)
                conn.send(("ok", result))
            else:
                conn.send(("error", f"unknown command {msg[0]!r}"))
    except EOFError:
        pass
    finally:
        conn.close()


class SubprocVectorEnv:
    """N независимых G1Env в отдельных процессах (spawn на Windows)."""

    def __init__(
        self,
        n_envs: int,
        scenario: ScenarioConfig | None = None,
        *,
        context: mp.context.BaseContext | None = None,
    ) -> None:
        if n_envs < 1:
            raise ValueError("n_envs must be >= 1")
        self.n_envs = int(n_envs)
        self._scenario = scenario or ScenarioConfig()
        self._ctx = context or mp.get_context("spawn")
        self._conns: list[mp.connection.Connection] = []
        self._procs: list[mp.Process] = []
        scenario_dict = self._scenario.to_dict()
        for worker_id in range(self.n_envs):
            parent, child = self._ctx.Pipe()
            proc = self._ctx.Process(
                target=_worker_main,
                args=(child, scenario_dict),
                name=f"g1-env-{worker_id}",
                daemon=True,
            )
            proc.start()
            child.close()
            self._conns.append(parent)
            self._procs.append(proc)
        sample = G1Env(self._scenario)
        self.observation_dim = sample.observation_dim
        self.action_dim = sample.action_dim

    def _recv_all(self) -> list[Any]:
        out: list[Any] = []
        for conn in self._conns:
            tag, payload = conn.recv()
            if tag == "error":
                raise RuntimeError(str(payload))
            out.append(payload)
        return out

    def reset(self, *, seeds: list[int] | None = None) -> np.ndarray:
        if seeds is None:
            seeds = [self._scenario.seed + i for i in range(self.n_envs)]
        if len(seeds) != self.n_envs:
            raise ValueError("seeds length must match n_envs")
        for conn, seed in zip(self._conns, seeds):
            conn.send(("reset", int(seed)))
        obs_list = self._recv_all()
        return np.stack(obs_list, axis=0)

    def reset_one(self, index: int, *, seed: int = 0) -> np.ndarray:
        if not 0 <= index < self.n_envs:
            raise IndexError(index)
        self._conns[index].send(("reset", int(seed)))
        tag, payload = self._conns[index].recv()
        if tag == "error":
            raise RuntimeError(str(payload))
        return np.asarray(payload, dtype=np.float32)

    def step(self, actions: np.ndarray) -> VectorStepResult:
        actions = np.asarray(actions, dtype=float)
        if actions.shape != (self.n_envs, self.action_dim):
            raise ValueError(
                f"actions shape {actions.shape} != ({self.n_envs}, {self.action_dim})"
            )
        for conn, action in zip(self._conns, actions):
            conn.send(("step", action))
        results: list[StepResult] = self._recv_all()
        obs = np.stack([r.obs for r in results], axis=0)
        rewards = np.asarray([r.reward for r in results], dtype=float)
        terminated = np.asarray([r.terminated for r in results], dtype=bool)
        truncated = np.asarray([r.truncated for r in results], dtype=bool)
        return VectorStepResult(
            obs=obs,
            rewards=rewards,
            terminated=terminated,
            truncated=truncated,
            infos=[r.info for r in results],
        )

    def close(self) -> None:
        for conn in self._conns:
            try:
                conn.send(("close", None))
                conn.recv()
            except (BrokenPipeError, OSError):
                pass
            conn.close()
        for proc in self._procs:
            proc.join(timeout=5.0)
            if proc.is_alive():
                proc.terminate()

    def __enter__(self) -> SubprocVectorEnv:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()