"""Vectorized loco env (subprocess)."""

from __future__ import annotations

import multiprocessing as mp
from typing import Any

import numpy as np

from loco_env.env import LocoWalkEnv
from loco_env.specs import get_loco_spec


def _worker(conn: mp.connection.Connection, robot_id: str, max_episode_steps: int) -> None:
    env = LocoWalkEnv(robot_id, max_episode_steps=max_episode_steps)
    try:
        while True:
            cmd, payload = conn.recv()
            if cmd == "close":
                conn.send(("ok", None))
                break
            if cmd == "reset":
                obs = env.reset(seed=payload)
                conn.send(("ok", obs))
            elif cmd == "step":
                conn.send(("ok", env.step(payload)))
            else:
                conn.send(("error", f"unknown {cmd}"))
    except EOFError:
        pass
    finally:
        conn.close()


class LocoVectorEnv:
    def __init__(
        self,
        robot_id: str,
        n_envs: int,
        *,
        max_episode_steps: int | None = None,
    ) -> None:
        if n_envs < 1:
            raise ValueError("n_envs >= 1")
        spec = get_loco_spec(robot_id)
        self.robot_id = spec.id
        self.n_envs = n_envs
        self.observation_dim = spec.observation_dim
        self.action_dim = spec.action_dim
        steps = int(max_episode_steps or spec.max_episode_steps)
        self._ctx = mp.get_context("spawn")
        self._conns: list[mp.connection.Connection] = []
        self._procs: list[mp.Process] = []
        for i in range(n_envs):
            parent, child = self._ctx.Pipe()
            p = self._ctx.Process(
                target=_worker,
                args=(child, spec.id, steps),
                name=f"loco-{spec.id}-{i}",
                daemon=True,
            )
            p.start()
            child.close()
            self._conns.append(parent)
            self._procs.append(p)

    def _recv(self) -> list[Any]:
        out = []
        for c in self._conns:
            tag, payload = c.recv()
            if tag == "error":
                raise RuntimeError(str(payload))
            out.append(payload)
        return out

    def reset(self, seeds: list[int] | None = None) -> np.ndarray:
        if seeds is None:
            seeds = [0] * self.n_envs
        for c, s in zip(self._conns, seeds):
            c.send(("reset", int(s)))
        return np.stack(self._recv(), axis=0)

    def reset_one(self, index: int, *, seed: int = 0) -> np.ndarray:
        if not 0 <= index < self.n_envs:
            raise IndexError(index)
        self._conns[index].send(("reset", int(seed)))
        tag, payload = self._conns[index].recv()
        if tag == "error":
            raise RuntimeError(str(payload))
        return np.asarray(payload, dtype=np.float32)

    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict]]:
        actions = np.asarray(actions, dtype=np.float32)
        for c, a in zip(self._conns, actions):
            c.send(("step", a))
        results = self._recv()
        obs = np.stack([r.obs for r in results], axis=0)
        rewards = np.asarray([r.reward for r in results], dtype=np.float32)
        term = np.asarray([r.terminated for r in results], dtype=bool)
        trunc = np.asarray([r.truncated for r in results], dtype=bool)
        infos = [r.info for r in results]
        return obs, rewards, term, trunc, infos

    def close(self) -> None:
        for c in self._conns:
            try:
                c.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
        for c in self._conns:
            try:
                c.recv()
            except (EOFError, OSError):
                pass
            c.close()
        for p in self._procs:
            p.join(timeout=2.0)
            if p.is_alive():
                p.terminate()
